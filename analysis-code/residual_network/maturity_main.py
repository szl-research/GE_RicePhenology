"""Pop1 maturity residual model and input preprocessing."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

class WeatherDatasetAblation(Dataset):

    def __init__(self, df, snp_df, use_weather=True, use_snp=True, use_baseline=True, scaler_seq=None, snp_mean=None, snp_std=None, imputer=None, fit_scaler=False):
        self.df = df.copy()
        self.snp_df = snp_df.copy()
        self.use_weather = use_weather
        self.use_snp = use_snp
        self.use_baseline = use_baseline
        self.imputer = None
        if use_weather:
            weather_prefixes = ('Tmax_7days_', 'Tmin_7days_', 'GDD_7days_', 'HDD_7days_', 'CDD_7days_', 'SPAD_7days_')
            seq_cols = [c for c in df.columns if c.startswith(weather_prefixes)]
            if len(seq_cols) == 0:
                raise ValueError("No weekly weather columns found.")
            self.seq_cols = seq_cols
            N = len(df)
            feature_per_step = 6
            if len(seq_cols) % feature_per_step != 0:
                raise ValueError(f"Expected six weather columns per week. Found {len(seq_cols)} columns.")
            self.seq_len = len(seq_cols) // feature_per_step
            self.seq_feature_dim = feature_per_step
            seq_raw = df[seq_cols].values.astype(np.float32).reshape(N, self.seq_len, self.seq_feature_dim)
            if fit_scaler:
                flat_seq = seq_raw.reshape(-1, self.seq_feature_dim)
                self.scaler_seq = StandardScaler().fit(flat_seq)
            else:
                self.scaler_seq = scaler_seq
            if self.scaler_seq is not None:
                flat_seq = seq_raw.reshape(-1, self.seq_feature_dim)
                flat_seq = self.scaler_seq.transform(flat_seq)
                seq_scaled = flat_seq.reshape(N, self.seq_len, self.seq_feature_dim).astype(np.float32)
            else:
                seq_scaled = seq_raw
            self.seq = seq_scaled
            self.mask = np.ones((N, self.seq_len), dtype=np.float32)
        else:
            self.seq = None
            self.mask = None
            self.scaler_seq = None
            self.seq_len = 0
            self.seq_feature_dim = 0
        if use_snp:
            snp_values_raw = snp_df.iloc[:, 1:].values.astype(np.float32)
            snp_missing_mask = np.isnan(snp_values_raw)
            snp_obs_mask = (~snp_missing_mask).astype(np.float32)
            if fit_scaler:
                imputer = SimpleImputer(strategy='mean')
                imputer.fit(snp_values_raw)
                self.imputer = imputer
                obs_cnt = (~snp_missing_mask).sum(axis=0)
                obs_cnt = np.clip(obs_cnt, 1, None)
                self.snp_mean = np.nansum(snp_values_raw, axis=0) / obs_cnt
                var = np.nansum((snp_values_raw - self.snp_mean) ** 2 * ~snp_missing_mask, axis=0) / obs_cnt
                self.snp_std = np.sqrt(np.clip(var, 1e-06, None))
                self.snp_mean = self.snp_mean.astype(np.float32)
                self.snp_std = self.snp_std.astype(np.float32)
            else:
                self.imputer = imputer
                self.snp_mean = snp_mean
                self.snp_std = snp_std
            if self.imputer is not None:
                snp_values = self.imputer.transform(snp_values_raw)
            else:
                snp_values = snp_values_raw
            snp_values = snp_values.astype(np.float32)
            if self.snp_mean is not None:
                snp_values = (snp_values - self.snp_mean[None, :]) / self.snp_std[None, :]
            self.snp = np.stack([snp_values, snp_obs_mask], axis=-1).astype(np.float32)
        else:
            self.snp = None
            self.snp_mean = None
            self.snp_std = None
            self.imputer = None
        # The legacy Flowering_* column names refer to maturity in this model.
        self.has_label = 'Flowering_Day' in df.columns
        if self.has_label:
            self.y = df['Flowering_Day'].values.astype(np.float32)
        if use_baseline:
            if 'Flowering_pre' not in df.columns:
                raise ValueError("Missing 'Flowering_pre', the GE-R maturity prediction column.")
            self.y_pred_model = df['Flowering_pre'].values.astype(np.float32)
        else:
            self.y_pred_model = None
        if 'File_Number' not in df.columns:
            raise ValueError("Missing 'File_Number' column.")
        self.ids = df['File_Number'].values.astype(int)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        if self.use_weather:
            seq_x = torch.tensor(self.seq[idx], dtype=torch.float32)
            m = torch.tensor(self.mask[idx], dtype=torch.float32)
        else:
            seq_x = torch.zeros(1, 1, dtype=torch.float32)
            m = torch.zeros(1, dtype=torch.float32)
        if self.use_snp:
            snp_x = torch.tensor(self.snp[idx], dtype=torch.float32)
        else:
            snp_x = torch.zeros(459, 2, dtype=torch.float32)
        if self.use_baseline:
            pred_model = torch.tensor(self.y_pred_model[idx], dtype=torch.float32)
        else:
            pred_model = torch.tensor(0.0, dtype=torch.float32)
        if self.has_label:
            y = torch.tensor(self.y[idx], dtype=torch.float32)
            return (seq_x, m, snp_x, pred_model, y, int(self.ids[idx]))
        else:
            return (seq_x, m, snp_x, pred_model, int(self.ids[idx]))

class AttentionLayer(nn.Module):

    def __init__(self, hidden_size, use_learnable_default=True):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)
        self.use_learnable_default = use_learnable_default
        if use_learnable_default:
            self.default_vec = nn.Parameter(torch.zeros(hidden_size))
        else:
            self.register_buffer('default_vec', torch.zeros(hidden_size))

    @staticmethod
    def masked_softmax(scores, mask, dim=1, eps=1e-06):
        scores = scores - scores.max(dim=dim, keepdim=True).values
        exp_scores = torch.exp(scores) * mask
        denom = exp_scores.sum(dim=dim, keepdim=True).clamp_min(eps)
        return exp_scores / denom

    def forward(self, lstm_outputs, mask):
        if mask.dtype not in (torch.float32, torch.float64):
            mask = mask.float()
        scores = self.attn(lstm_outputs).squeeze(-1)
        weights = self.masked_softmax(scores, mask)
        ctx = torch.sum(weights.unsqueeze(-1) * lstm_outputs, dim=1)
        all_invalid = mask.sum(dim=1) == 0
        if all_invalid.any():
            ctx[all_invalid] = self.default_vec
        return ctx

class SNPTransformer(nn.Module):

    def __init__(self, snp_dim=459, embed_dim=32, num_heads=4, depth=3):
        super().__init__()
        self.snp_dim = snp_dim
        self.missing_embed = nn.Embedding(2, embed_dim)
        self.value_fc = nn.Linear(1, embed_dim)
        self.combine_fc = nn.Linear(embed_dim * 2, embed_dim)
        self.attn_layers = nn.ModuleList([nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True) for _ in range(depth)])
        self.ffn_layers = nn.ModuleList([nn.Sequential(nn.Linear(embed_dim, embed_dim * 2), nn.ReLU(), nn.Linear(embed_dim * 2, embed_dim)) for _ in range(depth)])
        self.fc = nn.Sequential(nn.Linear(embed_dim, 64), nn.ReLU())

    def forward(self, snp_x):
        val = self.value_fc(snp_x[..., [0]])
        flag = snp_x[..., 1].long().clamp(0, 1)
        mask_bool = flag == 0
        valid = (~mask_bool).float()
        mask_emb = self.missing_embed(flag)
        x = torch.cat([val, mask_emb], dim=-1)
        x = self.combine_fc(x)
        x = x * valid.unsqueeze(-1)
        for attn_layer, ffn in zip(self.attn_layers, self.ffn_layers):
            attn_out, _ = attn_layer(x, x, x, key_padding_mask=mask_bool, need_weights=False)
            x = x + attn_out
            x = x * valid.unsqueeze(-1)
            x = x + ffn(x)
            x = x * valid.unsqueeze(-1)
        x_masked = x * valid.unsqueeze(-1)
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1e-06)
        pooled = x_masked.sum(dim=1) / denom
        return self.fc(pooled)

class ResBlock1D(nn.Module):

    def __init__(self, dim, expansion=2, dropout=0.3):
        super().__init__()
        hidden_dim = dim * expansion
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out

class AblationModel(nn.Module):

    def __init__(self, seq_input_dim, snp_dim=459, use_weather=True, use_snp=True, use_baseline=True, lstm_hidden=16, lstm_layers=2, dropout=0.25, trans_depth=2, weight_decay=0.00025, resnet_enabled=True):
        super().__init__()
        self.use_weather = use_weather
        self.use_snp = use_snp
        self.use_baseline = use_baseline
        self.weight_decay = weight_decay
        self.resnet_enabled = resnet_enabled
        feature_dims = []
        if use_weather:
            self.lstm = nn.LSTM(seq_input_dim, lstm_hidden, lstm_layers, batch_first=True, bidirectional=False, dropout=dropout if lstm_layers > 1 else 0.0)
            self.attention = AttentionLayer(lstm_hidden)
            self.weather_fc = nn.Sequential(nn.Linear(lstm_hidden, 16), nn.ReLU(), nn.Dropout(dropout))
            feature_dims.append(16)
        else:
            self.lstm = None
            self.attention = None
            self.weather_fc = None
        if use_snp:
            self.snp_transformer = SNPTransformer(snp_dim=snp_dim, embed_dim=64, num_heads=4, depth=trans_depth)
            feature_dims.append(64)
        else:
            self.snp_transformer = None
        if use_baseline:
            self.pred_fc = nn.Sequential(nn.Linear(1, 8), nn.ReLU())
            feature_dims.append(8)
        else:
            self.pred_fc = None
        concat_dim = sum(feature_dims)
        if concat_dim == 0:
            raise ValueError("Enable at least one model input.")
        if not use_weather and (not use_snp) and use_baseline:
            self.resnet_blocks = None
            self.residual_head = nn.Linear(8, 1)
        elif resnet_enabled:
            NUM_RES_BLOCKS = 2
            self.resnet_blocks = nn.ModuleList([ResBlock1D(concat_dim, expansion=2, dropout=dropout) for _ in range(NUM_RES_BLOCKS)])
            self.residual_head = nn.Linear(concat_dim, 1)
        else:
            self.resnet_blocks = None
            self.residual_head = nn.Sequential(nn.Linear(concat_dim, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, seq_x, mask, snp_x, pred_model):
        feats = []
        if self.use_weather:
            lstm_out, _ = self.lstm(seq_x)
            attn_out = self.attention(lstm_out, mask)
            weather_feat = self.weather_fc(attn_out)
            weather_feat = weather_feat * 1.5
            feats.append(weather_feat)
        if self.use_snp:
            snp_feat = self.snp_transformer(snp_x)
            snp_feat = snp_feat * 0.5
            feats.append(snp_feat)
        if self.use_baseline:
            pred_feat = self.pred_fc(pred_model.unsqueeze(-1))
            feats.append(pred_feat)
        if self.resnet_blocks is not None:
            concat_feat = torch.cat(feats, dim=1)
            for block in self.resnet_blocks:
                concat_feat = block(concat_feat)
            delta = self.residual_head(concat_feat).squeeze(-1)
        elif not self.use_weather and (not self.use_snp) and self.use_baseline:
            delta = self.residual_head(feats[0]).squeeze(-1)
        else:
            concat_feat = torch.cat(feats, dim=1)
            delta = self.residual_head(concat_feat).squeeze(-1)
        return delta
