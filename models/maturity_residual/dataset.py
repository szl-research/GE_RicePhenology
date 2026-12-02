"""Input preprocessing for the Population 1 maturity residual network."""

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


class WeatherDatasetAblation(Dataset):
    """Prepare aligned weather, genotype, and GE-R inputs for maturity prediction."""

    def __init__(
        self,
        df,
        snp_df,
        use_weather=True,
        use_snp=True,
        use_baseline=True,
        scaler_seq=None,
        snp_mean=None,
        snp_std=None,
        imputer=None,
        fit_scaler=False,
    ):
        self.df = df.copy()
        self.snp_df = snp_df.copy()
        self.use_weather = use_weather
        self.use_snp = use_snp
        self.use_baseline = use_baseline
        self.imputer = None
        if use_weather:
            weather_prefixes = (
                'Tmax_7days_', 'Tmin_7days_', 'GDD_7days_',
                'HDD_7days_', 'CDD_7days_', 'SPAD_7days_',
            )
            # The input table stores consecutive blocks of six columns per week.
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
            seq_raw = df[seq_cols].values.astype(np.float32).reshape(
                N, self.seq_len, self.seq_feature_dim
            )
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
                var = np.nansum(
                    (snp_values_raw - self.snp_mean) ** 2 * ~snp_missing_mask, axis=0
                ) / obs_cnt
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
