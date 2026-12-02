# GE RicePhenology

These scripts accompany the rice phenology study. The model code is in `models/` and the figure scripts are in `plotting/`. Each command below takes inputs supplied separately by the user.

| Directory | Contents |
| --- | --- |
| `models/parameter_prediction/` | Bayesian-tuned XGBoost for prediction of six genotype-specific parameters (GSPs) from SNPs |
| `models/maturity_residual/` | Population 1 maturity residual network and its input preprocessing |
| `plotting/` | Figure 5c prediction plots, Figure 7 ablation plots, and Figure 8b and Figure S15 phenology plots |

## Models

### SNP-to-parameter prediction

Run the following from the repository root. The script fits six XGBoost models for one outer fold of the Population 1 fivefold analysis. It tunes hyperparameters by Bayesian optimization with tenfold cross-validation within the outer training subset.

```sh
Rscript models/parameter_prediction/fit_bayesian_xgboost.R genotypes.csv parameters.csv outer_folds.csv 1 outputs/parameters
```

| Input file | Required columns |
| --- | --- |
| `genotypes.csv` | `Sample_ID,V1,...,V459`. Keep the marker order and encoding of the fitted SNP panel. |
| `parameters.csv` | `Sample_ID,TS,PS,FDF,IE,TO,HF`. Values are the calibrated RiceGrow parameters. `TO` corresponds to OT in the manuscript. `HF` corresponds to HD in older inputs. |
| `outer_folds.csv` | `Sample_ID,outer_fold`. Provide 210 accession IDs in five folds of 42 accessions each. |

The script writes the fitted and held-out predictions, the hyperparameter search results, and the selected configuration for each parameter. The sample IDs are used to align the three input tables.

### Maturity residual network

`models/maturity_residual/model.py` defines the network. `models/maturity_residual/dataset.py` defines the input preprocessing. The full maturity model is initialized as follows.

```python
from models.maturity_residual.model import AblationModel

model = AblationModel(seq_input_dim=6, snp_dim=459, lstm_layers=3, trans_depth=3, dropout=0.25)
```

- The weather sequence has 22 weeks with six features per week. In the input table, keep the six recognized weekly columns in their original week-major order.
- The SNP table has one identifier column followed by 459 genotype columns in the fitted panel order. Align its rows to the weather and baseline table before constructing the dataset. The dataset keeps an observation indicator for each SNP. Fit scaling and imputation on the fitting subset, then reuse them on other subsets.
- The input table uses the legacy names `File_Number` for accession ID, `Flowering_pre` for the GE-R maturity prediction, and `Flowering_Day` for the observed maturity date when labels are provided.
- The forward pass returns one predicted residual in days per record. Add it to the GE-R baseline to obtain the corrected maturity prediction.

## Plotting

Run the scripts on prediction tables or ablation summaries. They read the supplied tables and write the figure files to the path given in each command.

### Figure 5c

```sh
Rscript plotting/plot_figure5c.R parameter_predictions.csv outputs/figure5c
```

Use columns `trait,split,calibrated,predicted` with split labels `train` and `test`. For predictions from the XGBoost script, assign `train` to the `*_training_predictions.csv` rows and `test` to the `*_predictions.csv` rows, then combine them for the desired fold. The panels show PS, FDF, and OT where present. Use the input trait code `TO` for OT. NRMSE (%) is 100 times RMSE divided by the mean calibrated value within each trait and split.

### Figure 7

```sh
Rscript plotting/plot_figure7.R ablation_summary.csv outputs/Figure7.pdf
```

Use columns `panel,stage,model,rmse,delta,ci_low,ci_high` and stage labels `Flowering` and `Maturity`. Provide one row per model, stage, and panel. For `inputs`, use `baseline`, `baseline_weather`, `baseline_snp`, and `full`. For `architecture`, use `mlp`, `without_lstm`, `without_transformer`, `without_attention`, and `full`. The paired RMSE difference is the full-model RMSE minus the ablated-model RMSE. Use zeros for `delta`, `ci_low`, and `ci_high` on full-model rows.

### Figure 8b and Figure S15

```sh
Rscript plotting/plot_figure8b_and_s15.R phenology_predictions.csv outputs/population2
```

Use columns `sample_id,environment,stage,observed,ricegrow,ge_r,residual_corrected`. Give each accession, environment, and stage its own row. Supply predictions from all three models on the same rows, with stage labels `flowering` and `maturity`. NRMSE (%) is 100 times RMSE divided by the mean observed days after sowing for the stage. The waterfall uses 1 minus NRMSE expressed as a fraction. The script also writes the calculated metrics.

## Software

- R 4.5.1 with `xgboost` and `ParBayesianOptimization` for parameter prediction. The plotting scripts use `ggplot2` and Cairo graphics support. Times New Roman is used in the Figure 7, Figure 8b, and Figure S15 scripts.
- Python 3.12 for the maturity model. The package versions are in `models/maturity_residual/requirements.txt`.
