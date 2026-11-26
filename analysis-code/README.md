# Rice phenology modeling scripts

The scripts cover SNP-based prediction of genotype-specific parameters in Population 1 and selected figures. Replace the placeholder paths in the commands with the locations of the input files.

| Script | Scope |
| --- | --- |
| `parameter_prediction/fit_bayesian_xgboost.R` | Pop1 fivefold SNP-to-GSP analysis. Fits six XGBoost regressors for one outer fold, with Bayesian hyperparameter search and tenfold cross-validation within the outer training set. |
| `plots/plot_parameter_predictions.R` | Draws Figure 5c-style observed-versus-predicted panels for PS, FDF, and OT. |
| `plots/plot_ablation.R` | Draws Figure 7 RMSE and paired confidence interval panels from an ablation summary table. |
| `plots/plot_phenology.R` | Draws the Figure 8b RMSE reduction chart and waterfall, along with Figure S15-style 1:1 panels. |

## Software

The scripts were checked with R 4.5.1, xgboost 1.7.11.1, ParBayesianOptimization 1.2.6, ggplot2 3.5.2, and ragg 1.5.0. The plotting scripts use a Cairo PDF device. Times New Roman is used for the phenology figures when installed.

## SNP-to-parameter prediction

```sh
Rscript parameter_prediction/fit_bayesian_xgboost.R path/to/genotypes.csv path/to/parameters.csv path/to/outer_folds.csv 1 path/to/outputs/parameters
```

- `genotypes.csv` contains one row per accession and columns `Sample_ID,V1,...,V459`. Marker encoding and column order must match the source panel.
- `parameters.csv` contains `Sample_ID,TS,PS,FDF,IE,TO,HF`, with six calibrated parameter values per accession. `TO` is the legacy input column for OT in the manuscript. `HF` corresponds to HD in older input files.
- `outer_folds.csv` contains `Sample_ID,outer_fold`, with 210 accessions and fold labels 1–5. The held-out fold contains 42 accessions.
- The script writes separate CSVs per fold and parameter for training and test predictions, hyperparameter search results, and the selected configuration. The output directory should be separate from the input directory.

## Selected figures

```sh
Rscript plots/plot_parameter_predictions.R path/to/parameter_predictions.csv path/to/outputs/figure5
Rscript plots/plot_ablation.R path/to/ablation_summary.csv path/to/outputs/Figure7.pdf
Rscript plots/plot_phenology.R path/to/phenology_predictions.csv path/to/outputs/figure8_and_s15
```

- For Figure 5c-style panels, the prediction table has columns `trait,split,calibrated,predicted`. Split values are `train` and `test`. The plots show Pearson's r and RMSE.
- For Figure 7, the summary table has columns `panel,stage,model,rmse,delta,ci_low,ci_high`. Include one row per model for each stage (`Flowering`, `Maturity`) in each panel. The `inputs` models are `baseline`, `baseline_weather`, `baseline_snp`, and `full`. The `architecture` models are `mlp`, `without_lstm`, `without_transformer`, `without_attention`, and `full`. The difference is full-model RMSE minus ablated-model RMSE. Supply zeros for `delta`, `ci_low`, and `ci_high` on the full-model rows.
- For Figures 8b and S15-style plots, the table has `sample_id,environment,stage,observed,ricegrow,ge_r,residual_corrected`. Stage values are `flowering` and `maturity`. Each accession, environment, and stage combination has one row, so the three models are evaluated on matched records. For these figures, NRMSE uses the range of the observed dates for that stage.

## Study inputs

Running the scripts requires the study inputs or prediction summaries specified above.
