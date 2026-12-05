# Rice Phenology Figures

Run these commands from the repository root. Supply your own inputs.

```sh
python -m pip install -r plotting/requirements.txt
```

R packages: ggplot2, tidyr, data.table, CMplot and UpSetR. The R scripts use Cairo PDF output.

| Figure | Command |
| --- | --- |
| 1b–c | `python -m plotting.figure_01.phenology_distributions phenology.csv output` |
| 1d–e | `Rscript plotting/figure_01/snp_density.R pop1.map pop2.map output` |
| 4a–b | `Rscript plotting/figure_04/plot_parameters.R calibrated.csv paired.csv output` |
| 4c–d | `python -m plotting.figure_04.plot_gwas ps.csv ts.csv output --ps-threshold P --ts-threshold P` |
| 4e | `Rscript plotting/figure_04/plot_upset.R marker_lists output` |
| 5a–b | `Rscript plotting/figure_05/plot_model_comparison.R model_metrics.csv output` |
| 5c | `Rscript plotting/figure_05/plot_predictions.R parameter_predictions.csv output` |
| 6a–c | `python -m plotting.figure_06.plot_holdout holdout.csv output` |
| 6d | `python -m plotting.figure_06.plot_waterfall full_population_metrics.csv output` |
| 7 | `Rscript plotting/figure_07/plot_ablation.R ablation.csv output/Figure7.pdf` |
| 8a | `python -m plotting.figure_08.plot_weather_shap weather_shap.csv output` |
| 8b | `python -m plotting.figure_08.plot_population2 pop2_predictions.csv output` |
| 9 | `python -m plotting.figure_09.plot_cross_year wuhan2025.csv holdout.csv output` |

Figures 1a, 2 and 3 were assembled manually.

## Input columns

- **1b–c** `environment,stage,sowing_date,days_after_sowing`. Use `Sanya 2025`, `Wuhan 2024`, `Wuhan 2025`, `Rugao 2022`, `Rugao 2023` and `Rugao 2024`. Dates use YYYY-MM-DD. **1d–e** use PLINK MAP files.
- **4a–b** `TS,PS,FDF,IE,OT,HF`. The paired table also contains `site,anthesis,maturity`, with Wuhan or Sanya as the site. **4c–d** `chromosome,position,p_value,lod_score` from 3VmrMLM, with blank LOD scores where unavailable. Pass the P-value threshold used for each plot. **4e** one CSV named after each GSP, with columns `3VmrMLM,mrMLM,FASTmrMLM,ISIS EM-BLASSO` containing marker IDs.
- **5a–b** `GSP,model,Pearson_r,RMSE,RMSE_CI95_lower,RMSE_CI95_upper`. Use held-out estimates and 95% accession-bootstrap limits. Model labels are GBLUP, RF, Ridge, XGBoost and MLP. **5c** `trait,split,calibrated,predicted`, with `train` and `test` as split labels.
- **6a–c, 8b, 9** `sample_id,environment,stage,observed,ge_r,residual_corrected`, with days after sowing and stage labels `flowering` and `maturity`. Figure 8b also uses a `ricegrow` column and pools the Population 2 records. Figure 9 uses the Population 1 held-out table for the bands and Wuhan 2025 records for the RMSE intervals. To use archived intervals, pass `--ci-summary` with `stage,model,ci_low,ci_high`.
- **6d** `stage,model,rmse_days,mean_observed_days` for `ricegrow`, `ge_r` and `residual_corrected` over the full population. The waterfall uses `1 - rmse_days / mean_observed_days`.
- **7** `panel,stage,model,rmse,delta,ci_low,ci_high`. Stages are `Flowering` and `Maturity`. The `inputs` models are `baseline`, `baseline_weather`, `baseline_snp` and `full`. The `architecture` models are `mlp`, `without_lstm`, `without_transformer`, `without_attention` and `full`. Use full-model RMSE minus ablated-model RMSE for `delta`. Supply zeros in the difference and interval columns for `full`.
- **8a** `stage,feature,mean_abs_shap`. Supply one row per stage and feature for Tmin_7d, Tmax_7d, HDD_7d, GDD_7d, CDD_7d and SRAD_7d.
