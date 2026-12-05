# GE RicePhenology

Model and plotting code for the rice phenology study. The figure scripts read user-supplied inputs.

| Directory | Contents |
| --- | --- |
| `models/parameter_prediction/` | SNP-based prediction of six RiceGrow parameters with Bayesian-tuned XGBoost |
| `models/maturity_residual/` | Population 1 maturity residual network and input preprocessing |
| `plotting/` | Scripts for Figures 1b–e, 4–7, 8a–b, and 9, organized by figure number |

## Parameter prediction

Run one outer fold of the Population 1 analysis with R, `xgboost`, and `ParBayesianOptimization`.

```sh
Rscript models/parameter_prediction/fit_bayesian_xgboost.R genotypes.csv parameters.csv outer_folds.csv 1 outputs/parameters
```

The genotype table contains `Sample_ID,V1,...,V459` in marker order. The parameter table contains `Sample_ID,TS,PS,FDF,IE,TO,HF`, where `TO` is OT in the manuscript. The fold table contains `Sample_ID,outer_fold` for 210 accessions in five folds of 42. Hyperparameters are selected using tenfold cross-validation within the outer training set.

## Maturity residual network

[`model.py`](models/maturity_residual/model.py) defines the network. [`dataset.py`](models/maturity_residual/dataset.py) prepares the weather, SNP and GE-R inputs. Install the Python dependencies from [`requirements.txt`](models/maturity_residual/requirements.txt).

The weather input has 22 weekly steps with six features per step. Match the SNP rows and marker order to the prediction inputs. In the input table, `File_Number` is the accession ID, `Flowering_pre` stores the GE-R maturity prediction, and `Flowering_Day` stores the observed maturity date when supplied. Add the network's predicted residual to the GE-R baseline to obtain the corrected date.

## Figures

See the [plotting guide](plotting/README.md) for commands, input columns and dependencies. Figure 8a uses one SHAP plotting script for flowering and maturity. Figures 1a, 2 and 3 were assembled manually.
