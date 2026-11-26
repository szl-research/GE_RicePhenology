# Pop1 outer-fold SNP-to-GSP prediction with inner Bayesian optimization.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5L) {
  stop("Usage: Rscript fit_bayesian_xgboost.R GENOTYPES.csv PARAMETERS.csv FOLDS.csv FOLD OUTPUT_DIR")
}
fold <- as.integer(args[4])
stopifnot(fold %in% seq_len(5L))
out <- args[5]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
suppressPackageStartupMessages(library(xgboost))
bayesian <- loadNamespace("ParBayesianOptimization")
threads <- 2L

read_input <- function(path) {
  read.csv(path, fileEncoding = "UTF-8-BOM", check.names = FALSE)
}

make_parameters <- function(eta, max_depth, subsample, colsample_bytree) {
  list(booster = "gbtree", objective = "reg:squarederror", eval_metric = "rmse",
       eta = eta, max_depth = as.integer(max_depth), subsample = subsample,
       colsample_bytree = colsample_bytree, nthread = threads)
}

parameter_cv <- function(params, training) {
  xgb.cv(params = params, data = training, nrounds = 2000L, nfold = 10L,
         early_stopping_rounds = 50L, verbose = 0L)
}

assignment <- read_input(args[3])
genotypes <- read_input(args[1])
observations <- read_input(args[2])
traits <- c("TS", "PS", "FDF", "IE", "TO", "HF")
stopifnot(
  "Sample_ID" %in% colnames(genotypes), "Sample_ID" %in% colnames(observations),
  all(c("Sample_ID", "outer_fold") %in% colnames(assignment)),
  !anyNA(assignment$Sample_ID), !anyDuplicated(assignment$Sample_ID),
  length(assignment$outer_fold) == 210L, all(assignment$outer_fold %in% 1:5),
  !anyDuplicated(genotypes$Sample_ID), !anyDuplicated(observations$Sample_ID)
)
train_ids <- assignment$Sample_ID[assignment$outer_fold != fold]
test_ids <- assignment$Sample_ID[assignment$outer_fold == fold]
train_index <- seq_along(train_ids)
test_index <- length(train_ids) + seq_along(test_ids)
genotype_index <- match(c(train_ids, test_ids), genotypes$Sample_ID)
observation_index <- match(c(train_ids, test_ids), observations$Sample_ID)
stopifnot(length(train_ids) == 168L, length(test_ids) == 42L,
          !anyNA(genotype_index), !anyDuplicated(genotype_index),
          !anyNA(observation_index), !anyDuplicated(observation_index))
x <- as.matrix(genotypes[genotype_index, setdiff(colnames(genotypes), "Sample_ID"), drop = FALSE])
y <- observations[observation_index, traits, drop = FALSE]
stopifnot(identical(colnames(x), paste0("V", seq_len(459L))), all(is.finite(as.matrix(y))))
testing <- xgb.DMatrix(x[test_index, , drop = FALSE], nthread = threads)
work <- out

for (trait in traits) {
  prefix <- file.path(work, sprintf("fold%d_%s", fold, trait))
  prediction_file <- paste0(prefix, "_predictions.csv")
  training_file <- paste0(prefix, "_training_predictions.csv")
  set.seed(2025L)
  training <- xgb.DMatrix(x[train_index, , drop = FALSE], label = y[[trait]][train_index], nthread = threads)
  score <- function(eta, max_depth, subsample, colsample_bytree) {
    cv <- parameter_cv(make_parameters(eta, max_depth, subsample, colsample_bytree), training)
    list(Score = -min(cv$evaluation_log$test_rmse_mean), nrounds = cv$best_iteration)
  }
  bounds <- list(eta = c(0.005, 0.1), max_depth = c(1L, 4L),
                 subsample = c(0.6, 0.9), colsample_bytree = c(0.6, 0.9))
  if (trait == "HF") {
    # HF uses a fixed tree depth of 1.
    bounds$max_depth <- NULL
    objective <- function(eta, subsample, colsample_bytree) score(eta, 1L, subsample, colsample_bytree)
  } else {
    objective <- score
  }

  cat("Starting", fold, trait, "\n")
  flush.console()
  optimization <- bayesian$bayesOpt(FUN = objective, bounds = bounds, initPoints = 10L, iters.n = 10L,
                                   acq = "ei", parallel = FALSE, verbose = 0L)
  best <- bayesian$getBestPars(optimization)
  search <- as.data.frame(optimization$scoreSummary)
  if (trait == "HF") {
    best$max_depth <- 1L
    search$max_depth <- 1L
  }
  stopifnot(nrow(search) >= 10L, all(is.finite(search$Score)))
  final_parameters <- do.call(make_parameters, best)
  final_cv <- parameter_cv(final_parameters, training)
  rounds <- final_cv$best_iteration
  stopifnot(is.finite(rounds), rounds >= 1L)
  model <- xgboost(data = training, params = final_parameters, nrounds = rounds, verbose = 0L)
  predictions <- data.frame(Sample_ID = test_ids, outer_fold = fold, trait = trait,
                            calibrated = y[[trait]][test_index], predicted = predict(model, testing))
  stopifnot(all(is.finite(predictions$predicted)))
  selected <- data.frame(outer_fold = fold, trait = trait, eta = best$eta, max_depth = best$max_depth,
                         subsample = best$subsample, colsample_bytree = best$colsample_bytree,
                         trial_count = nrow(search), bayes_cv_rmse = -max(search$Score), nrounds = rounds,
                         final_cv_rmse = final_cv$evaluation_log$test_rmse_mean[rounds],
                         bayes_stop_status = paste(optimization$stopStatus, collapse = " | "))
  write.csv(cbind(outer_fold = fold, trait = trait, search), paste0(prefix, "_search.csv"), row.names = FALSE)
  write.csv(selected, paste0(prefix, "_selected.csv"), row.names = FALSE)
  training_predictions <- data.frame(Sample_ID = train_ids, outer_fold = fold, trait = trait,
                                     calibrated = y[[trait]][train_index], predicted = predict(model, training))
  stopifnot(all(is.finite(training_predictions$predicted)))
  write.csv(training_predictions, training_file, row.names = FALSE)
  write.csv(predictions, prediction_file, row.names = FALSE)
  cat("Complete", fold, trait, "candidates", nrow(search), "rounds", rounds, "\n")
  flush.console()
}
