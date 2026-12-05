library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript plot_predictions.R PARAMETER_PREDICTIONS.csv OUTPUT_DIR")
}
data <- read.csv(args[1], check.names = FALSE, fileEncoding = "UTF-8-BOM")
out <- args[2]
required <- c("trait", "split", "calibrated", "predicted")
stopifnot(all(required %in% names(data)))
data$trait[data$trait == "TO"] <- "OT"
stopifnot(all(data$trait %in% c("TS", "PS", "FDF", "IE", "OT", "HF")),
          setequal(data$split, c("train", "test")),
          all(is.finite(data$calibrated)), all(is.finite(data$predicted)))
traits <- c("PS", "FDF", "OT")
stopifnot(all(traits %in% data$trait))
dir.create(out, recursive = TRUE, showWarnings = FALSE)

set_colors <- c("Train" = "#1B9E77", "Test" = "#E64B35")

calc_metrics <- function(df) {
  rmse <- sqrt(mean((df$predicted - df$calibrated)^2))
  stopifnot(nrow(df) >= 2L, sd(df$calibrated) > 0, sd(df$predicted) > 0)
  reference_mean <- mean(df$calibrated)
  stopifnot(reference_mean > 0)
  c(r = cor(df$calibrated, df$predicted), RMSE = rmse,
    NRMSE = 100 * rmse / reference_mean)
}

plot_one_trait <- function(trait) {
  for_trait <- data[data$trait == trait, ]
  plot_cols <- c("calibrated", "predicted")
  train <- for_trait[for_trait$split == "train", plot_cols]
  test <- for_trait[for_trait$split == "test", plot_cols]
  rmse_unit <- if (trait == "OT") " \u00b0C" else ""

  m_train <- calc_metrics(train)
  m_test  <- calc_metrics(test)

  train$Set <- "Train"
  test$Set  <- "Test"
  plot_data <- rbind(train, test)

  all_range <- range(c(plot_data$calibrated, plot_data$predicted), na.rm = TRUE)
  pad <- diff(all_range) * 0.08
  lims <- c(all_range[1] - pad, all_range[2] + pad)

  x_text <- lims[1] + diff(lims) * 0.02
  y_top  <- lims[2] - diff(lims) * 0.02

  step <- diff(lims) * 0.05
  gap  <- diff(lims) * 0.01

  metrics_lines <- data.frame(
    Set = rep(c("Train", "Test"), each = 3L),
    x = x_text,
    y = c(
      y_top,
      y_top - step,
      y_top - 2 * step,
      y_top - 3 * step - gap,
      y_top - 4 * step - gap,
      y_top - 5 * step - gap
    ),
    label = c(
      sprintf("r = %.2f", m_train["r"]),
      sprintf("RMSE = %.3f%s", m_train["RMSE"], rmse_unit),
      sprintf("NRMSE = %.2f%%", m_train["NRMSE"]),
      sprintf("r = %.2f", m_test["r"]),
      sprintf("RMSE = %.3f%s", m_test["RMSE"], rmse_unit),
      sprintf("NRMSE = %.2f%%", m_test["NRMSE"])
    )
  )

  p <- ggplot(plot_data, aes(x = calibrated, y = predicted, color = Set)) +
    geom_point(size = 3, alpha = 0.7) +
    geom_abline(intercept = 0, slope = 1, color = "red",
                linetype = "dashed", linewidth = 1) +
    geom_text(
      data = metrics_lines,
      aes(x = x, y = y, label = label, color = Set),
      hjust = 0, vjust = 1,
      size = 4.5,
      fontface = "bold",
      show.legend = FALSE
    ) +
    scale_color_manual(values = set_colors) +
    labs(
      x = "Model-Calibrated Value",
      y = "SNP-Predicted Value",
      title = trait,
      color = NULL
    ) +
    coord_fixed(xlim = lims, ylim = lims) +
    theme_bw(base_family = "serif") +
    theme(
      legend.position = "inside",
      legend.position.inside = c(0.98, 0.02),
      legend.justification = c(1, 0),
      legend.background = element_blank(),
      legend.key = element_blank()
    )

  out_path <- file.path(out, paste0("Figure5c_", trait, ".pdf"))
  ggsave(out_path, p, device = cairo_pdf, width = 6, height = 6)
  message("Saved: ", out_path)
}

invisible(lapply(traits, plot_one_trait))
