# Plot held-out RMSE and paired confidence intervals for Figure 7.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript plot_ablation.R ABLATION_SUMMARY.csv OUTPUT.pdf")
}

results <- read.csv(args[1], fileEncoding = "UTF-8-BOM")
required <- c("panel", "stage", "model", "rmse", "delta", "ci_low", "ci_high")
numeric_cols <- c("rmse", "delta", "ci_low", "ci_high")
stages <- c("Flowering", "Maturity")
input_models <- c("baseline", "baseline_weather", "baseline_snp", "full")
architecture_models <- c("mlp", "without_lstm", "without_transformer", "without_attention", "full")
stopifnot(all(required %in% names(results)),
          setequal(results$panel, c("inputs", "architecture")),
          setequal(results$stage, stages),
          !anyNA(results[c("panel", "stage", "model")]),
          !anyDuplicated(results[c("panel", "stage", "model")]),
          all(vapply(results[numeric_cols], is.numeric, logical(1))),
          all(is.finite(as.matrix(results[numeric_cols]))),
          all(results$rmse >= 0),
          all(results$ci_low <= results$delta & results$delta <= results$ci_high))

read_panel <- function(panel_name, model_order) {
  lapply(stages, function(stage_name) {
    rows <- results[results$panel == panel_name & results$stage == stage_name, ]
    if (!setequal(rows$model, model_order)) {
      stop("Unexpected model labels in the ", panel_name, " panel for ", stage_name, ".")
    }
    rows[match(model_order, rows$model), ]
  })
}

inputs <- read_panel("inputs", input_models)
architecture <- read_panel("architecture", architecture_models)
input_labels <- c("B+\u0394(B)", "B+\u0394(B,W)", "B+\u0394(B,S)", "B+\u0394(B,W,S)")
architecture_labels <- c("MLP-only", "w/o\nLSTM", "w/o\nTransformer", "w/o\nAttention", "Full\nmodel")
stage_colours <- c("#D55E00", "#0072B2")

draw_row <- function(data, labels, metric, panel = "") {
  bars <- metric == "rmse"
  n <- length(labels)
  centers <- list(seq_len(n), seq_len(n) + n + 0.7)
  par(mar = if (bars) c(2.5, 4.1, 2.0, 0.55) else c(2.6, 4.1, 0.35, 0.55),
      mgp = c(2.8, 0.65, 0), tcl = -0.21, las = 1, xaxs = "i", yaxs = "i")
  if (bars) {
    ymax <- max(9.3, max(vapply(data, function(d) max(d$rmse), numeric(1))) * 1.05)
    ylim <- c(0, ymax)
  } else {
    bounds <- unlist(lapply(data, function(d) c(d$ci_low, d$ci_high)))
    ylim <- range(c(-1.82, 0.20, bounds))
  }
  plot.new()
  plot.window(c(0.40, 2 * n + 1.30), ylim)
  ticks <- if (bars) c(0, 2.5, 5, 7.5) else c(-1.5, -1, -0.5, 0)
  if (diff(ylim) > if (bars) 9.3 else 2.02) ticks <- pretty(ylim, n = 4)
  axis(2, at = ticks, labels = sprintf("%.1f", ticks), font = 2, cex.axis = 0.93)
  segments(0.40, ylim[1], 0.40, ylim[2], lwd = 1.1)
  mtext(if (bars) "RMSE (days)" else "\u0394RMSE (days)", 2, las = 0, line = 2.75,
        font = 2, cex = 1.02)
  if (!bars) abline(h = 0, col = "grey45", lty = 2)
  for (i in seq_along(data)) {
    x <- centers[[i]]
    d <- data[[i]]
    segments(min(x) - 0.60, ylim[1], max(x) + 0.60, ylim[1], lwd = 1.1)
    if (bars) {
      rect(x - 0.28, 0, x + 0.28, d$rmse, col = stage_colours[i], lwd = 0.85)
      mtext(stages[i], side = 3, at = mean(x), line = 0.35, font = 2, cex = 1.15)
    } else {
      segments(x, d$ci_low, x, d$ci_high, col = stage_colours[i], lwd = 1.6)
      segments(x - 0.085, d$ci_low, x + 0.085, d$ci_low, col = stage_colours[i], lwd = 1.5)
      segments(x - 0.085, d$ci_high, x + 0.085, d$ci_high, col = stage_colours[i], lwd = 1.5)
      points(x, d$delta, pch = 16, cex = 1.22, col = stage_colours[i])
    }
    text(x, ylim[1] - diff(ylim) * 0.042, labels, xpd = NA, adj = c(0.5, 1),
         font = 2, cex = if (n == 5) 0.73 else 0.83)
  }
  if (nzchar(panel)) {
    mtext(panel, 3, adj = 0, at = grconvertX(0.012, "ndc", "user"),
          line = 0.35, font = 2, cex = 1.23)
  }
}

draw_figure <- function(output) {
  dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
  cairo_pdf(output, width = 8, height = 12, pointsize = 12)
  on.exit(dev.off())
  layout(matrix(1:4, 4, 1), heights = c(1.02, 1, 1.02, 1))
  par(family = "Times New Roman", cex = 1, oma = c(0.2, 0.4, 0.5, 0.25), mex = 0.85)
  draw_row(inputs, input_labels, "rmse", "(a)")
  draw_row(lapply(inputs, head, -1L), head(input_labels, -1L), "delta")
  draw_row(architecture, architecture_labels, "rmse", "(b)")
  draw_row(lapply(architecture, head, -1L), head(architecture_labels, -1L), "delta")
}

draw_figure(args[2])
