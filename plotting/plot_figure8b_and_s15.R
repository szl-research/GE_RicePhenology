# Figure 8b and Figure S15 plotting, using paired phenology predictions.
library(ggplot2)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript plot_figure8b_and_s15.R PHENOLOGY_PREDICTIONS.csv OUTPUT_DIR")
}
d <- read.csv(args[1], check.names = FALSE, fileEncoding = "UTF-8-BOM")
out <- args[2]
stage_column <- c(Flowering = "flowering", Maturity = "maturity")
model_names <- c("RiceGrow", "GE-R", "R-C")
key <- c("sample_id", "environment", "stage")
pred_cols <- c("observed", "ricegrow", "ge_r", "residual_corrected")
stopifnot(all(c(key, pred_cols) %in% names(d)), nrow(d) > 0L, !anyNA(d[key]),
          !anyDuplicated(d[key]), setequal(d$stage, stage_column),
          all(vapply(d[pred_cols], is.numeric, logical(1))),
          all(is.finite(as.matrix(d[pred_cols]))))
dir.create(out, recursive = TRUE, showWarnings = FALSE)

series <- function(stage, model) {
  s <- d[d$stage == stage_column[[stage]], ]
  col <- c(RiceGrow = "ricegrow", `GE-R` = "ge_r", `R-C` = "residual_corrected")
  data.frame(obs = s$observed, pred = s[[col[[model]]]])
}

calc_metrics <- function(d) {
  stopifnot(nrow(d) >= 2, all(is.finite(as.matrix(d))))
  observed_range <- diff(range(d$obs))
  observed_mean <- mean(d$obs)
  stopifnot(observed_range > 0, observed_mean > 0)
  residual <- d$pred - d$obs
  rmse <- sqrt(mean(residual^2))
  nrmse <- rmse / observed_mean
  data.frame(n = nrow(d), RMSE_days = rmse, observed_range_days = observed_range,
             NRMSE_pct = 100 * nrmse,
             R2 = 1 - sum(residual^2) / sum((d$obs - observed_mean)^2),
             accuracy = 1 - nrmse, observed_mean_days = observed_mean)
}
metrics <- do.call(rbind, lapply(names(stage_column), function(st) {
  do.call(rbind, lapply(model_names, function(mod) {
    data.frame(stage = st, model = mod, calc_metrics(series(st, mod)))
  }))
}))
write.csv(metrics, file.path(out, "phenology_metrics.csv"), row.names = FALSE)
font <- "Times New Roman"
save_panel <- function(plot, dir, name, width, height) {
  ggsave(file.path(dir, paste0(name, ".pdf")), plot, device = cairo_pdf,
         width = width, height = height, bg = "white")
  grDevices::png(file.path(dir, paste0(name, ".png")), width = width,
                 height = height, units = "in", res = 600, type = "cairo", bg = "white")
  on.exit(grDevices::dev.off())
  print(plot)
}
phenology_scatter <- function(stage, mod) {
  d <- series(stage, mod)
  m <- calc_metrics(d)
  label <- sprintf("RMSE = %.2f days\nNRMSE = %.2f%%\nR\u00b2 = %.2f",
                   m$RMSE_days, m$NRMSE_pct, m$R2)
  lim <- range(as.matrix(d))
  lim <- lim + c(-1, 1) * diff(lim) * .05
  ticks <- pretty(lim, n = 5)
  point_colour <- if (stage == "Maturity") "#FF8C00" else "#A1D6B2"
  ggplot(d, aes(obs, pred)) +
    geom_point(color = point_colour, size = 2, alpha = .7) +
    geom_abline(intercept = 0, slope = 1, color = "red", linetype = "dashed", linewidth = .85) +
    scale_x_continuous(breaks = ticks, expand = c(0, 0)) +
    scale_y_continuous(breaks = ticks, expand = c(0, 0)) +
    coord_fixed(xlim = lim, ylim = lim) +
    annotate("text", x = lim[1] + .04 * diff(lim), y = lim[2] - .04 * diff(lim), label = label, hjust = 0, vjust = 1,
             family = font, fontface = "bold", size = 5, color = "darkred", lineheight = 1.1) +
    labs(x = "Observed Days", y = "Predicted Days") +
    theme_bw(base_size = 14, base_family = font) +
    theme(axis.text = element_text(size = 13, color = "black"),
          axis.title = element_text(size = 14, face = "bold"),
          panel.grid.major = element_line(colour = "grey92", linewidth = .35),
          panel.grid.minor = element_line(colour = "grey96", linewidth = .25))
}
for (stage in names(stage_column)) {
  for (i in seq_along(model_names)) {
    mod <- model_names[i]
    save_panel(phenology_scatter(stage, mod), out,
               paste("FigS15", letters[i], stage, mod, sep = "_"), 5, 5)
  }
}

diffs <- do.call(rbind, lapply(names(stage_column), function(st) {
  m <- subset(metrics, stage == st)
  ge_rmse <- m$RMSE_days[m$model == "GE-R"]
  rc_rmse <- m$RMSE_days[m$model == model_names[3]]
  data.frame(stage = st, GE_R_days = ge_rmse, RC_days = rc_rmse,
             RMSE_reduction_pct = 100 * (ge_rmse - rc_rmse) / ge_rmse)
}))
write.csv(diffs, file.path(out, "rmse_reduction.csv"), row.names = FALSE)
barplot <- ggplot(diffs, aes(stage, RMSE_reduction_pct, fill = stage)) +
  geom_col(width = .60, colour = "grey20", linewidth = .45) +
  geom_text(aes(label = sprintf("%.1f%%", RMSE_reduction_pct)), vjust = ifelse(diffs$RMSE_reduction_pct >= 0, -.45, 1.3),
            size = 6.5, fontface = "bold", family = font) +
  scale_fill_manual(values = c(Flowering = "#2E8B57", Maturity = "#D95F02")) +
  scale_x_discrete(labels = c(Flowering = "Flowering Stage", Maturity = "Maturity Stage")) +
  scale_y_continuous(breaks = seq(0, 40, 5), expand = expansion(mult = c(0, .16))) +
  labs(x = NULL, y = "RMSE improvement (%)") +
  theme_classic(base_size = 18, base_family = font) +
  theme(legend.position = "none", axis.text = element_text(colour = "black"),
        axis.text.x = element_text(face = "bold"), axis.title.y = element_text(face = "bold", size = 17),
        plot.caption = element_text(size = 10.5, hjust = 0, margin = margin(t = 8)),
        plot.margin = margin(9, 12, 8, 8))
save_panel(barplot, out, "Fig8b_left_RMSE_reduction", 6, 4.7)

wf <- do.call(rbind, lapply(names(stage_column), function(st) {
  a <- subset(metrics, stage == st)$accuracy
  y_floor <- min(.94, floor((min(metrics$accuracy) - .006) * 100) / 100)
  data.frame(stage = paste(st, "prediction"), x = 1:4,
             start = c(y_floor, a[1], a[2], y_floor), end = c(a, a[3]),
             fill = c(if (st == "Flowering") "#E4F3E8" else "#FCEBD9",
                      "#D98C6A", "#5DAE9E", if (st == "Flowering") "#3FA16C" else "#E28C3A"),
             label = c(sprintf("%.3f", a[1]), sprintf("%+.3f", diff(a)), sprintf("%.3f", a[3])))
}))
wf$label_y <- ifelse(wf$x == 2, pmin(wf$start, wf$end) - .0039,
                     pmax(wf$start, wf$end) + .0031)
y_floor <- min(wf$start)
wfplot <- ggplot(wf) +
  geom_segment(data = subset(wf, x < 4), aes(x = x + .37, xend = x + .63, y = end, yend = end),
               linetype = "dashed", linewidth = .38, colour = "grey35") +
  geom_rect(aes(xmin = x - .37, xmax = x + .37, ymin = pmin(start, end),
                ymax = pmax(start, end), fill = fill), colour = "grey30", linewidth = .42) +
  geom_text(aes(x = x, y = label_y, label = label), family = font, size = 4.6) +
  facet_wrap(~stage, nrow = 1) + scale_fill_identity() +
  scale_x_continuous(breaks = 1:4, labels = c("RiceGrow", "G-E\nmodel", "R-C\nmodel", "Final"),
                     expand = expansion(add = .10)) +
  scale_y_continuous(breaks = pretty(c(y_floor, max(wf$label_y)), n = 5), expand = c(0, 0)) +
  coord_cartesian(ylim = c(y_floor, max(.9815, max(wf$label_y) + .004))) +
  labs(x = NULL, y = "Model accuracy (1 - NRMSE)") +
  theme_classic(base_size = 15, base_family = font) +
  theme(strip.background = element_blank(), strip.text = element_text(face = "bold", size = 15),
        axis.text = element_text(colour = "black"), axis.text.x = element_text(size = 12),
        panel.spacing = grid::unit(1, "lines"),
        plot.caption = element_text(size = 10.5, hjust = 0, margin = margin(t = 6)),
        plot.margin = margin(8, 8, 5, 6))
save_panel(wfplot, out, "Fig8b_right_waterfall", 7.6, 3.85)
