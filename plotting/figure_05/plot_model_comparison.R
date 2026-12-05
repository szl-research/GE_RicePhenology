library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript plot_model_comparison.R MODEL_METRICS.csv OUTPUT_DIR")
}
table <- read.csv(args[1], fileEncoding = "UTF-8-BOM")
metrics <- c("Pearson_r", "RMSE", "RMSE_CI95_lower", "RMSE_CI95_upper")
traits <- c("FDF", "HF", "IE", "PS", "TS", "OT")
models <- c("GBLUP", "RF", "Ridge", "XGBoost", "MLP")
colors <- c("#F4B2AB", "#B3CCDF", "#CCE5C5", "#DECCE0", "#F9D7A5")
stopifnot(all(c("GSP", "model", metrics) %in% names(table)))
table$GSP[table$GSP == "TO"] <- "OT"
table$model[table$model == "Random forest"] <- "RF"
stopifnot(setequal(table$GSP, traits), setequal(table$model, models),
          nrow(table) == length(traits) * length(models),
          !anyDuplicated(table[c("GSP", "model")]),
          all(is.finite(as.matrix(table[metrics]))),
          all(table$RMSE_CI95_lower <= table$RMSE_CI95_upper))
table$GSP <- factor(table$GSP, levels = traits)
table$model <- factor(table$model, levels = models)
dir.create(args[2], recursive = TRUE, showWarnings = FALSE)

theme_set(theme_classic(base_size = 12, base_family = "serif"))
dodge <- position_dodge(width = .86)
correlation <- ggplot(table, aes(GSP, Pearson_r, fill = model)) +
  geom_col(position = dodge, color = "grey35", linewidth = .25, width = .80) +
  geom_text(aes(label = sprintf("%.2f", Pearson_r),
                vjust = ifelse(Pearson_r >= 0, -.3, 1.15)),
            position = dodge, size = 3.2, family = "serif") +
  scale_fill_manual(values = colors) +
  scale_y_continuous(expand = expansion(mult = c(.07, .1))) +
  labs(x = NULL, y = "Pearson's r", fill = "Model") +
  theme(legend.position = "bottom")

rmse <- ggplot(table, aes(model, RMSE, fill = model)) +
  geom_col(color = "grey35", linewidth = .25, width = .75) +
  geom_errorbar(aes(ymin = RMSE_CI95_lower, ymax = RMSE_CI95_upper), width = .3) +
  geom_text(aes(y = RMSE_CI95_upper, label = sprintf("%.3f", RMSE)),
            vjust = -.5, size = 3.2, family = "serif") +
  facet_wrap(vars(GSP), ncol = 3L, scales = "free_y") +
  scale_fill_manual(values = colors, guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, .17))) +
  labs(x = NULL, y = "RMSE") +
  theme(strip.background = element_blank())

ggsave(file.path(args[2], "Figure5a.pdf"), correlation, width = 10, height = 4.8, device = cairo_pdf)
ggsave(file.path(args[2], "Figure5b.pdf"), rmse, width = 10, height = 6, device = cairo_pdf)
