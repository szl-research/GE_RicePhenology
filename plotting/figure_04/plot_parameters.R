library(ggplot2)
library(tidyr)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop("Usage: Rscript plot_parameters.R CALIBRATED.csv PHENOLOGY.csv OUTPUT_DIR")
}

gsp <- c("TS", "PS", "FDF", "IE", "OT", "HF")
read_parameters <- function(path) {
  table <- read.csv(path, fileEncoding = "UTF-8-BOM", check.names = FALSE)
  if (!"OT" %in% names(table)) names(table)[names(table) == "TO"] <- "OT"
  stopifnot(nrow(table) > 1L, all(gsp %in% names(table)),
            all(vapply(table[gsp], is.numeric, logical(1))))
  table
}

dir.create(args[3], recursive = TRUE, showWarnings = FALSE)
calibrated <- read_parameters(args[1])
theme_set(theme_bw(base_family = "serif", base_size = 12))
long <- pivot_longer(calibrated[gsp], everything(), names_to = "parameter", values_to = "value")
long <- long[is.finite(long$value), ]
long$parameter <- factor(long$parameter, levels = gsp)
values <- split(long$value, long$parameter)
stopifnot(all(lengths(values) > 1L))
cv <- vapply(values, function(x) 100 * sd(x) / mean(x), numeric(1))
cv_labels <- data.frame(parameter = factor(names(cv), levels = gsp),
                        label = sprintf("CV = %.2f%%", cv))

distribution <- ggplot(long, aes(x = 1, y = value)) +
  geom_violin(width = .87, trim = FALSE, fill = "#B3D4FF", color = "#3A78B5", na.rm = TRUE) +
  geom_boxplot(width = .08, fill = "white", outlier.size = .75) +
  geom_text(data = cv_labels, aes(x = 1.43, y = -Inf, label = label),
            inherit.aes = FALSE, hjust = 1, vjust = -.3, size = 3.4, family = "serif") +
  facet_wrap(vars(parameter), ncol = 3, scales = "free_y") +
  scale_x_continuous(breaks = NULL) +
  theme(panel.grid = element_blank(), strip.background = element_blank()) +
  labs(x = NULL, y = NULL)

ggsave(file.path(args[3], "Figure4a.pdf"), distribution,
       width = 9, height = 5.4, device = cairo_pdf)

paired <- read_parameters(args[2])
stopifnot(all(c("site", "anthesis", "maturity") %in% names(paired)),
          is.numeric(paired$anthesis), is.numeric(paired$maturity))
paired$site <- as.character(paired$site)
paired$site[paired$site == "0"] <- "Wuhan"
paired$site[paired$site == "1"] <- "Sanya"
stopifnot(all(c("Wuhan", "Sanya") %in% paired$site))
rows <- c("Wuhan\n(Anthesis)", "Wuhan\n(Maturity)", "Sanya\n(Anthesis)", "Sanya\n(Maturity)")
rho <- function(x, y) {
  keep <- is.finite(x) & is.finite(y)
  if (sum(keep) < 3L || sd(x[keep]) == 0 || sd(y[keep]) == 0) return(NA_real_)
  cor(x[keep], y[keep], method = "spearman")
}
heatmap_rows <- expand.grid(row = seq_along(rows), parameter = gsp, stringsAsFactors = FALSE)
heatmap_rows$rho <- mapply(function(row, parameter) {
  site <- rep(c("Wuhan", "Sanya"), each = 2L)[row]
  response <- rep(c("anthesis", "maturity"), 2L)[row]
  group <- paired[paired$site == site, ]
  rho(group[[parameter]], group[[response]])
}, heatmap_rows$row, heatmap_rows$parameter)
heatmap_rows$row <- factor(rows[heatmap_rows$row], levels = rev(rows))
heatmap_rows$parameter <- factor(heatmap_rows$parameter, levels = gsp)
limit <- max(.6, abs(heatmap_rows$rho), na.rm = TRUE)
heatmap <- ggplot(heatmap_rows, aes(parameter, row, fill = rho)) +
  geom_tile(color = "grey30", linewidth = .4) +
  geom_text(aes(label = ifelse(is.na(rho), "", sprintf("%.2f", rho))), family = "serif") +
  scale_x_discrete(position = "top", expand = expansion(0)) +
  scale_y_discrete(expand = expansion(0)) +
  scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B",
                       limits = c(-limit, limit), name = "Spearman rho", na.value = "grey95") +
  coord_fixed() +
  labs(x = NULL, y = NULL) +
  theme(panel.grid = element_blank(), axis.ticks = element_blank())
ggsave(file.path(args[3], "Figure4b.pdf"), heatmap, width = 8, height = 4.5, device = cairo_pdf)
