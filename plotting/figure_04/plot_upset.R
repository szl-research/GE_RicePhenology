library(UpSetR)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript plot_upset.R MARKER_LISTS_DIR OUTPUT_DIR")
}
dir.create(args[2], recursive = TRUE, showWarnings = FALSE)

methods <- c("3VmrMLM", "mrMLM", "FASTmrMLM", "ISIS EM-BLASSO")
colors <- c("#984EA3", "#4DAF4A", "#377EB8", "#E41A1C")

plot_trait <- function(trait) {
  list_file <- file.path(args[1], paste0(trait, ".csv"))
  markers <- read.csv(list_file, fileEncoding = "UTF-8-BOM",
                      check.names = FALSE, colClasses = "character")
  names(markers)[names(markers) == "IIIVmrMLM"] <- "3VmrMLM"
  stopifnot(all(methods %in% names(markers)))
  sets <- lapply(markers[methods], function(x) {
    x <- gsub("\u00A0", " ", x, fixed = TRUE)
    x <- gsub("[\u200B\uFEFF]", "", x)
    x <- trimws(x)
    # Numeric marker IDs use variable zero padding in the input lists.
    x <- sub("^0+(?=[0-9]+$)", "", x, perl = TRUE)
    unique(x[!is.na(x) & nzchar(x)])
  })
  stopifnot(sum(lengths(sets)) > 0L)
  cairo_pdf(file.path(args[2], paste0("Figure4e_", trait, ".pdf")), width = 8, height = 6)
  on.exit(dev.off())
  plot <- upset(fromList(sets), sets = rev(methods), keep.order = TRUE,
                nintersects = 30, order.by = "freq",
                mainbar.y.label = "Intersection size", sets.x.label = "Set size",
                main.bar.color = "#304c9c", matrix.color = "#304c9c", sets.bar.color = rev(colors),
                mb.ratio = c(.68, .32), text.scale = c(1.5, 1.25, 1.2, 1.2, 1.1, 1.3))
  print(plot, newpage = FALSE)
  grid::grid.text(trait, x = .93, y = .93, gp = grid::gpar(fontface = "bold", fontsize = 16))
}

for (trait in c("FDF", "HF", "IE", "PS", "OT", "TS")) plot_trait(trait)
