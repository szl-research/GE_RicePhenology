library(data.table)
library(CMplot)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop("Usage: Rscript snp_density.R POP1.map POP2.map OUTPUT_DIR")
}

dir.create(args[3], recursive = TRUE, showWarnings = FALSE)

plot_density <- function(path, output) {
  markers <- fread(path, header = FALSE, select = c(1L, 2L, 4L), colClasses = "character")
  names(markers) <- c("Chromosome", "SNP", "Position")
  markers[, Chromosome := as.integer(Chromosome)]
  markers[, Position := as.numeric(Position)]
  stopifnot(nrow(markers) > 0, !anyNA(markers), all(markers$Position > 0),
            all(markers$Chromosome %in% 1:12))
  cairo_pdf(output, width = 11, height = 8)
  on.exit(dev.off())
  CMplot(as.data.frame(markers[, .(SNP, Chromosome, Position)]), plot.type = "d",
         bin.size = 1e6, chr.den.col = c("darkgreen", "yellow", "red"),
         file.output = FALSE, verbose = FALSE)
}

plot_density(args[1], file.path(args[3], "Figure1d.pdf"))
plot_density(args[2], file.path(args[3], "Figure1e.pdf"))
