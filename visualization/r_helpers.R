# Run scripts from the repository root. Install ggplot2 before first use.
library(ggplot2)

read_dataset <- function(name) {
  read.csv(file.path("data", "synthetic", paste0(name, ".csv")))
}

scenario_dir <- function(name) {
  path <- file.path(Sys.getenv("DS_OUTPUT_DIR", "outputs/r"), name)
  dir.create(path, recursive = TRUE, showWarnings = FALSE)
  path
}

save_plot <- function(plot, path, width = 9, height = 6) {
  ggsave(path, plot = plot, width = width, height = height, dpi = 160)
}
