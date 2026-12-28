# All commands start at the repository root.
source("visualization/r_helpers.R")

read_phase_ii <- function(name) {
  read.csv(file.path("data", "synthetic", "phase_ii", paste0(name, ".csv")))
}
phase_ii_dir <- function(name) {
  scenario_dir(file.path("phase_ii", name))
}
