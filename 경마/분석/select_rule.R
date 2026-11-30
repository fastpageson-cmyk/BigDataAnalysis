# Pick the order rule for the forward test from every labelled post-calibration race
# (2025-07-01 to 2026-11-22), with lightgbm_base probabilities frozen.
# The grid matches compare_policy.R. Rules are ranked by the lower end of the 95%
# 4-week block interval, not by ROI, so a few lucky payouts carry less weight.
# Usage: Rscript select_rule.R ml_holdout roi_holdout/test_2026_labels.csv.gz output.csv
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "bankroll.R"))
source(file.path(dirname(script), "roi.R"))

key <- function(data) paste(data$date, data$race, data$gate)
read <- function(path) {
  x <- read.csv(path, fileEncoding = "UTF-8")
  x$date <- as.Date(x$date)
  x
}
valid <- read(gzfile(file.path(args[1], "valid_probabilities.csv.gz")))
test <- read(gzfile(file.path(args[1], "test_probabilities.csv.gz")))
labels <- read.csv(args[2], fileEncoding = "UTF-8")
test[roi_target] <- labels[match(key(test), key(labels)), roi_target]
cols <- c("date", "race", "gate", "track", "n", "win_odds", "place_odds", "lightgbm_base", roi_target)
valid[setdiff(roi_target, names(valid))] <- NA
x <- rbind(valid[valid$date >= as.Date("2025-07-01"), cols], test[cols])
x <- roi_market(x)
stopifnot(!anyNA(x$won), !anyNA(x$official_win_dividend[x$won == 1]))
roi_check_labels(x)

shapes <- rbind(roi_rule(0, Inf, 1, "fixed", 1, .01, .10)[4:8],
                roi_rule(0, Inf, 1, "fixed", 1, .05, .50)[4:8],
                roi_rule(0, Inf, 1, "kelly", .25, .02, .10)[4:8],
                roi_rule(0, Inf, 1, "kelly", 1, .15, .50)[4:8],
                roi_rule(0, Inf, 1, "edge", .25, .10, .50)[4:8])
shapes$funding[2] <- "bank_profit"
venues <- roi_venues(x)
grid <- list()
for (edge in c(0, .05, .10, .20)) {
  for (max_odds in c(5, 10, 20, 40, Inf)) {
    pick <- roi_plans(x, x$lightgbm_base, edge, max_odds)
    for (s in seq_len(nrow(shapes))) {
      rule <- cbind(roi_rule(edge, max_odds, 1, "fixed", 1, .01, .10)[1:3], shapes[s, ])
      perf <- roi_wallet(roi_orders(x, pick, rule, venues), x, rule, detailed = TRUE)
      grid[[length(grid) + 1L]] <- data.frame(model = "lightgbm_base", rule, as.list(perf))
    }
  }
}
grid <- do.call(rbind, grid)
grid <- grid[order(-(grid$races >= 100), -grid$lower, -grid$roi), ]
write.csv(grid, args[3], row.names = FALSE)
print(head(grid[c("edge", "odds", "method", "multiplier", "race_cap", "day_cap", "funding",
                  "races", "hits", "stakes", "net", "roi", "lower", "upper")], 8), row.names = FALSE)
