selected_calibration <- function(x, labels, predicted, ledger, policy) {
  odds <- x$win_odds[ledger$index]
  bands <- cut(odds, c(0, 5, 10, 20, 40, Inf), include.lowest = TRUE)
  do.call(rbind, lapply(split(seq_len(nrow(ledger)), bands, drop = TRUE), function(j) {
    i <- ledger$index[j]
    data.frame(policy, odds = as.character(bands[j[1]]), bets = length(i),
               exp_wins = sum(predicted[i]), actual_wins = sum(labels$won[i]),
               predicted = mean(predicted[i]), actual = mean(labels$won[i]),
               breakeven = mean(ledger$stake[j] / net_refund(ledger$stake[j], odds[j])),
               stake = sum(ledger$stake[j]), profit = sum(ledger$refund[j] - ledger$stake[j]),
               roi = sum(ledger$refund[j]) / sum(ledger$stake[j]) - 1)
  }))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 2) stop("Usage: Rscript audit_calibration.R previous_holdout_dir output.csv")
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  source(file.path(dirname(script), "bankroll.R"))
  source(file.path(dirname(script), "roi.R"))
  load <- function(f) read.csv(file.path(args[1], f), fileEncoding = "UTF-8")
  x <- load("test_features.csv.gz")
  x$date <- as.Date(x$date)
  venues <- roi_venues(x)
  x <- roi_market(x)
  lock <- readRDS(file.path(args[1], "locked_policy.rds"))
  key <- function(x) paste(x$date, x$race, x$gate)
  y <- load("test_2026_labels.csv.gz")
  p <- load("test_predictions.csv.gz")
  y <- y[match(key(x), key(y)), ]
  p <- p[match(key(x), key(p)), ]
  stopifnot(identical(key(x), key(y)), identical(key(x), key(p)))
  rules <- list(locked = lock$champion,
                previous_equal = roi_rule(.10, Inf, 1, "fixed", 1, .01, .10),
                previous_kelly = roi_rule(0, Inf, 1, "kelly", .25, .02, .10))
  scores <- list(locked = p$locked_policy,
                 previous_equal = roi_blend(p$win_place_form, p$market, lock$prev_blend),
                 previous_kelly = p$win_form)
  out <- do.call(rbind, lapply(names(rules), function(name) {
    r <- rules[[name]]
    probability <- scores[[name]]
    orders <- roi_orders(x, roi_plans(x, probability, r$edge, r$odds), r, venues)
    ledger <- roi_wallet(orders, y, r, ledger = TRUE)
    selected_calibration(x, y, probability, ledger, name)
  }))
  write.csv(out, args[2], row.names = FALSE)
}
