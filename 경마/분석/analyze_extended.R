args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args) >= 2) args[2] else ""
roi_modes <- c("--roi-split", "--roi-fit", "--roi-test")
if (!length(args) || length(args) > 3 ||
    !mode %in% c("", "--backtest", "--bankroll", "--research", "--closing", roi_modes) ||
    (length(args) == 3 && !mode %in% c("--bankroll", "--closing", roi_modes)) ||
    (mode %in% c("--closing", roi_modes) && length(args) != 3)) {
  stop("Usage: Rscript analyze_extended.R features.csv [--backtest | --bankroll [budget] | --research | --closing rank_scores.csv | --roi-split/--roi-fit/--roi-test output_dir]")
}
backtest_only <- mode == "--backtest"
library(survival)
file_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_dir <- dirname(sub("^--file=", "", file_arg))
source(file.path(script_dir, "bankroll.R"))
x <- read.csv(args[1], fileEncoding = "UTF-8")
x$date <- as.Date(x$date)
stopifnot(!anyDuplicated(x[c("race", "gate")]))
if (!mode %in% roi_modes) stopifnot(all(tapply(x$top3, x$race, sum) == 3))

# Exclude the newly opened venue from models because it has no pre-2026 history.
x <- subset(x, track != "영천")
x$track <- factor(x$track)
x$weight_rel <- x$weight - ave(x$weight, x$race, FUN = mean)
x$gate_rel <- x$gate / ave(x$gate, x$race, FUN = max)
x$body_rel <- (x$body - ave(x$body, x$race, FUN = mean)) / 25
x$body_change_rel <- ifelse(abs(x$body_change) <= 60, 100 * x$body_change / x$body, 0)
x$body_change_abs <- abs(x$body_change_rel)
x$log_rest <- log1p(x$rest_days)
x$n31_60 <- x$n60 - x$n30
x$n61_90 <- x$n90 - x$n60
if (mode != "--roi-split") x$elo_rel <- x$elo_rel / 100
x$wet_gate <- x$wet * x$gate_rel
x$rain_gate <- grepl("비|눈", x$weather) * x$gate_rel
x$moisture_gate <- ifelse(is.na(x$moisture), 0, (x$moisture - 8) / 5) * x$gate_rel
x$short_gate <- (x$distance < 1400) * x$gate_rel

basic <- c("rating_rel", "unrated", "sex", "age", "weight_rel", "gate_rel",
           "history_n", "last_finish", "recent_finish", "log_rest")
activity <- c("n30", "n31_60", "n61_90", "form_trend")
strength <- c("elo_rel", "jockey_form")
body <- c("body_rel", "body_change_rel", "body_change_abs")
environment <- c("going_fit", "wet_gate", "rain_gate", "moisture_gate", "short_gate")

fit_coefficients <- function(train, terms, method) {
  model <- clogit(reformulate(c(terms, "strata(race)"), response = "won"),
                  data = train, method = method, na.action = na.fail)
  coefficients <- coef(model)
  stopifnot(all(is.finite(coefficients)))
  coefficients
}

score_coefficients <- function(test, terms, coefficients) {
  design <- model.matrix(reformulate(terms), data = test)
  score <- drop(design[, names(coefficients), drop = FALSE] %*% coefficients)
  weight <- exp(score - ave(score, test$race, FUN = max))
  weight / ave(weight, test$race, FUN = sum)
}

fit_score <- function(train, test, terms, method = "exact") {
  score_coefficients(test, terms, fit_coefficients(train, terms, method))
}

evaluate <- function(data, probs) {
  by_race <- split(seq_len(nrow(data)), data$race)
  rows <- lapply(by_race, function(i) {
    actual <- data$won[i]
    win <- which(actual == 1)
    results <- lapply(probs, function(p) {
      probability <- unname(p[i])
      order_idx <- order(-probability, data$gate[i])
      c(accuracy = actual[order_idx[1]], shortlist = mean(data$top3[i][order_idx[1:3]]),
        loss = -log(probability[win]), brier = sum((probability - actual)^2))
    })
    values <- unlist(results)
    data.frame(date = data$date[i[1]], track = data$track[i[1]], as.list(values), check.names = FALSE)
  })
  do.call(rbind, rows)
}

summary_metrics <- function(races) {
  result <- colMeans(races[-c(1, 2)])
  matrix(result, ncol = 4, byrow = TRUE,
         dimnames = list(sub("\\.accuracy$", "", names(result)[seq(1, length(result), by = 4)]),
                         c("winner_hit", "top3_precision", "log_loss", "brier")))
}

report_difference <- function(per_race, challenger, baseline, metric = "loss") {
  delta <- per_race[[paste(challenger, metric, sep = ".")]] -
           per_race[[paste(baseline, metric, sep = ".")]]
  cat(challenger, "-", baseline, metric, "\n")
  print(round(block_ci(delta, per_race$date), 5))
}

market_rows <- function(data) {
  one_winner <- ave(data$won, data$race, FUN = sum) == 1
  complete_odds <- ave(is.finite(data$win_odds) & data$win_odds >= 1, data$race, FUN = all) == 1
  data <- data[one_winner & complete_odds, ]
  data$market_log <- -log(data$win_odds)
  total_mass <- ave(exp(data$market_log), data$race, FUN = sum)
  stopifnot(all(total_mass > 1.15 & total_mass < 1.36))
  data$market <- exp(data$market_log) / total_mass
  data
}

market_terms <- c("market_log:track")
full_terms <- c(basic, activity, strength, body, environment)

if (mode %in% c("--bankroll", "--research", "--closing", roi_modes)) {
  if (mode %in% roi_modes) {
    source(file.path(script_dir, "roi.R"))
    run_roi(x, full_terms, market_terms, mode, args[3])
    quit(save = "no")
  }
  if (mode == "--closing") {
    source(file.path(script_dir, "closing.R"))
    run_closing(x, full_terms, market_terms, args[3])
    quit(save = "no")
  }
  if (mode == "--research") {
    source(file.path(script_dir, "research.R"))
    run_research(x, full_terms)
    quit(save = "no")
  }
  start_budget <- if (length(args) == 3) as.numeric(args[3]) else 100000
  run_bankroll(x, full_terms, market_terms, start_budget)
  quit(save = "no")
}

backtest_stakes <- function(test, models) {
  stake <- 1000
  opportunities <- length(unique(test$race))
  gross <- round(stake * test$win_odds)
  # For one 1,000-won single-win ticket, gross above 100,000 won
  # triggers withholding on the gain. Ignore sub-10-won rounding here.
  refund <- gross - ifelse(gross > 100000, .22 * (gross - stake), 0)

  simulate <- function(index, pick, probability) {
    net <- pick * (test$won[index] * refund[index] - stake)
    if (!any(pick)) return(c(bets = 0, wins = 0))
    ci <- block_ci(net / stake, test$date[index], weight = as.integer(pick))
    i <- index[pick]
    wins <- test$won[i] == 1
    paid <- refund[i][wins]
    c(bets = length(i), wins = sum(wins), miss_pct = 100 * mean(!wins),
      median_odds = median(test$win_odds[i]), mean_p_pct = 100 * mean(probability[i]),
      stake_won = stake * length(i), gross_refund = sum(gross[i][wins]),
      refund_won = sum(paid), net_won = sum(net), roi_pct = 100 * ci["delta"][[1]],
      roi_low = 100 * ci["lower"][[1]], roi_high = 100 * ci["upper"][[1]],
      predicted_roi_pct = 100 * mean(probability[i] * refund[i] / stake - 1),
      taxed_wins = sum(gross[i][wins] > 100000),
      top_win_refund = if (length(paid)) max(paid) else 0,
      roi_at_5pct_lower_refund = 100 * (.95 * sum(paid) / (length(i) * stake) - 1),
      roi_gross = 100 * (sum(gross[i][wins]) / (length(i) * stake) - 1))
  }
  for (model_name in names(models)) {
    probability <- models[[model_name]]
    value <- probability * refund / stake
    idx <- order(test$race, -value, -probability, test$gate)
    idx <- idx[!duplicated(test$race[idx])]
    stopifnot(length(idx) == opportunities)
    cat("\n", model_name, "\n")
    for (minimum in c(1, 1.10, 1.25, 1.50)) {
      cat("Minimum expected refund multiple", minimum, "\n")
      print(round(simulate(idx, value[idx] >= minimum, probability), 4))
    }
  }
  # Same historically eligible races, one ticket on the public favourite.
  idx <- order(test$race, test$win_odds, test$gate)
  idx <- idx[!duplicated(test$race[idx])]
  cat("\nMarket favourite\n")
  print(round(simulate(idx, rep(TRUE, length(idx)), test$market), 4))
}

for (year in c("2025", "2026")) {
  train <- market_rows(subset(x, date >= as.Date("2023-01-01") & format(date, "%Y") < year))
  test <- market_rows(subset(x, format(date, "%Y") == year))
  stopifnot(max(train$date) < min(test$date), all(test$n == ave(test$n, test$race, FUN = length)))
  cat("\n", year, "train starts", nrow(train), "test starts", nrow(test),
      "test races", length(unique(test$race)), "\n")
  if (backtest_only) {
    backtest_stakes(test, list(
      form = fit_score(train, test, full_terms),
      closing_combined = fit_score(train, test, c(market_terms, full_terms))
    ))
    next
  }

  models <- list(
    uniform = 1 / test$n,
    basic = fit_score(train, test, basic),
    activity = fit_score(train, test, c(basic, activity)),
    elo = fit_score(train, test, c(basic, activity, "elo_rel")),
    jockey = fit_score(train, test, c(basic, activity, strength)),
    strength = fit_score(train, test, c(basic, activity, strength, body)),
    context = fit_score(train, test, full_terms),
    market = test$market,
    calibrated = fit_score(train, test, market_terms),
    combined = fit_score(train, test, c(market_terms, full_terms))
  )
  per_race <- evaluate(test, models)
  print(round(summary_metrics(per_race), 5))
  for (pair in list(c("activity", "basic"), c("elo", "activity"), c("jockey", "elo"),
                    c("strength", "jockey"), c("context", "strength"),
                    c("calibrated", "market"), c("combined", "calibrated"))) {
    report_difference(per_race, pair[1], pair[2])
  }
  report_difference(per_race, "context", "basic", "shortlist")
  report_difference(per_race, "combined", "calibrated", "accuracy")
  report_difference(per_race, "context", "market")

  # Place dividends are used as a ranking only. Keep the eight-or-more
  # starter races, where the place pool covers the first three finishers.
  place_ok <- ave(is.finite(test$place_odds) & test$place_odds >= 1,
                  test$race, FUN = all) == 1 & test$n >= 8
  place_races <- evaluate(test[place_ok, ], list(
    win_market = test$market[place_ok], place_market = 1 / test$place_odds[place_ok]
  ))
  cat("Place-odds shortlist, races:", nrow(place_races), "\n")
  print(round(summary_metrics(place_races)[, "top3_precision"], 5))
  report_difference(place_races, "place_market", "win_market", "shortlist")

  cat("Per-venue winner log loss and race counts\n")
  for (venue in levels(test$track)) {
    races <- per_race[per_race$track == venue, ]
    cat(venue, nrow(races), "\n")
    print(round(summary_metrics(races)[, "log_loss"], 5))
  }

  cat("Raw-market calibration by predicted win probability\n")
  bands <- cut(test$market, c(0, .02, .05, .10, .20, .35, 1), include.lowest = TRUE)
  print(aggregate(cbind(mean_market_p = test$market, actual_win = test$won) ~ bands, FUN = mean))
  print(table(bands))
}

if (backtest_only) quit(save = "no")

# This outcome describes race pace, separately from predicting an entrant's rank.
# Cluster races from all venues by calendar week for the variance estimate.
race_data <- x[!duplicated(x$race), ]
median_clock <- tapply(x$finish_seconds, x$race, median, na.rm = TRUE)
race_data$sec_per_km <- 1000 * as.numeric(median_clock[race_data$race]) / race_data$distance
race_data <- subset(race_data, going_known == 1 & is.finite(sec_per_km) & nzchar(grade))
race_data$comparison <- interaction(race_data$track, race_data$distance, race_data$grade, drop = TRUE)
race_data$month <- format(race_data$date, "%m")
race_data$year <- format(race_data$date, "%Y")
pace <- lm(sec_per_km ~ 0 + comparison + month + year + track:wet, data = race_data,
           na.action = na.fail)
design <- model.matrix(pace)[, !is.na(coef(pace)), drop = FALSE]
block <- as.Date(cut(race_data$date, "week"))
block_scores <- rowsum(design * as.numeric(residuals(pace)), block)
inverse <- solve(crossprod(design))
blocks <- nrow(block_scores)
correction <- (blocks / (blocks - 1)) * ((nrow(design) - 1) / (nrow(design) - ncol(design)))
se <- sqrt(diag(correction * inverse %*% crossprod(block_scores) %*% inverse))
wet_terms <- grepl("track.*:wet$", names(se))
wet_effect <- coef(pace)[names(se)][wet_terms]
critical <- qt(.975, df = blocks - 1)
cat("\nWet versus dry, adjusted race pace in seconds per km, races:", nrow(race_data), "\n")
print(round(cbind(estimate = wet_effect, lower = wet_effect - critical * se[wet_terms],
                  upper = wet_effect + critical * se[wet_terms]), 3))
