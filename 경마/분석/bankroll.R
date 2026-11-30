# These scenarios use archived closing prices to study sensitivities.
# They require a separate, timestamped-quote dataset for an execution backtest.

block_ci <- function(delta, dates, weight = rep(1, length(delta))) {
  race_weeks <- as.Date(cut(dates, "week"))
  weeks <- seq(min(race_weeks), max(race_weeks), by = "week")
  totals <- vapply(weeks, function(week) sum(delta[race_weeks == week]), numeric(1))
  counts <- vapply(weeks, function(week) sum(weight[race_weeks == week]), numeric(1))
  n <- length(weeks)
  set.seed(20261127)
  boot <- replicate(4000, {
    starts <- sample.int(n, ceiling(n / 4), replace = TRUE)
    blocks <- as.vector(outer(0:3, starts, "+") - 1) %% n + 1
    ids <- blocks[seq_len(n)]
    denominator <- sum(counts[ids])
    if (denominator > 0) sum(totals[ids]) / denominator else NA_real_
  })
  c(delta = sum(delta) / sum(weight),
    lower = unname(quantile(boot, .025, na.rm = TRUE)),
    upper = unname(quantile(boot, .975, na.rm = TRUE)))
}

net_refund <- function(stake, odds) {
  gross <- round(stake * odds)
  exempt <- gross <= 100000 | (odds <= 100 & gross <= 2000000)
  gross - ifelse(exempt, 0, .22 * (gross - stake))
}

form_extensions <- list(
  velocity = c("recent_speed", "matched_speed_shift", "recent_early", "recent_late", "matched_late_shift"),
  connections = c("trainer_form", "pair_form_shift", "grade_shift", "distance_shift"),
  prior_market = c("past_market_n", "past_market_p", "past_market_residual")
)

select_runner <- function(test, p, min_edge) {
  # A 1,000-won reference quote fixes the candidates for all sizing rules.
  safe_odds <- net_refund(1000, test$win_odds) / 1000
  edge <- p * safe_odds - 1
  indices <- order(test$race, -edge, -p, test$gate)
  indices <- indices[!duplicated(test$race[indices])]
  eligible <- indices[edge[indices] > min_edge & safe_odds[indices] > 1]
  data.frame(date = test$date[eligible], won = test$won[eligible], odds = test$win_odds[eligible],
             p = p[eligible], kelly = edge[eligible] / (safe_odds[eligible] - 1))
}

simulate_budget <- function(candidates, method, budget, haircut) {
  # Use each day's opening balance. Scale stakes if their sum exceeds 10% of
  # opening cash and settle together at day's end. This avoids inventing an
  # intraday race order across venues.
  cash <- budget
  settlements <- numeric()
  turnover <- hits <- cash_bets <- refund_total <- 0
  batches <- split(seq_len(nrow(candidates)), candidates$date)
  days <- as.Date(names(batches))
  daily_stakes <- daily_profit <- numeric(length(days))
  for (j in seq_along(batches)) {
    race <- candidates[batches[[j]], ]
    if (method == "equal") {
      fraction <- rep(.01, nrow(race))
    } else {
      fraction <- pmin(.02, pmax(0, .25 * race$kelly))
    }
    fractions <- fraction * min(1, .10 / sum(fraction))
    stakes <- pmin(100000, 100 * floor(cash * fractions / 100 + 1e-10))
    if (method == "kelly_pool_equal" && any(stakes > 0)) {
      active <- which(stakes > 0)
      units <- sum(stakes) / 100
      base <- units %/% length(active)
      remainder <- units %% length(active)
      # The tie-break is independent of the realised race outcomes.
      stakes[active] <- 100 * (base + as.integer(seq_along(active) <= remainder))
    }
    stopifnot(sum(stakes) <= cash * .10 + 1e-5, all(stakes >= 0))
    refund <- race$won * net_refund(stakes, pmax(1, race$odds * (1 - haircut)))
    cash <- cash + sum(refund - stakes)
    stopifnot(cash >= 0)
    turnover <- turnover + sum(stakes)
    refund_total <- refund_total + sum(refund)
    cash_bets <- cash_bets + sum(stakes > 0)
    hits <- hits + sum(stakes > 0 & race$won == 1)
    settlements <- c(settlements, cash)
    daily_profit[j] <- sum(refund - stakes)
    daily_stakes[j] <- sum(stakes)
  }
  peaks <- cummax(c(budget, settlements))
  max_drawdown <- 100 * max(1 - c(budget, settlements) / peaks)
  stopifnot(abs(cash - budget - refund_total + turnover) < 1e-5)
  interval <- if (turnover > 0 && length(days) >= 2) {
    block_ci(daily_profit, days, weight = daily_stakes)[c("lower", "upper")]
  } else c(lower = NA_real_, upper = NA_real_)
  c(eligible = nrow(candidates), funded = cash_bets, hits = hits,
    end_won = cash, stakes_won = turnover, profit_won = cash - budget,
    roi = if (turnover > 0) 100 * (cash - budget) / turnover else NA_real_,
    lower = 100 * interval[["lower"]], upper = 100 * interval[["upper"]],
    max_drawdown = max_drawdown)
}

run_bankroll <- function(x, core, market, budget) {
  stopifnot(length(budget) == 1, is.finite(budget), budget >= 100, budget %% 100 == 0)
  velocity <- form_extensions$velocity
  connections <- form_extensions$connections
  prior_market <- form_extensions$prior_market
  stopifnot(all(c(velocity, connections, prior_market) %in% names(x)))
  scenario_rows <- feature_rows <- verification_rows <- list()
  for (year in c("2024", "2025", "2026")) {
    train <- market_rows(subset(x, date >= as.Date("2023-01-01") & format(date, "%Y") < year))
    test <- market_rows(subset(x, format(date, "%Y") == year))
    stopifnot(max(train$date) < min(test$date))
    # Each race has one winner, so Breslow and exact give the same likelihood.
    fit <- function(terms) fit_score(train, test, terms, method = "breslow")
    features <- c(core, velocity, connections, prior_market)
    predictions <- list(
      core = fit(core),
      velocity = fit(c(core, velocity)),
      details = fit(c(core, velocity, connections)),
      prior_market = fit(features),
      closing = fit(c(core, market)),
      closing_extended = fit(c(features, market)),
      market = test$market
    )
    race_metrics <- evaluate(test, predictions)
    metrics <- summary_metrics(race_metrics)
    feature_rows[[year]] <- data.frame(year = year, races = nrow(race_metrics), model = rownames(metrics),
                                      metrics, row.names = NULL)
    for (pair in list(c("velocity", "core"), c("details", "velocity"), c("prior_market", "details"),
                      c("closing_extended", "closing"))) {
      better <- pair[1]
      benchmark <- pair[2]
      difference <- race_metrics[[paste0(better, ".loss")]] - race_metrics[[paste0(benchmark, ".loss")]]
      change <- block_ci(difference, race_metrics$date)
      verification_rows[[length(verification_rows) + 1]] <- data.frame(
        year = year, added = better, previous = benchmark, as.list(change))
    }
    for (name in c("core", "prior_market", "closing", "closing_extended")) {
      for (min_edge in c(0, .10)) {
        candidates <- select_runner(test, predictions[[name]], min_edge)
        for (method in c("equal", "kelly_pool_equal", "quarter_kelly")) {
          for (haircut in c(0, .05, .10)) {
            result <- simulate_budget(candidates, method, budget, haircut)
            scenario_rows[[length(scenario_rows) + 1]] <- data.frame(
              year = year, model = name, min_edge = min_edge, method = method,
              haircut = haircut, budget = budget, as.list(result), check.names = FALSE)
          }
        }
      }
    }
  }
  keep <- c("year", "races", "model", "winner_hit", "log_loss", "brier")
  cat("FEATURE PERFORMANCE\n")
  write.csv(do.call(rbind, feature_rows)[keep], row.names = FALSE)
  cat("\nFEATURE COMPARISONS\n")
  write.csv(do.call(rbind, verification_rows), row.names = FALSE)
  cat("\nBANKROLL SCENARIOS\n")
  write.csv(do.call(rbind, scenario_rows), row.names = FALSE)
}
