run_closing <- function(data, core_terms, market_terms, score_file) {
  scores <- read.csv(score_file, fileEncoding = "UTF-8")
  score_keys <- paste(scores$race, scores$gate)
  stopifnot(!anyDuplicated(score_keys), all(is.finite(scores$rank_form)))
  data <- subset(data, date >= as.Date("2023-01-01"))
  data <- market_rows(data)
  data <- data[ave(is.finite(data$place_odds) & data$place_odds >= 1,
                   data$race, FUN = all) == 1, ]
  data$place_log <- -log(data$place_odds)
  extended <- c(core_terms, unlist(form_extensions, use.names = FALSE))
  direct_terms <- c(market_terms, "place_log", extended)
  previous <- NULL
  metric_rows <- loss_rows <- money_rows <- candidate_rows <- blend_rows <- list()
  for (year in 2024:2026) {
    cutoff <- as.Date(paste0(year, "-01-01"))
    train <- subset(data, date < cutoff)
    test <- subset(data, format(date, "%Y") == year)
    index <- match(paste(test$race, test$gate), score_keys)
    stopifnot(!anyNA(index), max(train$date) < min(test$date))
    test$rank_form <- scores$rank_form[index]
    test$form_log <- log(fit_score(train, test, extended, "breslow"))
    test$direct_place <- fit_score(train, test, direct_terms, "breslow")
    if (is.null(previous)) {
      previous <- test
      next
    }

    stopifnot(max(previous$date) < min(test$date))
    calibrate <- function(terms) fit_score(previous, test, terms, "breslow")
    winners <- previous$won == 1
    blend <- optimize(function(weight) {
      p <- weight * previous$direct_place[winners] + (1 - weight) * previous$market[winners]
      mean(-log(p))
    }, interval = c(0, 1), tol = 1e-7)$minimum
    blend_rows[[length(blend_rows) + 1]] <- data.frame(year = year, direct_weight = blend)
    predictions <- list(
      market_raw = test$market,
      market_win = calibrate(market_terms),
      market_win_place = calibrate(c(market_terms, "place_log")),
      benter = calibrate(c(market_terms, "form_log")),
      ltr_win = calibrate(c(market_terms, "rank_form")),
      ltr_win_place = calibrate(c(market_terms, "place_log", "rank_form")),
      closing_previous = fit_score(train, test, c(market_terms, extended), "breslow"),
      closing_direct_place = test$direct_place,
      closing_shrunk = blend * test$direct_place + (1 - blend) * test$market
    )
    # The market is a shared baseline, and every model assigns one unit of
    # probability to a race, including the held-out calibration forecasts.
    for (p in predictions) stopifnot(all(abs(tapply(p, test$race, sum) - 1) < 1e-8))
    race_results <- evaluate(test, predictions)
    metrics <- summary_metrics(race_results)
    metric_rows[[length(metric_rows) + 1]] <- data.frame(
      year = year, races = nrow(race_results), model = rownames(metrics), metrics, row.names = NULL
    )
    comparisons <- list(c("market_win_place", "market_win"), c("ltr_win", "market_win"),
                        c("ltr_win_place", "market_win_place"),
                        c("closing_direct_place", "closing_previous"),
                        c("closing_shrunk", "closing_direct_place"))
    for (pair in comparisons) {
      change <- race_results[[paste0(pair[1], ".loss")]] - race_results[[paste0(pair[2], ".loss")]]
      loss_rows[[length(loss_rows) + 1]] <- data.frame(
        year = year, model = pair[1], baseline = pair[2], as.list(block_ci(change, race_results$date))
      )
    }
    for (name in names(predictions)) {
      probability <- predictions[[name]]
      ref_odds <- net_refund(1000, test$win_odds) / 1000
      edge <- probability * ref_odds - 1
      for (threshold in c(0, .10)) {
        candidates <- select_runner(test, probability, threshold)
        candidate_rows[[length(candidate_rows) + 1]] <- data.frame(
          year = year, model = name, threshold = threshold, candidates = nrow(candidates),
          best_edge = max(edge),
          predicted_win = if (nrow(candidates)) mean(candidates$p) else NA_real_,
          observed_win = if (nrow(candidates)) mean(candidates$won) else NA_real_
        )
        # Keep the candidates and assumed decision quote fixed. The final two
        # scenarios change the settlement dividend only.
        for (haircut in c(0, .05, .10)) {
          for (method in c("equal", "kelly_pool_equal", "quarter_kelly")) {
            result <- simulate_budget(candidates, method, 100000, haircut)
            money_rows[[length(money_rows) + 1]] <- data.frame(
              year = year, model = name, threshold = threshold, method = method, haircut = haircut,
              as.list(result), check.names = FALSE
            )
          }
        }
      }
    }
    previous <- test
  }
  sections <- list(MODELS = metric_rows, LOSS_CONTRASTS = loss_rows, BLEND = blend_rows,
                   CANDIDATES = candidate_rows, BANKROLL = money_rows)
  for (section in names(sections)) {
    cat(section, "\n", sep = "")
    write.csv(do.call(rbind, sections[[section]]), row.names = FALSE)
    cat("\n")
  }
}
