run_research <- function(data, base_terms) {
  additional <- unlist(form_extensions, use.names = FALSE)
  stopifnot(all(additional %in% names(data)))
  previous <- NULL
  for (year in 2024:2026) {
    cutoff <- as.Date(paste0(year, "-01-01"))
    training <- market_rows(subset(data, date >= as.Date("2023-01-01") & date < cutoff))
    evaluation <- market_rows(subset(data, format(date, "%Y") == year))
    stopifnot(max(training$date) < min(evaluation$date))
    evaluation$form_log <- log(fit_score(training, evaluation, c(base_terms, additional), "breslow"))
    if (!is.null(previous)) {
      stopifnot(max(previous$date) < min(evaluation$date))
      calibration <- clogit(won ~ form_log + market_log + strata(race),
                            data = previous, method = "breslow")
      probability <- list(
        market = evaluation$market,
        calibrated_market = fit_score(previous, evaluation, "market_log", "breslow"),
        combined = fit_score(previous, evaluation, c("form_log", "market_log"), "breslow")
      )
      races <- evaluate(evaluation, probability)
      cat("\n", year, "| previous holdout:", length(unique(previous$race)),
          "| evaluation:", nrow(races), "\n")
      print(round(coef(calibration), 5))
      print(round(summary_metrics(races), 5))
      report_difference(races, "combined", "calibrated_market")
      odds <- net_refund(1000, evaluation$win_odds) / 1000
      edge <- probability$combined * odds - 1
      top <- order(evaluation$race, -edge, evaluation$gate)
      top <- top[!duplicated(evaluation$race[top])]
      selected <- top[edge[top] > 0]
      cat("Selected candidates:", length(selected), "| best estimated net return:",
          round(100 * max(edge[top]), 2), "%\n")
      if (!length(selected)) {
        previous <- evaluation
        next
      }
      cat("Forecast winner frequency:",
          mean(probability$combined[selected]), "| actual:", mean(evaluation$won[selected]), "\n")
      candidates <- select_runner(evaluation, probability$combined, 0)
      for (haircut in c(0, .05, .10)) {
        cat("Settlement haircut:", haircut, "\n")
        print(round(simulate_budget(candidates, "quarter_kelly", 100000, haircut), 4))
      }
    }
    previous <- evaluation
  }
}
