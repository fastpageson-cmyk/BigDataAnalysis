args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("Usage: Rscript analyze.R features.csv")
data <- read.csv(args[1], fileEncoding = "UTF-8")
data$date <- as.Date(data$date)
data$handicap <- as.integer(data$weight_rule == "핸디캡")
data$gate_rel <- data$gate / ave(data$gate, data$race, FUN = max)
stopifnot(!anyDuplicated(data[c("race", "gate")]),
          all(tapply(data$top3, data$race, sum) == 3),
          all(data$n == ave(data$n, data$race, FUN = length)))

terms_card <- c("rating_rel", "unrated", "sex", "age", "weight",
                "gate_rel", "n", "distance", "handicap")
terms_basic <- c(terms_card, "history_n", "rest_days", "last_finish", "recent_finish")
terms_speed <- c("recent_speed", "matched_speed_shift", "speed_n")
terms_section <- c("recent_early", "recent_late", "matched_late_shift", "section_n")
formula_for <- function(terms) reformulate(terms, response = "top3", env = parent.frame())

evaluate_races <- function(test, scores) {
  by_race <- split(seq_len(nrow(test)), test$race)
  results <- lapply(by_race, function(idx) {
    observed <- test$top3[idx]
    selected <- function(score) {
      ranked <- order(-score[idx], test$recent_finish[idx], test$gate[idx])
      sum(observed[ranked[1:3]]) / 3
    }
    data.frame(date = test$date[idx[1]], handicap = test$handicap[idx[1]],
               random = 3 / length(idx),
               as.list(vapply(scores, selected, numeric(1))), check.names = FALSE)
  })
  do.call(rbind, results)
}

# Resample paired differences in four-week blocks, retaining all races in a week.
block_ci <- function(races, better, simpler, seed = 20261127) {
  delta <- races[[better]] - races[[simpler]]
  race_weeks <- as.Date(cut(races$date, "week"))
  weeks <- seq(min(race_weeks), max(race_weeks), by = "week")
  week_total <- vapply(weeks, function(week) sum(delta[race_weeks == week]), numeric(1))
  week_count <- vapply(weeks, function(week) sum(race_weeks == week), numeric(1))
  set.seed(seed)
  n <- length(weeks)
  boot <- replicate(4000, {
    starts <- sample.int(n, ceiling(n / 4), replace = TRUE)
    indices <- as.vector(outer(0:3, starts, "+") - 1) %% n + 1
    indices <- indices[seq_len(n)]
    sum(week_total[indices]) / sum(week_count[indices])
  })
  c(change = mean(delta), low = unname(quantile(boot, .025)),
    high = unname(quantile(boot, .975)))
}

compare <- function(year) {
  train <- subset(data, date >= as.Date("2024-07-01") & date < as.Date(paste0(year, "-01-01")))
  test <- subset(data, format(date, "%Y") == year)
  stopifnot(nrow(train) > 0, nrow(test) > 0, max(train$date) < min(test$date))

  card <- glm(formula_for(terms_card), binomial(), data = train)
  basic <- glm(formula_for(terms_basic), binomial(), data = train)
  speed <- glm(formula_for(c(terms_basic, terms_speed)), binomial(), data = train)
  section <- glm(formula_for(c(terms_basic, terms_speed, terms_section)), binomial(), data = train)
  stopifnot(card$converged, basic$converged, speed$converged, section$converged)
  # This model directly compares entrants against each other within a race.
  # All entrants face the same distance, field size and weight regime.
  library(survival)
  within_terms <- c(setdiff(terms_basic, c("n", "distance", "handicap")), terms_speed, terms_section)
  within_race <- clogit(formula_for(c(within_terms, "strata(race)")), data = train, method = "exact")
  # Apply the fitted coefficients without looking at any test-race outcomes.
  coefficients <- coef(within_race)
  design <- model.matrix(reformulate(within_terms), data = test)
  within_score <- drop(design[, names(coefficients), drop = FALSE] %*% coefficients)

  scores <- list(rating = ifelse(is.na(test$rating), -Inf, test$rating),
                 card = predict(card, test, type = "response"),
                 basic = predict(basic, test, type = "response"),
                 speed = predict(speed, test, type = "response"),
                 section = predict(section, test, type = "response"),
                 conditional = within_score)
  stopifnot(all(is.finite(unlist(scores[-1]))))
  races <- evaluate_races(test, scores)
  cat("\n", year, "| train starts:", nrow(train), "| test starts:", nrow(test),
      "| test races:", nrow(races), "\n")
  print(round(100 * colMeans(races[-c(1, 2)]), 3))
  cat("Mean top-three hits per race\n")
  print(round(3 * colMeans(races[-c(1, 2)]), 4))
  cat("Brier score\n")
  print(round(vapply(scores[c("card", "basic", "speed", "section")], function(p) mean((p - test$top3)^2), numeric(1)), 5))
  for (pair in list(c("basic", "rating"), c("basic", "card"),
                    c("section", "basic"), c("speed", "basic"),
                    c("section", "speed"), c("conditional", "section"))) {
    cat(paste(pair, collapse = " minus "), "percentage points\n")
    print(round(100 * block_ci(races, pair[1], pair[2]), 3))
  }
  for (h in c(0, 1)) {
    subset_races <- races[races$handicap == h, ]
    cat("Handicap:", h, "| races:", nrow(subset_races), "| top-three precision %\n")
    print(round(100 * colMeans(subset_races[-c(1, 2)]), 3))
  }
}

compare("2025")
compare("2026")
