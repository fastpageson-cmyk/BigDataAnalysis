roi_target <- c("won", "top3", "finish_rank", "finish_seconds",
                "first_200_seconds", "last_600_seconds", "official_win_dividend")
roi_domain <- list(
  pace = c("pace_pressure_early", "pace_pressure_late", "pace_outer_early"),
  distance_going = c("matched_context_speed", "matched_context_n"),
  handicap = c("carried_body_pct", "weight_vs_prior", "body_vs_typical")
)
roi_start <- as.Date("2023-01-01")
roi_validation <- as.Date("2025-01-01")
roi_test <- as.Date("2026-01-01")
roi_budget <- 100000

roi_market <- function(x) {
  x$track <- factor(x$track, levels = c("부산경남", "서울", "제주"))
  if ("sex" %in% names(x)) x$sex <- factor(x$sex, levels = c("거", "수", "암"))
  stopifnot(!anyNA(x$track), !anyNA(x$sex))
  valid <- is.finite(x$win_odds) & x$win_odds >= 1 &
           is.finite(x$place_odds) & x$place_odds >= 1
  x <- x[as.logical(ave(valid, x$race, FUN = all)), ]
  x$market_log <- -log(x$win_odds)
  mass <- ave(exp(x$market_log), x$race, FUN = sum)
  stopifnot(nrow(x) > 0, all(mass > 1.15 & mass < 1.36),
            all(x$n == ave(x$n, x$race, FUN = length)))
  x$market <- exp(x$market_log) / mass
  x$place_log <- -log(x$place_odds)
  number <- as.integer(sub(".*_", "", x$race))
  stopifnot(!anyNA(number))
  x[order(x$date, x$track, number, x$gate), ]
}

roi_check_labels <- function(x) {
  stopifnot(all(x$won %in% c(0, 1)), all(tapply(x$won, x$race, sum) >= 1),
            all(x$official_win_dividend[x$won == 1] >= 1),
            all(tapply(x$top3, x$race, sum) == 3))
}

roi_single_winner <- function(x) ave(x$won, x$race, FUN = sum) == 1

roi_rule <- function(edge, odds, picks, method, multiplier, race_cap, day_cap) {
  data.frame(edge, odds, picks, method, multiplier, race_cap, day_cap, funding = "compound")
}

roi_plans <- function(x, p, edge_floor, max_odds) {
  # A reference quote selects horses. Settlement accounts for the actual stake.
  dividend <- net_refund(1000, x$win_odds) / 1000
  edge <- p * dividend - 1
  eligible <- which(edge > edge_floor & x$win_odds <= max_odds & dividend > 1)
  i <- eligible[order(-edge[eligible], -p[eligible], x$gate[eligible])]
  first <- sort(i[!duplicated(x$race[i])])
  i <- i[!i %in% first]
  second <- i[!duplicated(x$race[i])]
  j <- second[match(x$race[first], x$race[second])]
  has_second <- !is.na(j)
  j[!has_second] <- first[!has_second]

  p1 <- p[first]
  p2 <- p[j] * has_second
  d1 <- dividend[first]
  d2 <- dividend[j]
  cash1 <- (1 - p1) / (1 - 1 / d1)
  take_two <- has_second & p2 * d2 > cash1 & (1 / d1 + 1 / d2 < 1)
  cash2 <- cash1
  cash2[take_two] <- (1 - p1[take_two] - p2[take_two]) /
                    (1 - 1 / d1[take_two] - 1 / d2[take_two])
  firsts <- list(i = first, one = pmax(0, p1 - cash1 / d1),
                 two = pmax(0, p1 - cash2 / d1), edge = edge[first])
  seconds <- list(i = j[has_second], two = ifelse(take_two, pmax(0, p2 - cash2 / d2), 0)[has_second],
                  edge = edge[j[has_second]])
  list(first = firsts, second = seconds)
}

roi_orders <- function(x, plan, rule, venues) {
  first <- plan$first
  second <- plan$second
  if (rule$picks == 1) {
    i <- first$i
    raw <- switch(rule$method, fixed = rep(1, length(i)), edge = first$edge, kelly = first$one)
  } else {
    i <- c(first$i, second$i)
    raw <- switch(rule$method, edge = c(first$edge, second$edge), kelly = c(first$two, second$two))
  }
  rank <- seq_along(i)
  keep <- raw > 0
  i <- i[keep]
  raw <- raw[keep] * rule$multiplier
  rank <- rank[keep]
  race <- x$race[i]
  fraction <- raw * pmin(1, rule$race_cap / ave(raw, race, FUN = sum))
  order_i <- order(match(race, x$race), rank)
  i <- i[order_i]
  list(i = i, fraction = fraction[order_i], race = x$race[i], dates = x$date[i],
       venue = as.character(x$track[i]), active_venues = as.numeric(venues[as.character(x$date[i])]))
}

roi_wallet <- function(orders, labels, rule, haircut = 0, detailed = FALSE, ledger = FALSE) {
  # Each active venue has a separate portion of the opening bankroll. Within it,
  # reserve cash in race-number order. The proceeds clear at the end of the day.
  # This keeps earlier orders independent of later races' quotes or results.
  n <- length(orders$i)
  day <- orders$dates
  day_groups <- split(seq_len(n), day)
  cash <- roi_budget
  turnover <- profit <- numeric(length(day_groups))
  stakes <- refunds <- numeric(n)
  actual <- labels$won[orders$i]
  payout <- ifelse(actual == 1, labels$official_win_dividend[orders$i], 1)
  for (d in seq_along(day_groups)) {
    rows <- day_groups[[d]]
    betting_base <- if (rule$funding == "bank_profit") min(cash, roi_budget) else cash
    target <- 100 * floor(betting_base * orders$fraction[rows] / 100 + 1e-10)
    # The cap applies across both runners if there are two selections in a race.
    race <- orders$race[rows]
    venue <- orders$venue[rows]
    for (k in seq_along(rows)) {
      step <- rows[k]
      if (k == 1L || venue[k] != venue[k - 1L]) {
        venue_left <- 100 * floor(betting_base * rule$day_cap / orders$active_venues[step] / 100 + 1e-10)
      }
      if (k == 1L || race[k] != race[k - 1L]) race_left <- 50000
      stake <- min(target[k], venue_left, race_left)
      stakes[step] <- stake
      venue_left <- venue_left - stake
      race_left <- race_left - stake
    }
    refunds[rows] <- actual[rows] * net_refund(stakes[rows], pmax(1, payout[rows] * (1 - haircut)))
    turnover[d] <- sum(stakes[rows])
    profit[d] <- sum(refunds[rows]) - turnover[d]
    cash <- cash + profit[d]
  }
  wager <- stakes > 0
  if (ledger) return(data.frame(index = orders$i[wager], stake = stakes[wager], refund = refunds[wager]))
  nraces <- length(unique(orders$race[wager]))
  early <- length(unique(orders$race[wager & format(day, "%m") <= "06"]))
  total <- sum(turnover)
  balances <- roi_budget + c(0, cumsum(profit))
  stats <- c(races = nraces, first_half = early, second_half = nraces - early,
             tickets = sum(wager), hits = sum(actual[wager]), stakes = total, net = cash - roi_budget,
             end = cash, roi = if (total) 100 * (cash - roi_budget) / total else NA_real_,
             drawdown = 100 * max(1 - balances / cummax(balances)))
  if (!detailed) return(stats)
  stopifnot(min(balances) >= 0, abs(sum(refunds - stakes) - (cash - roi_budget)) < 1e-5)
  # Ratio of cumulative daily profit to turnover. Resample calendar-week blocks.
  interval <- if (sum(turnover > 0) >= 4) {
    block_ci(profit, as.Date(names(day_groups)), weight = turnover)[c("lower", "upper")] * 100
  } else c(lower = NA_real_, upper = NA_real_)
  paid <- sort(refunds[refunds > 0], decreasing = TRUE)
  race_stakes <- if (any(wager)) as.numeric(tapply(stakes[wager], orders$race[wager], sum)) else 0
  c(stats, interval, top_payout = if (length(paid)) paid[1] else 0,
    median_race_stake = median(race_stakes), max_race_stake = max(race_stakes),
    roi_without_best_payout = if (total && length(paid)) stats[["roi"]] - 100 * paid[1] / total else NA_real_)
}

roi_probabilities <- function(x, specs, coefficients) {
  ans <- lapply(names(specs), function(name) score_coefficients(x, specs[[name]], coefficients[[name]]))
  names(ans) <- names(specs)
  stopifnot(all(vapply(ans, function(p) all(abs(tapply(p, x$race, sum) - 1) < 1e-8), logical(1))))
  c(list(market = x$market), ans)
}

roi_blend <- function(model, market, blend) blend * model + (1 - blend) * market

roi_venues <- function(x) {
  venue_days <- unique(x[c("date", "track")])
  table(venue_days$date)
}

run_roi <- function(x, core, market, phase, dir) {
  file <- function(name) file.path(dir, name)
  extended <- c(core, unlist(form_extensions, use.names = FALSE))
  direct <- c(market, "place_log", extended)
  specs <- list(win_form = c(market, extended), win_place_form = direct,
                pace = c(direct, roi_domain$pace),
                distance_going = c(direct, roi_domain$distance_going),
                handicap = c(direct, roi_domain$handicap),
                all_domain = c(direct, unlist(roi_domain, use.names = FALSE)))
  if (phase == "--roi-split") {
    dir.create(dir, showWarnings = FALSE, recursive = TRUE)
    test <- x[x$date >= roi_test, ]
    # Keep original inputs and exclude all same-race outcome fields from test features.
    input_names <- c("date", "race", "gate", "track", "n", "win_odds", "place_odds",
                     "weight", "body", "body_change", "rest_days", "n30", "n60", "n90",
                     "weather", "wet", "moisture", "distance", "elo_rel", "rating_rel",
                     "unrated", "sex", "age", "history_n", "last_finish", "recent_finish",
                     "form_trend", "jockey_form", "going_fit",
                     unlist(form_extensions, use.names = FALSE), unlist(roi_domain, use.names = FALSE))
    write.csv(x[x$date >= roi_start & x$date < roi_test, c(input_names, roi_target)],
              file("development.csv"), row.names = FALSE)
    write.csv(test[input_names], file("test_features.csv"), row.names = FALSE)
    labels <- gzfile(file("test_2026_labels.csv.gz"), "wt")
    write.csv(test[c("date", "race", "gate", roi_target)], labels, row.names = FALSE)
    close(labels)
    return(invisible(NULL))
  }

  venues <- roi_venues(x)
  x <- roi_market(x)
  prev_rule <- roi_rule(.10, Inf, 1, "fixed", 1, .01, .10)
  old_kelly <- roi_rule(0, Inf, 1, "kelly", .25, .02, .10)
  if (phase == "--roi-fit") {
    stopifnot(max(x$date) < roi_test)
    roi_check_labels(x)
    train <- x[x$date >= roi_start & x$date < roi_validation & roi_single_winner(x), ]
    valid <- x[x$date >= roi_validation, ]
    stopifnot(max(train$date) < min(valid$date))
    write.csv(rbind(train = c(races = length(unique(train$race)), runners = nrow(train)),
                    validation = c(races = length(unique(valid$race)), runners = nrow(valid))),
              file("development_counts.csv"))
    coefficients <- lapply(specs, function(terms) fit_coefficients(train, terms, "breslow"))
    probs <- roi_probabilities(valid, specs, coefficients)
    # Prior model's market weight is estimated inside training (2023 -> 2024).
    early <- train[train$date < as.Date("2024-01-01"), ]
    later <- train[train$date >= as.Date("2024-01-01"), ]
    later_p <- fit_score(early, later, direct, "breslow")
    win <- later$won == 1
    prev_blend <- optimize(function(w) mean(-log(roi_blend(later_p[win], later$market[win], w))),
                           c(0, 1))$minimum
    shapes <- rbind(prev_rule[4:8],
                    data.frame(method = c("fixed", "kelly", "kelly", "kelly", "edge", "edge"),
                               multiplier = c(1, .25, 1, 2, .25, .75),
                               race_cap = c(.05, .02, .15, .30, .10, .30),
                               day_cap = c(.50, .10, .50, 1, .50, 1), funding = "compound"))
    reserve_shapes <- shapes[c(2, 4, 5, 7), ]
    reserve_shapes$funding <- "bank_profit"
    shapes <- rbind(shapes, reserve_shapes)
    results <- list()
    for (model in names(specs)) {
      for (blend in c(.6, .8, 1)) {
        p <- roi_blend(probs[[model]], valid$market, blend)
        for (edge in c(0, .05, .10, .20, .35)) {
          for (odds in c(12, 30, Inf)) {
            plan <- roi_plans(valid, p, edge, odds)
            if (length(plan$first$i) < 60) next
            for (s in seq_len(nrow(shapes))) {
              shape <- shapes[s, ]
              for (picks in seq_len(if (shape$method == "fixed") 1L else 2L)) {
                rule <- cbind(data.frame(edge, odds, picks), shape)
                orders <- roi_orders(valid, plan, rule, venues)
                result <- roi_wallet(orders, valid, rule)
                if (result[["races"]] < 60 || min(result[c("first_half", "second_half")]) < 25) next
                results[[length(results) + 1L]] <- data.frame(model, blend, rule, as.list(result))
              }
            }
          }
        }
      }
    }
    grid <- do.call(rbind, results)
    stopifnot(nrow(grid) > 0)
    grid <- grid[order(-grid$roi, -grid$races), ]
    write.csv(grid, file("validation_grid.csv"), row.names = FALSE)
    champion <- grid[1, c("model", "blend", names(prev_rule))]
    saveRDS(list(specs = specs, coefficients = coefficients, champion = champion,
                 prev_blend = prev_blend, cutoff = roi_test), file("locked_policy.rds"))
    print(grid[1:5, ], row.names = FALSE)
    return(invisible(NULL))
  }

  stopifnot(!any(roi_target %in% names(x)))
  lock <- readRDS(file("locked_policy.rds"))
  stopifnot(min(x$date) >= lock$cutoff, identical(lock$specs, specs))
  p <- roi_probabilities(x, lock$specs, lock$coefficients)
  rule <- lock$champion
  locked_p <- roi_blend(p[[rule$model]], x$market, rule$blend)
  small_equal <- roi_rule(rule$edge, rule$odds, 1, "fixed", 1, .01, .10)
  same_kelly <- roi_rule(rule$edge, rule$odds, 1, "kelly", 1, .15, .50)
  small_equal$funding <- same_kelly$funding <- rule$funding
  policies <- list(
    locked = list(p = locked_p, rule = rule),
    same_rule_without_new_features = list(p = roi_blend(p$win_place_form, x$market, rule$blend), rule = rule),
    same_selection_small_equal = list(p = locked_p, rule = small_equal),
    same_selection_full_kelly = list(p = locked_p, rule = same_kelly),
    previous_equal = list(p = roi_blend(p$win_place_form, x$market, lock$prev_blend), rule = prev_rule),
    previous_kelly = list(p = p$win_form, rule = old_kelly)
  )
  orders <- lapply(policies, function(policy) {
    rule <- policy$rule
    roi_orders(x, roi_plans(x, policy$p, rule$edge, rule$odds), rule, venues)
  })
  write.csv(data.frame(x[c("date", "race", "gate")], p, locked_policy = policies$locked$p),
            file("test_predictions.csv"), row.names = FALSE)

  # Target data is opened only when predictions and fractional orders are fixed.
  labels <- read.csv(gzfile(file("test_2026_labels.csv.gz")), fileEncoding = "UTF-8")
  key <- function(rows) paste(rows$date, rows$race, rows$gate)
  index <- match(key(x), key(labels))
  stopifnot(!anyNA(index), !anyDuplicated(key(labels)))
  x[roi_target] <- labels[index, roi_target]
  roi_check_labels(x)
  single <- roi_single_winner(x)
  metrics <- summary_metrics(evaluate(x[single, ], lapply(c(p, list(locked_policy = policies$locked$p)),
                                                         function(probability) probability[single])))
  write.csv(metrics, file("test_metrics.csv"))
  report <- do.call(rbind, lapply(names(policies), function(name) {
    do.call(rbind, lapply(c(0, .05, .10), function(haircut) {
      result <- roi_wallet(orders[[name]], x, policies[[name]]$rule, haircut, TRUE)
      data.frame(policy = name, haircut, as.list(result))
    }))
  }))
  write.csv(report, file("test_roi.csv"), row.names = FALSE)
  cat("Test races:", length(unique(x$race)), "runners:", nrow(x), "\n")
  print(metrics)
  print(report[report$haircut == 0, ], row.names = FALSE)
}
