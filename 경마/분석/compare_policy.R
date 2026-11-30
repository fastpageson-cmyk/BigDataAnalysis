args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Usage: Rscript compare_policy.R scores_dir test_labels.csv.gz")
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
dir <- dirname(script)
source(file.path(dir, "bankroll.R"))
source(file.path(dir, "roi.R"))
source(file.path(dir, "audit_calibration.R"))

file <- function(name) file.path(args[1], name)
key <- function(data) paste(data$date, data$race, data$gate)
finance <- function(name) {
  x <- read.csv(file(name), fileEncoding = "UTF-8")
  x$date <- as.Date(x$date)
  stopifnot(!anyDuplicated(key(x)))
  roi_market(x)
}
candidates <- function(x, probability, rule, venues) {
  roi_orders(x, roi_plans(x, probability, rule$edge, rule$odds), rule, venues)
}

band_adjustment <- function(validation, forecast, name) {
  # Learn price-band shifts in the first half of validation only.
  early <- validation[validation$date < as.Date("2025-07-01") & roi_single_winner(validation), ]
  bands <- function(x) as.integer(cut(x$win_odds, c(0, 5, 10, 20, 40, Inf), include.lowest = TRUE))
  normalize <- function(x, shift) {
    weight <- x[[name]] * exp(shift[bands(x)])
    weight / ave(weight, x$race, FUN = sum)
  }
  objective <- function(shift) {
    p <- normalize(early, shift)
    -mean(log(p[early$won == 1])) + .004 * sum(shift^2)
  }
  shift <- optim(rep(0, 5), objective, method = "L-BFGS-B", lower = -.6, upper = .6)$par
  list(valid = normalize(validation, shift), test = normalize(forecast, shift), shift = shift)
}

fixed <- roi_rule(.10, Inf, 1, "fixed", 1, .01, .10)
positive <- roi_rule(0, Inf, 1, "fixed", 1, .01, .10)
shapes <- rbind(fixed[4:8],
                roi_rule(0, Inf, 1, "fixed", 1, .05, .50)[4:8],
                roi_rule(0, Inf, 1, "kelly", .25, .02, .10)[4:8],
                roi_rule(0, Inf, 1, "kelly", 1, .15, .50)[4:8],
                roi_rule(0, Inf, 1, "edge", .25, .10, .50)[4:8])
shapes$funding[2] <- "bank_profit"

tune <- function(x, names, scope) {
  venues <- roi_venues(x)
  grid <- list()
  for (name in names) {
    for (edge in c(0, .05, .10, .20)) {
      for (max_odds in c(5, 10, 20, 40, Inf)) {
        pick <- roi_plans(x, x[[name]], edge, max_odds)
        if (length(pick$first$i) < 30) next
        for (s in seq_len(nrow(shapes))) {
          rule <- cbind(roi_rule(edge, max_odds, 1, "fixed", 1, .01, .10)[1:3], shapes[s, ])
          orders <- roi_orders(x, pick, rule, venues)
          performance <- roi_wallet(orders, x, rule)
          if (performance[["races"]] < 30) next
          grid[[length(grid) + 1L]] <- data.frame(scope, model = name, rule, as.list(performance))
        }
      }
    }
  }
  if (!length(grid)) return(data.frame(scope = character(), model = character(), roi = numeric(), races = integer()))
  grid <- do.call(rbind, grid)
  grid[order(-grid$roi, -grid$races), ]
}

metric <- function(x, probabilities, model, scope) {
  single <- roi_single_winner(x)
  won <- x$won[single]
  p <- probabilities[single]
  rank <- order(x$race[single], -p, x$gate[single])
  first <- rank[!duplicated(x$race[single][rank])]
  data.frame(scope, model, log_loss = -mean(log(p[won == 1])),
             hit = mean(won[first]), brier = sum((p - won)^2) / length(first))
}

specs <- list(
  all = list(valid = "valid_probabilities.csv", test = "test_probabilities.csv"),
  seoul = list(valid = "valid_seoul.csv", test = "test_seoul.csv"),
  ablations = list(valid = "valid_ablations.csv", test = "test_ablations.csv")
)
specs <- specs[vapply(specs, function(s) file.exists(file(s$valid)), logical(1))]
pending <- list()
for (scope in names(specs)) {
  spec <- specs[[scope]]
  validation <- finance(spec$valid)
  forecast <- finance(spec$test)
  stopifnot(!any(roi_target %in% names(forecast)), min(forecast$date) >= as.Date("2026-01-01"))
  adjusted <- intersect(c("ensemble", "raceboost"), names(validation))
  if (length(adjusted)) {
    shifts <- lapply(adjusted, function(name) {
      adjustment <- band_adjustment(validation, forecast, name)
      list(model = name, adjustment = adjustment)
    })
    for (adjusted_model in shifts) {
      name <- paste0(adjusted_model$model, "_odds_cal")
      validation[[name]] <- adjusted_model$adjustment$valid
      forecast[[name]] <- adjusted_model$adjustment$test
    }
    write.csv(do.call(rbind, lapply(shifts, function(s) data.frame(model = s$model,
              odds = c("<=5", "5-10", "10-20", "20-40", ">40"), shift = s$adjustment$shift))),
              file(paste0("band_shifts_", scope, ".csv")), row.names = FALSE)
  }
  validate <- validation[validation$date >= as.Date("2025-07-01"), ]
  stopifnot(max(validate$date) < as.Date("2026-01-01"))
  fields <- setdiff(names(validation), c("date", "race", "gate", "track", "n", "win_odds", "place_odds",
                                        "won", "top3", "official_win_dividend", "market_log", "market", "place_log"))
  grid <- if (scope == "ablations") data.frame(model = character()) else tune(validate, fields, scope)
  write.csv(grid, file(paste0("selection_", scope, ".csv")), row.names = FALSE)
  leaders <- grid[!duplicated(grid$model), , drop = FALSE]
  write.csv(leaders, file(paste0("locked_", scope, ".csv")), row.names = FALSE)

  for (nm in c(fields, "market")) stopifnot(all(abs(tapply(forecast[[nm]], forecast$race, sum) - 1) < 1e-7))
  venues <- roi_venues(forecast)
  plans <- list()
  for (name in fields) {
    rule <- if (name %in% leaders$model) leaders[match(name, leaders$model), ] else NULL
    plans[[name]] <- list(fixed = list(rule = fixed, orders = candidates(forecast, forecast[[name]], fixed, venues)),
                           positive = if (scope == "seoul") list(rule = positive,
                             orders = candidates(forecast, forecast[[name]], positive, venues)),
                           tuned = if (!is.null(rule)) list(rule = rule, orders = candidates(forecast, forecast[[name]], rule, venues)))
  }
  pending[[scope]] <- list(x = forecast, fields = fields, plans = plans, champion = leaders$model[1])
}

# Target rows are joined only after calibration, selection, and the orders above are fixed.
labels <- read.csv(args[2], fileEncoding = "UTF-8")
stopifnot(!anyDuplicated(key(labels)))
metrics <- results <- calibration <- list()
for (scope in names(pending)) {
  state <- pending[[scope]]
  x <- state$x
  index <- match(key(x), key(labels))
  stopifnot(!anyNA(index))
  x[roi_target] <- labels[index, roi_target]
  roi_check_labels(x)
  for (name in c(state$fields, "market")) {
    metrics[[length(metrics) + 1L]] <- metric(x, x[[name]], name, scope)
  }
  for (name in names(state$plans)) {
    for (kind in names(state$plans[[name]])) {
      plan <- state$plans[[name]][[kind]]
      if (is.null(plan)) next
      champion <- kind == "tuned" && name == state$champion
      for (haircut in if (kind == "tuned") c(0, .05, .10) else 0) {
        s <- roi_wallet(plan$orders, x, plan$rule, haircut, detailed = TRUE)
        results[[length(results) + 1L]] <- data.frame(scope, model = name, kind, champion, haircut, as.list(s))
      }
      led <- roi_wallet(plan$orders, x, plan$rule, ledger = TRUE)
      if (nrow(led)) calibration[[length(calibration) + 1L]] <-
        data.frame(scope, kind, selected_calibration(x, x, x[[name]], led, name))
    }
  }
}
write.csv(do.call(rbind, metrics), file("test_models.csv"), row.names = FALSE)
write.csv(do.call(rbind, results), file("test_policy.csv"), row.names = FALSE)
write.csv(do.call(rbind, calibration), file("test_calibration.csv"), row.names = FALSE)
