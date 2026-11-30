# Forward test for the preregistered rules (forward/rules.csv).
#   Rscript forward.R orders run_dir   # writes run_dir/orders.csv from probabilities only
#   Rscript forward.R settle run_dir   # rebuilds the orders, checks them against orders.csv,
#                                      # then joins run_dir/labels.csv and writes the results
# run_dir comes from forward.py. Each rule starts with roi_budget on the window's first day.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2 || !args[1] %in% c("orders", "settle")) stop("Usage: Rscript forward.R orders|settle run_dir")
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
dir <- dirname(script)
source(file.path(dir, "bankroll.R"))
source(file.path(dir, "roi.R"))

run <- function(name) file.path(args[2], name)
key <- function(data) paste(data$date, data$race, data$gate)
x <- read.csv(run("probabilities.csv"), fileEncoding = "UTF-8")
x$date <- as.Date(x$date)
stopifnot(!any(roi_target %in% names(x)), min(x$date) > as.Date("2026-11-22"))
x <- roi_market(x)
rules <- read.csv(file.path(dir, "forward", "rules.csv"))
venues <- roi_venues(x)

plans <- lapply(seq_len(nrow(rules)), function(r) {
  rule <- rules[r, -(1:2)]
  orders <- roi_orders(x, roi_plans(x, x$lightgbm_base, rule$edge, rule$odds), rule, venues)
  list(rule = rule, orders = orders)
})
names(plans) <- rules$name
sheet <- do.call(rbind, lapply(names(plans), function(name) {
  o <- plans[[name]]$orders
  if (!length(o$i)) return(NULL)
  i <- o$i
  data.frame(rule = name, date = x$date[i], race = x$race[i], gate = x$gate[i], win_odds = x$win_odds[i],
             p = round(x$lightgbm_base[i], 8), edge = round(x$lightgbm_base[i] * net_refund(1000, x$win_odds[i]) / 1000 - 1, 8),
             fraction = round(o$fraction, 10))
}))
if (is.null(sheet)) sheet <- data.frame(rule = character(), date = character(), race = character(), gate = integer(),
                                         win_odds = numeric(), p = numeric(), edge = numeric(), fraction = numeric())

if (args[1] == "orders") {
  write.csv(sheet, run("orders.csv"), row.names = FALSE)
  cat(nrow(sheet), "orders over", length(unique(x$race)), "races written before results\n")
  quit(save = "no")
}

saved <- read.csv(run("orders.csv"), fileEncoding = "UTF-8")
saved$date <- as.Date(saved$date)
stopifnot(nrow(saved) == nrow(sheet), isTRUE(all.equal(saved, sheet, check.attributes = FALSE)))
labels <- read.csv(run("labels.csv"), fileEncoding = "UTF-8")
index <- match(key(x), key(labels))
stopifnot(!anyNA(index))
x[roi_target] <- labels[index, roi_target]
roi_check_labels(x)

single <- roi_single_winner(x) & x$won == 1
summary <- do.call(rbind, lapply(names(plans), function(name) {
  plan <- plans[[name]]
  s <- roi_wallet(plan$orders, x, plan$rule, detailed = TRUE)
  led <- roi_wallet(plan$orders, x, plan$rule, ledger = TRUE)
  i <- led$index
  band <- x$win_odds[i] > 10 & x$win_odds[i] <= 20
  data.frame(rule = name, role = rules$role[rules$name == name],
             first_date = min(x$date), last_date = max(x$date), all_races = length(unique(x$race)),
             as.list(s[c("races", "hits", "stakes", "net", "end", "roi", "lower", "upper", "drawdown")]),
             expected_hits = sum(x$lightgbm_base[i]),
             band10_20_bets = sum(band), band10_20_expected = sum(x$lightgbm_base[i][band]),
             band10_20_hits = sum(x$won[i][band]), band10_20_net = sum(led$refund[band] - led$stake[band]))
}))
summary$single_winner_races <- sum(single)
summary$logloss_model <- -mean(log(x$lightgbm_base[single]))
summary$logloss_market <- -mean(log(x$market[single]))
write.csv(summary, run("results.csv"), row.names = FALSE)
print(t(summary))
