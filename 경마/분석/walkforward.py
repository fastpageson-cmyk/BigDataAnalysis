"""Ground-zero walk-forward test over win, place and quinella bets.

For every test year Y the whole procedure is repeated with no human choice in between:
  train      : clean race days from --first-train up to the calibration window (LightGBM, base features + odds)
  calibrate  : the 75 clean race days before the selection window (market blend for win;
               logistic / pair-softmax blend for place and quinella)
  select     : the last 75 clean race days before Y (per bet type: EV floor and odds cap,
               ranked by the 95% CI lower bound)
  test       : clean race days of Y (tickets built from odds and features only, then settled)
"Clean" drops the no-spectator period (2020-02-23..2021-10-31), when win pools fell to a few
thousand won and the printed odds stop being prices, and any race with a win pool under 10M won.
Stakes are a flat 1,000 won per ticket, at most one ticket per race and bet type.
Only win, place and quinella have pre-settlement odds for every runner or pair, so only they are bet.
"""
import argparse
from pathlib import Path

from compare_models import ADVANCED, PRIOR_DOMAIN, Races, calibrate, estimator, ready
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from rank_form import CATEGORICAL, FEATURES

STAKE = 1000
EDGES = (0, .05, .10, .20, .30, .50)
CAPS = (5, 10, 20, 50, 100, np.inf)
MIN_TICKETS = 50
TYPES = ("win", "place", "quinella")
WINDOW_DAYS = 75
BROKEN = ("2020-02-23", "2021-10-31")
MIN_WIN_POOL = 10_000_000
DRIFT_BANDS = [1, 3, 6, 12, 25, np.inf]  # same bands as drift_donors.py


def net_refund(stake, odds):
    gross = np.round(stake * odds)
    exempt = (gross <= 100000) | ((odds <= 100) & (gross <= 2000000))
    return gross - np.where(exempt, 0, .22 * (gross - stake))


def harville(p):
    """Pairwise first-second probabilities and top-2/top-3 probabilities for one race."""
    n = len(p)
    second = np.outer(p, p) / (1 - p)[:, None]          # [i, j]: i first, j second
    np.fill_diagonal(second, 0)
    third = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if j == i or not second[i, j]:
                continue
            rest = 1 - p[i] - p[j]
            if rest <= 0:
                continue
            third += second[i, j] * p / rest
            third[i] -= second[i, j] * p[i] / rest
            third[j] -= second[i, j] * p[j] / rest
    top2 = p + second.sum(0)
    return second + second.T, top2, top2 + third


def candidates(frame, p, quinella_odds):
    """Every bettable outcome with its model probability inputs and closing odds (no results)."""
    win, place, pairs = [], [], []
    for race, idx in frame.groupby("race", sort=False).indices.items():
        r = frame.iloc[idx]
        prob = p[idx]
        quin, top2, top3 = harville(prob)
        k = 2 if len(r) <= 7 else 3
        gates = r["gate"].to_numpy()
        day = r["date"].iat[0]
        for a, g in enumerate(gates):
            win.append((race, day, g, prob[a], r["win_odds"].iat[a], r["market"].iat[a]))
            place.append((race, day, g, (top2 if k == 2 else top3)[a], r["place_odds"].iat[a], k))
        table = quinella_odds.get(race, {})
        for a in range(len(gates)):
            for b in range(a + 1, len(gates)):
                key = f"{min(gates[a], gates[b])}-{max(gates[a], gates[b])}"
                if key in table:
                    pairs.append((race, day, key, quin[a, b], table[key]))
    win = pd.DataFrame(win, columns=["race", "date", "combo", "base", "odds", "market"])
    place = pd.DataFrame(place, columns=["race", "date", "combo", "base", "odds", "k"])
    pairs = pd.DataFrame(pairs, columns=["race", "date", "combo", "base", "odds"])
    for t in (win, place, pairs):
        t["combo"] = t["combo"].astype(str)
    return {"win": win, "place": place, "quinella": pairs}


def fit_blend(kind, c, hit):
    """Blend model-derived probability with the pool's own price on the calibration half."""
    x1 = np.log(np.clip(c["base"].to_numpy(), 1e-6, 1))
    x2 = -np.log(c["odds"].to_numpy())
    if kind == "place":
        def prob(w):
            z = w[0] + w[1] * x1 + w[2] * x2
            return 1 / (1 + np.exp(-z))
        loss = lambda w: -np.mean(hit * np.log(np.clip(prob(w), 1e-9, 1)) + (1 - hit) * np.log(np.clip(1 - prob(w), 1e-9, 1)))
        w = minimize(loss, [0, .5, .5], method="L-BFGS-B").x
        return lambda d: 1 / (1 + np.exp(-(w[0] + w[1] * np.log(np.clip(d["base"].to_numpy(), 1e-6, 1)) - w[2] * np.log(d["odds"].to_numpy()))))

    def prob(w, d):
        z = w[0] * np.log(np.clip(d["base"].to_numpy(), 1e-6, 1)) - w[1] * np.log(d["odds"].to_numpy())
        e =np.exp(z - pd.Series(z).groupby(d["race"].to_numpy()).transform("max").to_numpy())
        return e / pd.Series(e).groupby(d["race"].to_numpy()).transform("sum").to_numpy()
    loss = lambda w: -np.mean(np.log(np.clip(prob(w, c)[hit == 1], 1e-12, 1)))
    w = minimize(loss, [.5, .5], bounds=[(0, 3), (0, 3)], method="L-BFGS-B").x
    return lambda d: prob(w, d)


def quinella_top2(q):
    """Each runner's top-two probability implied by a quinella odds table (race, combo, value)."""
    w = (1 / q["value"]) / (1 / q["value"]).groupby(q["race"]).transform("sum")
    pairs = q["combo"].str.split("-", expand=True).astype(int)
    return pd.concat([q.assign(gate=pairs[0], w=w), q.assign(gate=pairs[1], w=w)]).groupby(["race", "gate"])["w"].sum()


def track_bias(data):
    """Same-day track bias from races already run at the same track that day (in place).

    For each race, earlier races' top-three finishers give: how far out they drew (bias_gate, 0 = even)
    and how fast they started (bias_front, early-speed percentile, 0 = even). Interactions apply the bias to
    this runner's draw and its usual running style. Returns the column names."""
    d = data[["date", "track", "race", "race_no", "gate", "n", "top3", "first_200_seconds"]].copy()
    d["gate_rel"] = (d["gate"] - 1) / (d["n"] - 1) - .5
    d["early_rel"] = .5 - d.groupby("race")["first_200_seconds"].rank(pct=True)
    placed = d[d["top3"].eq(1)].groupby(["date", "track", "race_no"])[["gate_rel", "early_rel"]].agg(["sum", "count"])
    placed.columns = ["gate_sum", "gate_n", "early_sum", "early_n"]
    placed = placed.reset_index().sort_values(["date", "track", "race_no"])
    g = placed.groupby(["date", "track"])
    for col in ("gate_sum", "gate_n", "early_sum", "early_n"):
        placed[col] = g[col].cumsum() - placed[col]  # earlier races only
    key = pd.MultiIndex.from_frame(data[["date", "track", "race_no"]])
    prior = placed.set_index(["date", "track", "race_no"]).reindex(key)
    shrink = 6  # placed runners of prior weight toward no bias
    data["bias_gate"] = (prior["gate_sum"] / (prior["gate_n"] + shrink)).fillna(0).to_numpy()
    data["bias_front"] = (prior["early_sum"] / (prior["early_n"] + shrink)).fillna(0).to_numpy()
    data["bias_races"] = (prior["gate_n"] / 3).fillna(0).to_numpy()
    data["gate_x_bias"] = d["gate_rel"].to_numpy() * data["bias_gate"]
    data["front_x_bias"] = data["corner_front"].fillna(0).to_numpy() * data["bias_front"]
    return ["bias_gate", "bias_front", "bias_races", "gate_x_bias", "front_x_bias"]


def pace_scenario(data):
    """Race shape from each runner's usual early position (corner_front, earlier races only), in place.

    others_front: how much early speed the rest of the field has; front_margin: this runner's usual early speed
    minus the fastest rival's (positive = likely loose on the lead); front_rank: rank within the race."""
    cf = data["corner_front"].fillna(data["corner_front"].median())
    g = cf.groupby(data["race"])
    total, n = g.transform("sum"), g.transform("size")
    data["others_front"] = (total - cf) / (n - 1)
    first = g.transform("max")
    second = g.transform(lambda x: x.nlargest(2).iloc[-1] if len(x) > 1 else x.iloc[0])
    data["front_margin"] = cf - first.where(cf < first, second)
    data["front_rank"] = g.rank(ascending=False, pct=True)
    return ["others_front", "front_margin", "front_rank"]


def cross_plus(frame):
    """Quinella-implied win share and the rank gap between the two pools (in place). Returns the column names."""
    share = np.exp(1.5 * frame["quinella_top2"])
    frame["quinella_win"] = np.log(share / share.groupby(frame["race"]).transform("sum"))
    frame["rank_gap"] = (frame.groupby("race")["market"].rank(ascending=False)
                         - frame.groupby("race")["quinella_top2"].rank(ascending=False))
    return ["quinella_win", "rank_gap"]


def drift_draw(frame, donors, rng):
    """Simulated log(pre-close / final) win-odds move per runner, drawn from observed moves of runners
    with the same result and final-odds band. Drawing by result keeps the fact that late money is informed."""
    band = pd.cut(frame["win_odds"], DRIFT_BANDS, right=False, labels=False).to_numpy()
    delta = np.empty(len(frame))
    groups = pd.DataFrame({"won": frame["won"].to_numpy(), "band": band}).groupby(["won", "band"]).indices
    for key, idx in groups.items():
        delta[idx] = rng.choice(donors[key], len(idx))
    return delta


def paid_lookup(exotics, kind):
    rows = exotics[exotics["kind"] == f"{kind}_paid"]
    combo = rows["combo"].astype(str)
    if kind == "quinella":
        combo = combo.map(lambda s: "-".join(map(str, sorted(map(int, s.split("-"))))))
    return dict(zip(zip(rows["race"], combo), rows["value"]))


def settle(tickets, paid):
    dividend = np.array([paid.get((r, c), 0.0) for r, c in zip(tickets["race"], tickets["combo"])])
    refund = np.where(dividend > 0, net_refund(STAKE, np.maximum(dividend, 1)), 0)
    return tickets.assign(dividend=dividend, refund=refund, net=refund - STAKE)


def pick(c, edge, cap):
    t = c[(c["ev"] > edge) & (c["odds"] <= cap)]
    return t.sort_values("ev", ascending=False).drop_duplicates("race")


def block_ci(t, reps=2000, seed=20261129):
    if len(t) < 10:
        return np.nan, np.nan
    week = pd.to_datetime(t["date"]).dt.to_period("W").astype(str)
    g = t.groupby(week).agg(net=("net", "sum"), n=("net", "size"))
    net, n = g["net"].to_numpy(), g["n"].to_numpy()
    m = len(g)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        starts = rng.integers(0, m, int(np.ceil(m / 4)))
        ids = (np.add.outer(starts, np.arange(4)).ravel() % m)[:m]
        out.append(net[ids].sum() / (STAKE * n[ids].sum()))
    return np.quantile(out, [.025, .975])


def summarise(t):
    lo, hi = block_ci(t)
    stakes = STAKE * len(t)
    return dict(tickets=len(t), hits=int((t["dividend"] > 0).sum()) if len(t) else 0,
                stakes=stakes, net=float(t["net"].sum()) if len(t) else 0.0,
                roi=float(t["net"].sum() / stakes) if stakes else np.nan, lower=lo, upper=hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("features", type=Path)
    ap.add_argument("exotics", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--first-train", default="2004-01-01", help="earlier days only build form history")
    ap.add_argument("--first-test", type=int, default=2006)
    ap.add_argument("--last-test", type=int, default=2026)
    ap.add_argument("--forward", nargs=2, metavar=("START", "END"),
                    help="one test window of unseen days instead of yearly folds; tickets are saved before settling")
    ap.add_argument("--types", nargs="+", default=list(TYPES), choices=TYPES)
    ap.add_argument("--cross-pool", action="store_true",
                    help="experiment: add each runner's top-two probability implied by the quinella pool")
    ap.add_argument("--cross-pool-plus", action="store_true",
                    help="experiment: --cross-pool plus quinella-implied win share, rank gap and pool-size ratio")
    ap.add_argument("--advanced", action="store_true",
                    help="experiment: add the speed-par, running-style and fitness features built by prepare.py")
    ap.add_argument("--pace", action="store_true", help="experiment: race pace-scenario features")
    ap.add_argument("--extra", type=Path, nargs="*", default=[],
                    help="experiment: CSVs keyed by date, race, gate whose other columns become features")
    ap.add_argument("--save-probs", action="store_true", help="also write every test runner's probability")
    ap.add_argument("--window", type=int, default=WINDOW_DAYS, help="clean race days in the rule-selection window")
    ap.add_argument("--calib-window", type=int, default=WINDOW_DAYS, help="clean race days in the market-blend window")
    ap.add_argument("--model", default="lightgbm_base",
                    help="estimator from compare_models.estimator: lightgbm_base, catboost, xgboost, extratrees, "
                         "lambdarank, raceboost, deepsets, attention, clogit (Benter), ensemble:a+b+c")
    ap.add_argument("--track-bias", action="store_true",
                    help="experiment: add same-day track bias from earlier races at the same track")
    ap.add_argument("--drift", type=Path,
                    help="simulation: decide on pre-close odds drawn from this donor table (drift_donors.py), settle at final")
    ap.add_argument("--drift-source", default="hk_T0")
    ap.add_argument("--drift-seed", type=int, default=0)
    ap.add_argument("--drift-quinella", action="store_true",
                    help="also move each quinella pair by the mean of its two runners' moves")
    ap.add_argument("--drift-quinella-beta", type=float, default=1.0,
                    help="pair move = beta x mean runner move (JRA measured 0.90 at 5 minutes out)")
    ap.add_argument("--drift-quinella-noise", type=float, default=0.0,
                    help="extra independent pair noise, sd as a multiple of the median |mean move| (JRA: 1.24)")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.features, low_memory=False)
    data = data[data["track"].ne("영천") & data["date"].ge(args.first_train)]
    data = ready(data)
    data["race_no"] = data["race"].str.rsplit("_", n=1).str[1].astype(int)
    ex = pd.read_csv(args.exotics)
    races = data[["race", "date", "track", "race_no"]].drop_duplicates()
    ex = ex.merge(races, on=["date", "track", "race_no"])
    pool = ex[(ex["kind"] == "pool") & (ex["combo"] == "win")].set_index("race")["value"]
    clean = ~data["date"].between(*BROKEN) & data["race"].map(pool).ge(MIN_WIN_POOL)
    print(f"clean races {data.loc[clean, 'race'].nunique()} of {data['race'].nunique()}", flush=True)
    data = data[clean]
    qodds = {race: dict(zip(g["combo"], g["value"])) for race, g in ex[ex["kind"] == "quinella_odds"].groupby("race")}
    paid = {kind: paid_lookup(ex, kind) for kind in TYPES}

    base = FEATURES + PRIOR_DOMAIN + ["log_win", "log_place"]
    quinella = ex[ex["kind"] == "quinella_odds"][["race", "combo", "value"]]
    args.cross_pool = args.cross_pool or args.cross_pool_plus
    if args.cross_pool:
        top2 = quinella_top2(quinella)
        data["quinella_top2"] = np.log(top2.reindex(pd.MultiIndex.from_frame(data[["race", "gate"]])).to_numpy().clip(1e-4))
        data["quinella_vs_win"] = data["quinella_top2"] - np.log(data["market"])
        base = base + ["quinella_top2", "quinella_vs_win"]
    if args.cross_pool_plus:
        pools = ex[ex["kind"] == "pool"].pivot_table(index="race", columns="combo", values="value")
        data["pool_ratio"] = np.log(data["race"].map(pools["quinella"] / pools["win"]).clip(lower=1))
        base = base + ["pool_ratio"] + cross_plus(data)

    if args.track_bias:
        base = base + track_bias(data)
    if args.advanced:
        base = base + ADVANCED
    if args.pace:
        base = base + pace_scenario(data)
    for path in args.extra:
        extra = pd.read_csv(path)
        cols = [c for c in extra.columns if c not in ("date", "race", "gate")]
        merged = data[["date", "race", "gate"]].merge(extra, on=["date", "race", "gate"], how="left")
        for c in cols:
            data[c] = merged[c].to_numpy()
        base = base + cols
    categories = {name: pd.Index(data[name].dropna().unique()) for name in CATEGORICAL}
    matrix = data[base].copy()
    for name in CATEGORICAL:
        matrix[name] = categories[name].get_indexer(data[name])
    matrix = matrix.fillna(0).replace([np.inf, -np.inf], 0).astype("float32")

    if args.forward:
        folds = [(int(args.forward[0][:4]), *args.forward)]
    else:
        folds = [(year, f"{year}-01-01", f"{year}-12-31") for year in range(args.first_test, args.last_test + 1)]
    results, ledgers, rules, quality, saved = [], [], [], [], []
    if args.drift:
        d = pd.read_csv(args.drift)
        d = d[d["source"] == args.drift_source]
        donors = {key: g["delta"].to_numpy() for key, g in d.groupby(["won", "band"])}
        rng = np.random.default_rng(args.drift_seed)
    for year, test_from, test_to in folds:
        days = np.sort(data.loc[data["date"].lt(test_from), "date"].unique())
        if len(days) < 2 * args.window + args.calib_window:
            continue
        select_from, calib_from = days[-args.window], days[-args.window - args.calib_window]
        part = {
            "train": data["date"].lt(calib_from),
            "calib": data["date"].ge(calib_from) & data["date"].lt(select_from),
            "select": data["date"].ge(select_from) & data["date"].lt(test_from),
            "test": data["date"].between(test_from, test_to),
        }
        if not part["test"].any():
            continue
        single = data.groupby("race")["won"].transform("sum").eq(1)
        train = data[part["train"] & single]
        fit = estimator(args.model, matrix.loc[train.index].to_numpy(), train, Races(train))
        frames = {k: data[m] for k, m in part.items() if k != "train"}
        mats = {k: matrix.loc[f.index] for k, f in frames.items()}
        if args.drift:
            # Decisions in the test window use simulated pre-close prices; dividends stay official.
            t = frames["test"].copy()
            delta = drift_draw(t, donors, rng)
            t["win_odds"] = t["win_odds"] * np.exp(delta)
            inv = 1 / t["win_odds"]
            t["market"] = inv / inv.groupby(t["race"]).transform("sum")
            t["log_win"] = -np.log(t["win_odds"])
            m = mats["test"].copy()
            m["log_win"] = t["log_win"].astype("float32")
            if args.cross_pool:
                if args.drift_quinella:
                    move = pd.Series(delta, index=pd.MultiIndex.from_frame(t[["race", "gate"]]))
                    q = quinella[quinella["race"].isin(set(t["race"]))].copy()
                    pairs = q["combo"].str.split("-", expand=True).astype(int)
                    a = move.reindex(pd.MultiIndex.from_arrays([q["race"], pairs[0]])).to_numpy()
                    b = move.reindex(pd.MultiIndex.from_arrays([q["race"], pairs[1]])).to_numpy()
                    mean_move = np.nan_to_num((a + b) / 2)
                    # JRA 실측(분석/jra/results/drift_assumption.csv, 5분 전): 조합 변동 = 0.90 × 평균 + 독립 잡음,
                    # 잡음 표준편차는 |평균 변동| 중앙값의 1.24배. 옵션이 0이면 예전 가정(평균만큼)과 같다.
                    noise = args.drift_quinella_noise * np.median(np.abs(mean_move[mean_move != 0]))
                    q["value"] = q["value"] * np.exp(args.drift_quinella_beta * mean_move
                                                     + rng.normal(0, noise, len(q)) * (noise > 0))
                    t["quinella_top2"] = np.log(quinella_top2(q).reindex(
                        pd.MultiIndex.from_frame(t[["race", "gate"]])).to_numpy().clip(1e-4))
                t["quinella_vs_win"] = t["quinella_top2"] - np.log(t["market"])
                m["quinella_top2"] = t["quinella_top2"].astype("float32")
                m["quinella_vs_win"] = t["quinella_vs_win"].astype("float32")
                if args.cross_pool_plus:
                    for col in cross_plus(t):
                        m[col] = t[col].astype("float32")
            frames["test"], mats["test"] = t, m
        prob = {}
        cal = frames["calib"][single.loc[frames["calib"].index]]
        rc = Races(cal)
        w = calibrate(rc, fit(matrix.loc[cal.index].to_numpy(), rc), cal["won"].to_numpy() == 1)
        for k, f in frames.items():
            r = Races(f)
            prob[k] = r.prob(w[0] * r.market + w[1] * fit(mats[k].to_numpy(), r))
        f = frames["test"].assign(p=prob["test"])
        if args.save_probs:
            saved.append(f[["date", "race", "gate", "p", "market", "won"]].assign(year=year))
        f = f[f.groupby("race")["won"].transform("sum").eq(1) & f["won"].eq(1)]
        gain = np.log(f["p"]) - np.log(f["market"])
        quality.append(dict(year=year, races=len(f), logloss_model=-np.log(f["p"]).mean(),
                            logloss_market=-np.log(f["market"]).mean(), gain_mean=gain.mean(), gain_sd=gain.std(),
                            t=gain.mean() / gain.std() * np.sqrt(len(f)) if len(f) > 1 else np.nan))
        cand = {k: candidates(f, prob[k], qodds) for k, f in frames.items()}
        # Results of the calibration half are used to fit the place / quinella blends.
        for kind in args.types:
            c = cand["calib"][kind]
            hit = np.array([(r, x) in paid[kind] for r, x in zip(c["race"], c["combo"])], dtype=float)
            if kind == "win":
                blend = lambda d: d["base"].to_numpy()
            else:
                blend = fit_blend(kind, c, hit)
            for k in ("select", "test"):
                d = cand[k][kind]
                d["p"] = blend(d)
                d["ev"] = d["p"] * net_refund(STAKE, d["odds"].to_numpy()) / STAKE - 1
            grid = []
            for edge in EDGES:
                for cap in CAPS:
                    t = settle(pick(cand["select"][kind], edge, cap), paid[kind])
                    if len(t) >= MIN_TICKETS:
                        grid.append(dict(edge=edge, cap=cap, **summarise(t)))
            grid = pd.DataFrame(grid)
            chosen = None
            if len(grid):
                grid = grid.sort_values(["lower", "roi"], ascending=False)
                top = grid.iloc[0]
                if top["roi"] > 0:
                    chosen = top
            rules.append(dict(year=year, kind=kind, calib_from=calib_from, select_from=select_from,
                              bet=chosen is not None,
                              **({} if chosen is None else chosen.to_dict())))
            if chosen is None:
                continue
            # Tickets are fixed from odds and features, then joined to official dividends.
            tickets = pick(cand["test"][kind], chosen["edge"], chosen["cap"])
            if args.forward:
                tickets.to_csv(args.output / f"tickets_{kind}.csv", index=False)
            t = settle(tickets, paid[kind]).assign(year=year, kind=kind)
            ledgers.append(t)
            results.append(dict(year=year, kind=kind, edge=chosen["edge"], cap=chosen["cap"], **summarise(t)))
        print(year, "done", flush=True)

    rules = pd.DataFrame(rules)
    ledger = pd.concat(ledgers) if ledgers else pd.DataFrame()
    results = pd.DataFrame(results)
    pd.DataFrame(quality).to_csv(args.output / ("probability.csv" if args.forward else "quality.csv"), index=False)
    if saved:
        pd.concat(saved).to_csv(args.output / "test_probabilities.csv.gz", index=False)
    if args.forward:
        rules.to_csv(args.output / "rules.csv", index=False)
        results.to_csv(args.output / "results.csv", index=False)
        ledger.to_csv(args.output / "ledger.csv", index=False)
        print(rules.round(4).to_string())
        print(results.round(4).to_string())
        return
    pooled = []
    for label, mask in (("unseen_to_2021", ledger["year"].le(2021)), ("seen_2022_2026", ledger["year"].ge(2022)),
                        ("all", ledger["year"].ge(0))):
        for kind in TYPES + ("total",):
            t = ledger[mask & (ledger["kind"].eq(kind) | (kind == "total"))]
            pooled.append(dict(period=label, kind=kind, **summarise(t)))
    rules.to_csv(args.output / "rules.csv", index=False)
    results.to_csv(args.output / "by_year.csv", index=False)
    pd.DataFrame(pooled).to_csv(args.output / "pooled.csv", index=False)
    ledger.to_csv(args.output / "ledger.csv.gz", index=False)
    print(results.round(4).to_string())
    print(pd.DataFrame(pooled).round(4).to_string())


if __name__ == "__main__":
    main()
