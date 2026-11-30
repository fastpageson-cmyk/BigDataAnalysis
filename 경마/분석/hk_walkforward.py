"""Hong Kong win-bet walk-forward, same procedure as walkforward.py.

Per test year Y: LightGBM on form features + market log-probability trained on all years
before Y-1; Y-1 January–June calibrates the market blend; Y-1 July–December chooses the EV floor
and odds cap by the 95% CI lower bound (skip the year if that rule lost); Y is the test.
Prices are final win odds (HK dividends include the stake, no tax). Flat 1 unit, one bet per race.
"""
from pathlib import Path
import sys

from compare_models import Races, calibrate  # loads lightgbm before anything that pulls in torch
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit

from walkforward import block_ci, pick, STAKE

EDGES = (0, .05, .10, .20, .30, .50)
CAPS = (5, 10, 20, 50, np.inf)
MIN_BETS = 50
FEATURES = ["log_market", "rating", "rating_rel", "rating_change", "actual_weight", "weight_rel", "draw", "n",
            "distance", "class_code", "going_code", "venue_code", "surface_code", "starts", "win_rate",
            "last_rel", "mean3_rel", "last_lbw", "days_since", "distance_change", "body_change",
            "jockey_rate", "trainer_rate"]


def lengths(value):
    text = str(value).upper().strip()
    if text in ("N", "SH", "HD", "NOSE", "SHORT HEAD", "HEAD", "NECK", "NK", "-", "NAN", ""):
        return {"N": .25, "SH": .1, "HD": .2, "NOSE": .05, "SHORT HEAD": .1, "HEAD": .2, "NECK": .3, "NK": .3}.get(text, 0.0)
    whole, _, frac = text.partition("-")
    try:
        total = float(whole) if "/" not in whole else 0.0
        part = frac if frac else (whole if "/" in whole else "")
        if part:
            a, b = part.split("/")
            total += float(a) / float(b)
        return total
    except ValueError:
        return np.nan


def prior_rate(df, key):
    """Win rate of `key` (jockey or trainer) over earlier races only, shrunk toward 10%.
    A trainer can run several horses in one race, so counts are taken per race before shifting."""
    per_race = df.groupby([key, "race"], sort=False).agg(order=("order", "first"), starts=("won", "size"),
                                                          wins=("won", "sum")).sort_values("order")
    g = per_race.groupby(level=0, sort=False)
    per_race["prior"] = (g["wins"].cumsum() - per_race["wins"] + 1) / (g["starts"].cumsum() - per_race["starts"] + 10)
    return pd.Series(per_race["prior"].reindex(pd.MultiIndex.from_frame(df[[key, "race"]])).to_numpy(), index=df.index)


def build(src):
    p = pd.read_csv(src / "performances.csv.gz", low_memory=False)
    p = p[p["race_country"].eq("HK")].copy()
    p["date"] = p["race_date"].str[:10]
    p["place"] = pd.to_numeric(p["final_placing"], errors="coerce")
    p["odds"] = pd.to_numeric(p["winning_odds"], errors="coerce")
    for col in ("rating", "draw", "distance", "actual_weight", "on_date_weight"):
        p[col] = pd.to_numeric(p[col], errors="coerce")
    p = p[p["date"].ge("1982-01-01") & p["place"].between(1, 30) & p["odds"].ge(1)]
    p["race"] = p["date"] + "_" + p["race_no"].astype(int).astype(str)
    p["gate"] = pd.to_numeric(p["horse_no"], errors="coerce")
    p["gate"] = p["gate"].fillna(p.groupby("race").cumcount() + 1).astype(int)
    p = p[~p.duplicated(["race", "gate"], keep=False)]
    p["n"] = p.groupby("race")["race"].transform("size")
    p = p[p["n"].ge(5) & p.groupby("race")["place"].transform(lambda s: (s == 1).sum()).eq(1)]
    p["won"] = p["place"].eq(1).astype(int)
    p = p.sort_values(["date", "race_no", "gate"]).reset_index(drop=True)
    p["order"] = np.arange(len(p))

    inv = 1 / p["odds"]
    # The scrape misses runners in some races (2002–2004 especially). With HK's ~17.5% take a full
    # field has sum(1/odds) near 1.21; keep only races in a plausible band.
    book = inv.groupby(p["race"]).transform("sum")
    p = p[book.between(1.12, 1.35)].reset_index(drop=True)
    p["order"] = np.arange(len(p))
    inv = 1 / p["odds"]
    p["market"] = inv / inv.groupby(p["race"]).transform("sum")
    p["log_market"] = np.log(p["market"])
    by_race = p.groupby("race")
    p["rating_rel"] = p["rating"] - by_race["rating"].transform("mean")
    p["weight_rel"] = p["actual_weight"] - by_race["actual_weight"].transform("mean")
    for col, src_col in (("class_code", "race_class"), ("going_code", "going"),
                         ("venue_code", "race_location"), ("surface_code", "track")):
        p[col] = p[src_col].astype("category").cat.codes
    p["rel"] = (p["place"] - 1) / (p["n"] - 1)
    p["lbw"] = p["length_behind_winner"].map(lengths)

    h = p.groupby("horse_id", sort=False)
    p["starts"] = h.cumcount()
    p["win_rate"] = (h["won"].cumsum() - p["won"] + .1) / (p["starts"] + 1)
    p["last_rel"] = h["rel"].shift()
    p["mean3_rel"] = h["rel"].transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    p["last_lbw"] = h["lbw"].shift()
    p["days_since"] = (pd.to_datetime(p["date"]) - pd.to_datetime(h["date"].shift())).dt.days
    p["rating_change"] = p["rating"] - h["rating"].shift()
    p["distance_change"] = p["distance"] - h["distance"].shift()
    p["body_change"] = p["on_date_weight"] - h["on_date_weight"].shift()
    p["jockey_rate"] = prior_rate(p, "jockey_name")
    p["trainer_rate"] = prior_rate(p, "trainer_name")
    return p


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "원자료/홍콩_nch015")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "분석/hk")
    out.mkdir(parents=True, exist_ok=True)
    data = build(src)
    print(f"{data['race'].nunique()} races, {len(data)} runners, {data['date'].min()}..{data['date'].max()}", flush=True)
    x = data[FEATURES].astype("float32")

    results, ledgers, logloss = [], [], []
    for year in range(1990, 2019):
        prev = str(year - 1)
        part = {"train": data["date"].lt(f"{prev}-01-01"),
                "calib": data["date"].between(f"{prev}-01-01", f"{prev}-06-30"),
                "select": data["date"].between(f"{prev}-07-01", f"{prev}-12-31"),
                "test": data["date"].between(f"{year}-01-01", f"{year}-12-31")}
        if not part["test"].any():
            continue
        tr = part["train"].to_numpy()
        model = lgb.LGBMClassifier(n_estimators=240, learning_rate=.04, num_leaves=15, min_child_samples=130,
                                   reg_lambda=5, verbosity=-1, n_jobs=4, random_state=27)
        model.fit(x[tr], data.loc[tr, "won"])
        frames = {}
        for k in ("calib", "select", "test"):
            f = data[part[k]].copy()
            f["score"] = logit(np.clip(model.predict_proba(x[part[k].to_numpy()])[:, 1], 1e-5, 1 - 1e-5))
            frames[k] = f
        rc = Races(frames["calib"])
        w = calibrate(rc, frames["calib"]["score"].to_numpy(), frames["calib"]["won"].to_numpy() == 1)
        for k, f in frames.items():
            r = Races(f)
            f["p"] = r.prob(w[0] * r.market + w[1] * f["score"].to_numpy())
            f["ev"] = f["p"] * f["odds"] - 1
        t = frames["test"]
        logloss.append(dict(year=year, races=t["race"].nunique(), model=-np.log(t.loc[t["won"].eq(1), "p"]).mean(),
                            market=-np.log(t.loc[t["won"].eq(1), "market"]).mean(), w_market=w[0], w_model=w[1]))

        def tickets(f, edge, cap):
            b = pick(f.assign(combo=f["gate"].astype(str)), edge, cap)
            return b.assign(dividend=b["won"] * b["odds"], net=STAKE * (b["won"] * b["odds"] - 1))

        grid = []
        for edge in EDGES:
            for cap in CAPS:
                b = tickets(frames["select"], edge, cap)
                if len(b) >= MIN_BETS:
                    lo, hi = block_ci(b)
                    grid.append(dict(edge=edge, cap=cap, roi=b["net"].sum() / (STAKE * len(b)), lower=lo))
        grid = pd.DataFrame(grid)
        if len(grid) and grid.sort_values(["lower", "roi"]).iloc[-1]["roi"] > 0:
            rule = grid.sort_values(["lower", "roi"]).iloc[-1]
            b = tickets(t, rule["edge"], rule["cap"]).assign(year=year)
            ledgers.append(b)
            lo, hi = block_ci(b)
            results.append(dict(year=year, edge=rule["edge"], cap=rule["cap"], bets=len(b), hits=int(b["won"].sum()),
                                roi=b["net"].sum() / (STAKE * len(b)) if len(b) else np.nan, lower=lo, upper=hi))
        else:
            results.append(dict(year=year, bets=0))
        print(year, logloss[-1]["model"].round(4), logloss[-1]["market"].round(4), results[-1].get("bets"), flush=True)

    ledger = pd.concat(ledgers)
    lo, hi = block_ci(ledger)
    pd.DataFrame(results).to_csv(out / "walkforward_by_year.csv", index=False)
    pd.DataFrame(logloss).to_csv(out / "walkforward_logloss.csv", index=False)
    ledger[["year", "date", "race", "gate", "odds", "p", "ev", "won", "net"]].to_csv(out / "walkforward_ledger.csv.gz", index=False)
    ll = pd.DataFrame(logloss)
    print(f"\nmean test log loss model {ll['model'].mean():.5f} vs market {ll['market'].mean():.5f}; "
          f"model better in {(ll['model'] < ll['market']).sum()} of {len(ll)} years")
    print(f"pooled bets {len(ledger)}, hits {int(ledger['won'].sum())}, "
          f"ROI {ledger['net'].sum() / (STAKE * len(ledger)):.4f}, 95% CI {lo:.4f}..{hi:.4f}")
    every = data[data["date"].ge("1990-01-01")]
    print(f"baseline every horse 1990–2018: ROI {(every['won'] * every['odds']).sum() / len(every) - 1:.4f}")


if __name__ == "__main__":
    main()
