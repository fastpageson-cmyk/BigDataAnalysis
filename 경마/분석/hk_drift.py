"""How much do Hong Kong win odds move before the off, and is the move predictable?

Input: 원자료/홍콩_nch015 (public scrape of HKJC, 2016-09..2018-07 live odds; capture_time in UTC).
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def load(src):
    """HK live odds aligned to the listed start (minutes, t<0 before) and final results."""
    races = pd.read_csv(src / "races.csv.gz")
    races = races[races["race_country"] == "HK"].assign(d=lambda r: r["race_date"].str[:10])
    races["start"] = pd.to_datetime(races["d"] + " " + races["race_time"])
    live = pd.read_csv(src / "live_odds.csv.gz")
    live = live[live["race_country"] == "HK"]
    live["cap"] = pd.to_datetime(live["capture_time"]) + pd.Timedelta(hours=8)
    live = live.merge(races[["d", "race_no", "start"]], left_on=["race_date", "race_no"], right_on=["d", "race_no"])
    live["t"] = (live["cap"] - live["start"]).dt.total_seconds() / 60
    live = live.sort_values(["d", "race_no", "t"])

    perf = pd.read_csv(src / "performances.csv.gz", low_memory=False)
    perf = perf[perf["race_country"] == "HK"].assign(d=lambda p: p["race_date"].str[:10])
    perf["gate"] = pd.to_numeric(perf["horse_no"], errors="coerce")
    perf["final"] = pd.to_numeric(perf["winning_odds"], errors="coerce")
    perf["won"] = pd.to_numeric(perf["final_placing"], errors="coerce").eq(1).astype(int)
    perf = perf.dropna(subset=["gate", "final"])
    return live, perf


def snapshot(live, minutes):
    """Last captured win odds at least `minutes` before the listed start."""
    last = live[live["t"] <= -minutes].groupby(["d", "race_no"]).tail(1)
    rows = [(r.d, r.race_no, int(g), float(o), r.t)
            for r in last.itertuples() for g, o in (json.loads(r.data).get("win") or {}).items()
            if str(o).replace(".", "", 1).isdigit()]
    out = pd.DataFrame(rows, columns=["d", "race_no", "gate", f"o{minutes}", "t"])
    return out[out[f"o{minutes}"] >= 1]



def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "원자료/홍콩_nch015")
    live, perf = load(src)
    print("Odds move from snapshot to final dividend odds")
    for minutes in (0, 5, 10, 30, 60):
        s = snapshot(live, minutes).merge(perf[["d", "race_no", "gate", "final"]], on=["d", "race_no", "gate"])
        change = s["final"] / s[f"o{minutes}"] - 1
        print(f"  ≥{minutes:>2} min before start (median {s['t'].median():5.1f}): |change| median {change.abs().median():.1%}, "
              f"p90 {change.abs().quantile(.9):.1%}, races {s.groupby(['d', 'race_no']).ngroups}")

    x = snapshot(live, 5).merge(snapshot(live, 30).drop(columns="t"), on=["d", "race_no", "gate"])
    x = x.merge(perf[["d", "race_no", "gate", "final", "won"]], on=["d", "race_no", "gate"])
    x = x[x["final"] >= 1]
    x["late"] = np.log(x["o5"] / x["final"])           # > 0: shortened after the snapshot
    for col, name in (("o5", "p_snapshot"), ("final", "p_final")):
        p = 1 / x[col]
        x[name] = p / p.groupby([x["d"], x["race_no"]]).transform("sum")
    x["quintile"] = pd.qcut(x["late"], 5, labels=False, duplicates="drop")
    print("\nLate move quintile (4 = shortened most) vs actual win rate")
    print(x.groupby("quintile").agg(n=("won", "size"), win=("won", "mean"), p_snapshot=("p_snapshot", "mean"),
                                    p_final=("p_final", "mean")).round(4).to_string())

    x["trend"] = np.log(x["o5"] / x["o30"])
    y = (-x["late"]).to_numpy()
    race_ids = x[["d", "race_no"]].drop_duplicates()
    train = race_ids.sample(frac=.6, random_state=1).assign(train=True)
    mask = x.merge(train, on=["d", "race_no"], how="left")["train"].eq(True).to_numpy()
    features = np.c_[x["trend"], np.log(x["o5"])]
    fit = LinearRegression().fit(features[mask], y[mask])
    pred = fit.predict(features[~mask])
    r2 = 1 - ((y[~mask] - pred) ** 2).sum() / ((y[~mask] - y[~mask].mean()) ** 2).sum()
    print(f"\nPredicting log(final / 5-min odds) from the 30→5 min trend and the 5-min odds: holdout R² {r2:.3f}")


if __name__ == "__main__":
    main()
