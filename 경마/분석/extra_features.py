"""Features from information the base table lacks: rider and stable changes (from the result reports).

Output columns, keyed by date, race, gate (same keys as prepare_extended.py):
  jockey_changed, trainer_changed : the horse's previous start had a different rider / trainer (NaN for a debut)
  jockey_rate, prev_jockey_rate   : shrunk win rate of today's / last time's rider over earlier race days
  jockey_upgrade                  : jockey_rate - prev_jockey_rate (0 when the rider is unchanged)
Usage: python extra_features.py output.csv archive [archive ...]
"""
from collections import Counter
from pathlib import Path
import sys

import pandas as pd

from prepare import parse_races


def runners(archives):
    rows = []
    for archive in archives:
        for day in (archive / "dates.txt").read_text().split():
            for race in parse_races(archive / f"{day}.rpt", Counter(), True, True):
                for r in race:
                    rows.append((r["date"].isoformat(), r["track"] + "_" + r["race"], r["track"], r["gate"],
                                 r["horse"], r["jockey"], r["trainer"], int(r["rank"] == 1)))
    return pd.DataFrame(rows, columns=["date", "race", "track", "gate", "horse", "jockey", "trainer", "won"])


def prior_rate(df, key):
    """Wins / starts of `key` over race days before this one, shrunk toward 10% with 10 pseudo-starts."""
    day = df.groupby([key, "date"]).agg(starts=("won", "size"), wins=("won", "sum")).reset_index()
    day = day.sort_values([key, "date"])
    g = day.groupby(key)
    day["rate"] = (g["wins"].cumsum() - day["wins"] + 1) / (g["starts"].cumsum() - day["starts"] + 10)
    return day.set_index([key, "date"])["rate"]


def main():
    out = Path(sys.argv[1])
    d = runners([Path(a) for a in sys.argv[2:]])
    d = d.sort_values(["date", "race", "gate"]).reset_index(drop=True)
    rate = prior_rate(d, "jockey")
    d["jockey_rate"] = rate.reindex(pd.MultiIndex.from_frame(d[["jockey", "date"]])).to_numpy()
    h = d.groupby(["track", "horse"], sort=False)  # horse names are unique within a track's register
    prev_jockey = h["jockey"].shift()
    d["jockey_changed"] = (d["jockey"] != prev_jockey).astype(float).where(prev_jockey.notna())
    d["trainer_changed"] = (d["trainer"] != h["trainer"].shift()).astype(float).where(prev_jockey.notna())
    prev = pd.DataFrame({"jockey": prev_jockey, "date": d["date"]})
    d["prev_jockey_rate"] = rate.reindex(pd.MultiIndex.from_frame(prev.fillna(""))).to_numpy()
    # the previous rider's rate as of today: fall back to his latest earlier value when he did not ride today
    missing = d["prev_jockey_rate"].isna() & prev_jockey.notna()
    if missing.any():
        latest = rate.reset_index().sort_values("date")
        latest = latest.groupby("jockey")[["date", "rate"]].apply(lambda g: g.set_index("date")["rate"])
        def asof(j, day):
            s = latest.get(j) if isinstance(latest, pd.Series) and j in latest.index.get_level_values(0) else None
            return s[s.index <= day].iloc[-1] if s is not None and (s.index <= day).any() else 0.1
        d.loc[missing, "prev_jockey_rate"] = [asof(j, day) for j, day in zip(prev_jockey[missing], d.loc[missing, "date"])]
    d["jockey_upgrade"] = (d["jockey_rate"] - d["prev_jockey_rate"]).where(d["jockey_changed"].eq(1), 0.0)
    cols = ["date", "race", "gate", "jockey_changed", "trainer_changed", "jockey_rate", "prev_jockey_rate",
            "jockey_upgrade"]
    d[cols].to_csv(out, index=False)
    print(f"{len(d)} runners; rider changed {d['jockey_changed'].mean():.3f}, "
          f"trainer changed {d['trainer_changed'].mean():.3f}")


if __name__ == "__main__":
    main()
