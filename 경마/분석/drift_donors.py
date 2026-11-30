"""Observed pre-close → final win-odds moves, for the decision-time simulation in walkforward.py.

Each row is one runner: delta = log(pre-close odds / final odds), with the runner's result and final-odds band.
  hk_T0 : Hong Kong, last snapshot before the listed start (median 2.6 minutes), 1,509 races (nch015).
  kr_T8 : Korea, private 7–8 minute snapshots that cover the whole field (93 races, noisy).
Usage: python drift_donors.py output.csv
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from hk_drift import load, snapshot

BANDS = [1, 3, 6, 12, 25, np.inf]


def band(odds):
    return pd.cut(odds, BANDS, right=False, labels=False)


def hong_kong(src):
    live, perf = load(src)
    s = snapshot(live, 0).merge(perf[["d", "race_no", "gate", "final", "won"]], on=["d", "race_no", "gate"])
    s = s[s["final"] >= 1]
    return pd.DataFrame({"source": "hk_T0", "won": s["won"], "band": band(s["final"]),
                         "delta": np.log(s["o0"] / s["final"])})


def korea(snapshots, features):
    f = pd.read_csv(features, low_memory=False, usecols=["date", "race", "track", "gate", "win_odds", "won"])
    f = f[f["date"].ge("2026-09-01") & f["win_odds"].ge(1)]
    venue = {"서울": "SEOUL", "제주": "JEJU", "부산경남": "BUSAN"}
    f["key"] = (f["date"].str.replace("-", "") + "|" + f["track"].map(venue) + "_"
                + f["race"].str.rsplit("_", n=1).str[1].astype(int).map("{:02}".format))
    rows = [(p.stem + "|" + name, int(g), float(o))
            for p in sorted(Path(snapshots).glob("*.json"))
            for name, panels in json.loads(p.read_text()).items()
            for panel in ("T8", "T7") for g, o in (panels.get(panel) or {}).items()
            if isinstance(o, (int, float)) and o >= 1]
    s = pd.DataFrame(rows, columns=["key", "gate", "snap"]).drop_duplicates(["key", "gate"])
    m = s.merge(f, on=["key", "gate"])
    book = m.groupby("key")["snap"].transform(lambda x: (1 / x).sum())
    full = m.groupby("key")["gate"].transform("size").eq(m["key"].map(f.groupby("key").size()))
    m = m[book.between(1.1, 1.45) & full]
    return pd.DataFrame({"source": "kr_T8", "won": m["won"], "band": band(m["win_odds"]),
                         "delta": np.log(m["snap"] / m["win_odds"])})


def main():
    out = Path(sys.argv[1])
    donors = pd.concat([hong_kong(Path("../원자료/홍콩_nch015")),
                        korea("../원자료/배당_스냅샷", "../데이터/features_2003_2026.csv.gz")])
    donors.to_csv(out, index=False)
    print(donors.groupby(["source", "won"])["delta"].agg(["size", "median", lambda d: d.abs().median()]).round(3))


if __name__ == "__main__":
    main()
