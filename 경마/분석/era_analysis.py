"""Why is the edge concentrated after 2016? Year-by-year market structure next to model results.
Usage: python era_analysis.py features.csv exotics.csv walkforward_run_dir output.csv"""
import sys

import numpy as np
import pandas as pd

from walkforward import BROKEN, MIN_WIN_POOL, quinella_top2

feats, exo, run, out = sys.argv[1:5]
d = pd.read_csv(feats, low_memory=False, usecols=["date", "race", "track", "gate", "n", "win_odds", "won"])
d = d[d["track"].ne("영천") & d["date"].ge("2006-01-01") & d["win_odds"].ge(1)]
d["race_no"] = d["race"].str.rsplit("_", n=1).str[1].astype(int)
ex = pd.read_csv(exo).merge(d[["race", "date", "track", "race_no"]].drop_duplicates(), on=["date", "track", "race_no"])
pools = ex[ex["kind"] == "pool"].pivot_table(index="race", columns="combo", values="value")
d = d[~d["date"].between(*BROKEN) & d["race"].map(pools["win"]).ge(MIN_WIN_POOL)]
d = d[d.groupby("race")["won"].transform("sum").eq(1)]
inv = 1 / d["win_odds"]
d["book"] = inv.groupby(d["race"]).transform("sum")
d["p_win"] = inv / d["book"]
top2 = quinella_top2(ex[ex["kind"] == "quinella_odds"][["race", "combo", "value"]])
d["top2"] = top2.reindex(pd.MultiIndex.from_frame(d[["race", "gate"]])).to_numpy()
d = d[d.groupby("race")["top2"].transform(lambda x: x.notna().all())]
s = d["top2"] ** 1.5
d["p_quin"] = s / s.groupby(d["race"]).transform("sum")
d["year"] = d["date"].str[:4].astype(int)
w = d[d["won"].eq(1)]
by = w.groupby("year").agg(races=("race", "size"), field=("n", "mean"), book=("book", "median"),
                           ll_win_market=("p_win", lambda p: -np.log(p).mean()),
                           ll_quinella_market=("p_quin", lambda p: -np.log(p).mean()))
by["quinella_better"] = by["ll_win_market"] - by["ll_quinella_market"]
races = d.drop_duplicates("race")
by["win_pool_M"] = races.groupby("year")["race"].apply(lambda r: pools.loc[r, "win"].median() / 1e6)
by["quinella_over_win"] = races.groupby("year")["race"].apply(lambda r: (pools.loc[r, "quinella"] / pools.loc[r, "win"]).median())
q = pd.read_csv(f"{run}/quality.csv").set_index("year")
l = pd.read_csv(f"{run}/ledger.csv.gz")
by["model_gain"] = q["gain_mean"]
by["bets"] = l.groupby("year").size()
by["roi"] = l.groupby("year")["net"].sum() / (1000 * by["bets"])
by.round(4).to_csv(out)
print(by.round(3).to_string())
print("\ncorrelation across years with ROI:")
print(by[["quinella_better", "quinella_over_win", "win_pool_M", "book", "model_gain"]].corrwith(by["roi"]).round(2).to_string())
