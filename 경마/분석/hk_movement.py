"""Do Hong Kong odds movements predict winners, and can a bettor use them?

Decision time: the last snapshot before the listed start (about 2.6 minutes before).
Inputs known then: odds at decision time, and their change since about 10 and 30 minutes before.
Payout is the final dividend, which the bettor does not know when betting.
Races are split by date: the first 60% train (and choose the EV floor), the rest test.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from hk_drift import load, snapshot

EDGES = (0, .05, .10, .20, .30)


def softmax_prob(w, x, race):
    z = x @ w
    z = z - pd.Series(z).groupby(race).transform("max").to_numpy()
    e = np.exp(z)
    return e / pd.Series(e).groupby(race).transform("sum").to_numpy()


def fit(x, race, won):
    loss = lambda w: -np.mean(np.log(np.clip(softmax_prob(w, x, race)[won == 1], 1e-12, 1)))
    return minimize(loss, np.r_[1, np.zeros(x.shape[1] - 1)], method="L-BFGS-B").x


def logloss(p, won):
    return -np.mean(np.log(p[won == 1]))


def block_ci(net, day, reps=2000):
    g = pd.DataFrame({"net": net, "day": day}).groupby("day")["net"].agg(["sum", "size"])
    rng = np.random.default_rng(20261129)
    m = len(g)
    boot = [g.iloc[rng.integers(0, m, m)].pipe(lambda b: b["sum"].sum() / b["size"].sum()) for _ in range(reps)]
    return np.quantile(boot, [.025, .975])


def main():
    live, perf = load(Path(sys.argv[1] if len(sys.argv) > 1 else "원자료/홍콩_nch015"))
    keys = ["d", "race_no", "gate"]
    x = snapshot(live, 0).merge(snapshot(live, 10).drop(columns="t"), on=keys)
    x = x.merge(snapshot(live, 30).drop(columns="t"), on=keys)
    x = x.merge(perf[keys + ["final", "won"]], on=keys)
    x = x[x["final"] >= 1]
    x = x[x.groupby(["d", "race_no"])["won"].transform("sum").eq(1)].copy()
    x["race"] = x["d"] + "_" + x["race_no"].astype(str)
    for col in ("o0", "final"):
        p = 1 / x[col]
        x[f"p_{col}"] = p / p.groupby(x["race"]).transform("sum")
    x["move10"] = np.log(x["o10"] / x["o0"])      # > 0: shortened in the last ~10 minutes
    x["move30"] = np.log(x["o30"] / x["o10"])
    days = np.sort(x["d"].unique())
    train = x["d"].le(days[int(len(days) * .6)])
    feats = np.c_[np.log(x["p_o0"]), x["move10"], x["move30"]]
    race = x["race"].to_numpy()
    won = x["won"].to_numpy()

    w = fit(feats[train], race[train], won[train])
    x["p_model"] = softmax_prob(w, feats, race)
    # Expected final odds given what is known at decision time (log-linear, fitted on train).
    design = np.c_[np.ones(len(x)), np.log(x["o0"]), x["move10"], x["move30"]]
    target = np.log(x["final"] / x["o0"]).to_numpy()
    beta, *_ = np.linalg.lstsq(design[train], target[train], rcond=None)
    resid = target[train] - design[train] @ beta
    x["exp_final"] = x["o0"] * np.exp(design @ beta + resid.var() / 2)

    test = ~train
    print(f"weights (log p at decision, move last 10 min, move 30→10 min): {w.round(3)}")
    print(f"races train {x.loc[train, 'race'].nunique()}, test {x.loc[test, 'race'].nunique()}")
    print("Test log loss (lower is better):")
    for name, col in (("odds at decision time", "p_o0"), ("decision odds + movement", "p_model"),
                      ("final odds (not known when betting)", "p_final")):
        print(f"  {name:38s} {logloss(x.loc[test, col].to_numpy(), won[test]):.5f}")

    x["ev"] = x["p_model"] * x["exp_final"] - 1
    rows = []
    for part, mask in (("train", train), ("test", test)):
        for edge in EDGES:
            b = x[mask & x["ev"].gt(edge)].sort_values("ev", ascending=False).drop_duplicates("race")
            net = (b["won"] * b["final"] - 1).to_numpy()
            lo, hi = block_ci(net, b["d"].to_numpy()) if len(b) >= 10 else (np.nan, np.nan)
            rows.append(dict(part=part, edge=edge, bets=len(b), hits=int(b["won"].sum()),
                             roi=net.mean() if len(b) else np.nan, lower=lo, upper=hi))
    grid = pd.DataFrame(rows)
    eligible = grid[(grid["part"] == "train") & grid["bets"].ge(50)]
    chosen = eligible.sort_values("lower").iloc[-1]["edge"] if len(eligible) else "none (no floor had 50 train bets)"
    print(f"\nOne bet per race at final dividend. EV floor chosen on train by CI lower bound: {chosen}")
    print(f"Share of test horses with EV > 0: {x.loc[test, 'ev'].gt(0).mean():.4f}")
    print(grid.round(4).to_string(index=False))
    every = x[test]
    print(f"\nBaseline, every horse in test at final odds: ROI {(every['won'] * every['final']).sum() / len(every) - 1:.4f}")


if __name__ == "__main__":
    main()
