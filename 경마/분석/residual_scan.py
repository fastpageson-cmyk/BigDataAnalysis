"""Where does the model still miss? Bin candidate variables and compare actual wins with predicted ones.

z = sum(won - p) / sqrt(sum p(1-p)) per bin. A variable whose bins show large |z| in the discovery years
carries information the model is not using. Usage:
  python residual_scan.py features.csv test_probabilities.csv.gz output.csv [first_year last_year]
"""
import sys

import numpy as np
import pandas as pd

CATEGORICAL = {"weather", "wet", "going_known", "promotion", "first_after_layoff", "second_after_layoff",
               "wide_leader", "track", "sex", "grade", "going", "weight_rule"}
SKIP = {"date", "race", "gate", "won", "top3", "finish_rank", "finish_seconds", "first_200_seconds",
        "last_600_seconds", "official_win_dividend", "win_odds", "place_odds", "horse", "jockey", "trainer"}


def scan(x, col):
    v = x[col]
    if col in CATEGORICAL or v.dtype == object:
        bins = v.astype(str)
    else:
        v = pd.to_numeric(v, errors="coerce")
        bins = pd.qcut(v.rank(method="first"), 5, labels=False).astype("Int64").astype(str).where(v.notna(), "missing")
    g = x.assign(bin=bins).groupby("bin").agg(n=("won", "size"), act=("won", "sum"), exp=("p", "sum"),
                                              var=("pq", "sum"))
    g = g[g["n"] >= 300]
    g["z"] = (g["act"] - g["exp"]) / np.sqrt(g["var"])
    g["ratio"] = g["act"] / g["exp"]
    return g


def main():
    feats, probs, out = sys.argv[1:4]
    first, last = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (2006, 2016)
    p = pd.read_csv(probs)
    p = p[p["year"].between(first, last)]
    f = pd.read_csv(feats, low_memory=False)
    x = p.merge(f.drop(columns=["won"]), on=["date", "race", "gate"])
    x["pq"] = x["p"] * (1 - x["p"])
    rows = []
    for col in [c for c in f.columns if c not in SKIP]:
        g = scan(x, col)
        if len(g) < 2:
            continue
        worst = g.loc[g["z"].abs().idxmax()]
        rows.append(dict(variable=col, max_abs_z=abs(worst["z"]), worst_bin=worst.name, ratio=worst["ratio"],
                         chi2=(g["z"] ** 2).sum(), bins=len(g)))
    res = pd.DataFrame(rows).sort_values("chi2", ascending=False)
    res.to_csv(out, index=False)
    print(f"runners {len(x)}, years {first}-{last}; overall actual/predicted {x['won'].sum() / x['p'].sum():.3f}")
    print(res.head(20).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
