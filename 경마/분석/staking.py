"""Size win bets by confidence: fractional Kelly on the tickets a walkforward ledger already chose.

Each test year starts with 1,000,000 won. Stake = k × Kelly fraction × bankroll, at most 2% per race and
10% per day, rounded down to 100 won. Kelly uses the model probability and the odds seen at decision time.
Usage: python staking.py ledger.csv.gz [k]
"""
import sys

import numpy as np
import pandas as pd

from walkforward import net_refund

START, RACE_CAP, DAY_CAP = 1_000_000, .02, .10


def simulate(t, k):
    rows = []
    for year, g in t.sort_values(["date", "race"]).groupby("year"):
        bank, peak, drawdown, turnover = START, START, 0.0, 0.0
        for day, d in g.groupby("date", sort=True):
            day_left = DAY_CAP * bank
            settled = 0.0
            for r in d.itertuples():
                b = net_refund(1000, np.array([r.odds]))[0] / 1000 - 1
                kelly = max(0.0, (r.p * b - (1 - r.p)) / b)
                stake = 100 * np.floor(min(k * kelly, RACE_CAP) * bank / 100)
                stake = min(stake, 100 * np.floor(day_left / 100))
                if stake <= 0:
                    continue
                day_left -= stake
                turnover += stake
                refund = net_refund(stake, np.array([r.dividend]))[0] if r.dividend > 0 else 0.0
                settled += refund - stake
            bank += settled
            peak = max(peak, bank)
            drawdown = max(drawdown, 1 - bank / peak)
        rows.append(dict(year=year, turnover=turnover, end=bank, growth=bank / START - 1,
                         roi=(bank - START) / turnover if turnover else np.nan, drawdown=drawdown))
    return pd.DataFrame(rows)


def main():
    t = pd.read_csv(sys.argv[1])
    t = t[t["kind"] == "win"]
    k = float(sys.argv[2]) if len(sys.argv) > 2 else .25
    res = simulate(t, k)
    flat = t.groupby("year")["net"].sum() / (1000 * t.groupby("year").size())
    res["flat_roi"] = res["year"].map(flat)
    print(res.round(3).to_string(index=False))
    print(f"k={k}: turnover-weighted ROI {(res['end'] - START).sum() / res['turnover'].sum():+.3f}, "
          f"mean yearly growth {res['growth'].mean():+.3f}, years up {(res['growth'] > 0).sum()}/{len(res)}, "
          f"worst year {res['growth'].min():+.3f}, max drawdown {res['drawdown'].max():.3f}")


if __name__ == "__main__":
    main()
