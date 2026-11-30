"""베팅 금액·여러 마리 구매 최적화 (확정배당 기준, 단승).

걷기식 결과(test_probabilities.csv.gz의 모델 확률 p, rules.csv의 해마다 정한 기대수익 문턱·배당 상한)를 그대로 쓰고,
얼마를 몇 마리에 걸지만 바꾼다. 가격 영향: 말 몫 H = 매출 W × 0.8 / 배당, 내가 b를 걸면
배당 = (W + 경주에 건 내 돈 합) × 0.8 / (H + b). 환급 세금은 walkforward.net_refund.

방식
  flat_1000      : 기존 (1마리, 1,000원)
  flat_b         : 1마리, 고정 b원
  opt_top1 / opt_multi : 기대이익 p·환급(b) - b를 최대로 하는 b(1회 구매 상한 10만 원, 1만 원 단위)를
                   1마리 / 문턱을 넘는 모든 말에 건다. 모델 확률이 과할 수 있어 기대수익을 λ배로 줄여
                   금액을 정한다(λ는 2007~16에서 고르고 2017~26에 그대로 쓴다).
사용: python stake_opt.py <걷기식 결과 폴더> <features.csv.gz> <exotics.csv.gz>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from walkforward import net_refund

CAP = 100_000
GRID = np.arange(10_000, CAP + 1, 10_000)
# 상한 우회(여러 장·여러 계정으로 한 경주에 10만 원 넘게 사는 경우) 시뮬레이션용 상한들. None은 무제한.
BYPASS_CAPS = (100_000, 300_000, 1_000_000, 3_000_000, None)


def grid(cap):
    top = cap or 10_000_000
    return np.unique(np.r_[np.arange(10_000, min(top, 100_000) + 1, 10_000),
                           np.geomspace(100_000, top, 25).round(-4)]) if top > 100_000 else np.arange(10_000, top + 1, 10_000)


def load(run, features, exotics, select=True):
    p = pd.read_csv(run / "test_probabilities.csv.gz")
    f = pd.read_csv(features, usecols=["date", "race", "gate", "win_odds", "official_win_dividend"], low_memory=False)
    p = p.merge(f, on=["date", "race", "gate"])
    ex = pd.read_csv(exotics)
    pool = ex[(ex["kind"] == "pool") & (ex["combo"] == "win")]
    pool = pool.set_index(pool["track"] + "_" + pool["date"].str.replace("-", "") + "_" + pool["race_no"].astype(str))["value"]
    key = p["race"].str.rsplit("_", n=1).str[0] + "_" + p["race"].str.rsplit("_", n=1).str[1].astype(int).astype(str)
    p["W"] = key.map(pool).to_numpy()
    p = p.dropna(subset=["W", "win_odds"])
    p["H"] = p["W"] * .8 / p["win_odds"]
    rules = pd.read_csv(run / "rules.csv")
    rules = rules[(rules["kind"] == "win") & rules["bet"]].set_index("year")[["edge", "cap"]]
    p = p.join(rules, on="year", how="inner")
    if not select:  # 호출하는 쪽이 결정 시점 배당으로 거른다(마감 전 시나리오에서 확정 배당을 쓰면 미래 정보)
        return p
    p["ev"] = p["p"] * net_refund(1000, p["win_odds"].to_numpy()) / 1000 - 1
    return p[(p["ev"] > p["edge"]) & (p["win_odds"] <= p["cap"])].copy()


def settle(c, stake):
    """c: 고른 표, stake: 표별 금액. 같은 경주 내 내 돈 합으로 배당을 낮춰 정산한다."""
    c = c.assign(b=stake)
    c = c[c["b"] > 0]
    total = c.groupby("race")["b"].transform("sum")
    pay_odds = np.where(c["won"] == 1, c["official_win_dividend"].fillna(c["win_odds"]), c["win_odds"])
    held = c["W"] * .8 / pay_odds
    odds = np.maximum((c["W"] + total) * .8 / (held + c["b"]), 1)
    refund = np.where(c["won"] == 1, net_refund(c["b"].to_numpy(), odds), 0)
    return c.assign(net=refund - c["b"])


def optimal(c, lam, cap=CAP):
    """λ로 줄인 기대이익 λ·p·환급(b) − b가 최대인 b(상한 cap). 이익이 없으면 0."""
    best = np.zeros(len(c))
    gain = np.zeros(len(c))
    for b in grid(cap):
        odds = np.maximum((c["W"] + b) * .8 / (c["H"] + b), 1)
        e = (1 + lam * (c["p"] * net_refund(b, odds.to_numpy()) / b - 1)) * b - b
        better = e > gain
        best[better], gain[better] = b, e[better]
    return best


def summary(name, t):
    out = dict(rule=name, bets=len(t), staked=t["b"].sum())
    for lo, hi in ((2007, 2016), (2017, 2026), (2025, 2025)):
        s = t[t["year"].between(lo, hi)]
        out[f"roi_{lo}_{hi % 100:02d}"] = s["net"].sum() / s["b"].sum() if len(s) else np.nan
        out[f"profit_per_year_{lo}_{hi % 100:02d}"] = s["net"].sum() / (hi - lo + 1)
    return out


def main(run, features, exotics):
    c = load(run, features, exotics)
    top1 = c.sort_values("ev", ascending=False).drop_duplicates("race")
    rows = [summary("flat_1000_top1", settle(top1, 1000))]
    for b in (50_000, 100_000):
        rows.append(summary(f"flat_{b // 1000}k_top1", settle(top1, b)))
        rows.append(summary(f"flat_{b // 1000}k_multi", settle(c, b)))
    # λ는 2007~16에서 고르고 그대로 2017~26에 쓴다.
    pick = {}
    for kind, d in (("top1", top1), ("multi", c)):
        trials = {lam: settle(d, optimal(d, lam)) for lam in (.25, .5, .75, 1.0)}
        early = {lam: t[t["year"] <= 2016]["net"].sum() for lam, t in trials.items()}
        lam = max(early, key=early.get)
        pick[kind] = lam
        rows.append(summary(f"opt_{kind}_lambda{lam}", trials[lam]))
    # 상한 우회 설계: 같은 λ 선택 절차를 상한별로 반복한다(여러 마리).
    for cap in BYPASS_CAPS:
        trials = {lam: settle(c, optimal(c, lam, cap)) for lam in (.25, .5, .75, 1.0)}
        early = {lam: t[t["year"] <= 2016]["net"].sum() for lam, t in trials.items()}
        lam = max(early, key=early.get)
        t = trials[lam]
        row = summary(f"bypass_cap_{'none' if cap is None else cap // 10_000}만_lambda{lam}", t)
        late = t[t["year"] >= 2017]
        row["max_stake"] = t["b"].max()
        row["median_stake_17_26"] = late["b"].median()
        row["tickets_10만_17_26"] = int(np.ceil(late["b"] / CAP).sum())
        rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(run / "stake_opt.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
