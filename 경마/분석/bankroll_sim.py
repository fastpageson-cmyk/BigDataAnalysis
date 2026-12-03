"""초기 자금·구매 상한·분배 방식별 자금 시뮬레이션 (단승, 걷기식 결과 재사용).

입력: 걷기식 결과 폴더(test_probabilities.csv.gz: 결정 시점 시장 확률 market·모델 확률 p, rules.csv: 해마다 고른
문턱·배당 상한). 결정 배당 = 1 / (market × 확정 배당 역수 합). 확정배당 실행이면 확정 배당과 같고, 마감 전 시나리오
실행이면 시뮬레이션된 마감 전 배당이다. 정산은 공식 환급 배당에 내 돈의 가격 영향과 세금을 적용한다.

분배 방식 (경주마다, 해마다 고른 문턱을 넘는 말이 후보)
  top1   : 기대수익 1위 1마리에 기대이익 최대 금액(λ = 0.25)
  multi  : 후보 전부에 각자 기대이익 최대 금액
  kelly  : 다마리 켈리 포트폴리오(Smoczynski–Tomkins). 경주 결과 전체를 놓고 로그 자산 기대값을 최대화하는
           배분을 구한 뒤 ¼만 건다. 한 말이 지면 다른 말이 메우도록 여러 마리에 나눠 사는 방식이다.
  dutch  : 후보 말들에 1/배당 비례로 나눠 누가 이기든 같은 환급이 되게 한다(손실 확률 최소화). 총액은 자금의 1%.
공통 한도: 경주당 자금의 1%, 같은 경주 구매액 합계 상한 cap(10만 원 또는 무제한), 그리고 말마다 가격 영향을 넣은
기대이익 최대 금액(b_opt)을 넘지 않는다(켈리·더칭도 포함, 큰 자금에서 풀을 망가뜨리지 않게).
사용: python bankroll_sim.py <결과 폴더> <features.csv.gz> <exotics.csv.gz> <출력 csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stake_opt import load, optimal
from walkforward import net_refund

STARTS = (1_000_000, 5_000_000, 20_000_000, 100_000_000)
CAPS = (100_000, None)
PERIODS = ((2025, 2025), (2017, 2026), (2007, 2016))
RACE_SHARE = .01  # 적중률 15~20%의 장외마 위주라 3%면 낙폭이 90%를 넘는다


def candidates(run, features, exotics):
    c = load(run, features, exotics, select=False)
    f = pd.read_csv(features, usecols=["date", "race", "gate", "win_odds"], low_memory=False)
    over = (1 / f["win_odds"]).groupby(f["race"]).sum()
    c["odds_dec"] = 1 / (c["market"] * c["race"].map(over))
    c["ev"] = c["p"] * net_refund(1000, c["odds_dec"].to_numpy()) / 1000 - 1
    c = c[(c["ev"] > c["edge"]) & (c["odds_dec"] <= c["cap"])].copy()
    c["H_dec"] = c["W"] * .8 / c["odds_dec"]
    c["b_opt"] = optimal(c.assign(win_odds=c["odds_dec"], H=c["H_dec"]), .25, None)
    return c.sort_values(["date", "race"])


def kelly(p, o):
    """다마리 켈리(세금·가격 영향 무시): p·o 큰 순으로 넣으며 R = (1 − Σp)/(1 − Σ1/o)보다 p·o가 크면 포함."""
    order = np.argsort(-p * o)
    chosen, sp, so = [], 0., 0.
    for i in order:
        r = (1 - sp) / (1 - so) if so < 1 else np.inf
        if p[i] * o[i] <= r:
            break
        chosen.append(i)
        sp, so = sp + p[i], so + 1 / o[i]
    f = np.zeros(len(p))
    if chosen:
        r = (1 - sp) / (1 - so)
        f[chosen] = np.maximum(p[chosen] - r / o[chosen], 0)
    return f


def stakes(g, how, bank, cap):
    p, o = g["p"].to_numpy(), g["odds_dec"].to_numpy()
    if how == "top1":
        b = np.where(np.arange(len(g)) == np.argmax(g["ev"].to_numpy()), g["b_opt"].to_numpy(), 0)
    elif how == "multi":
        b = g["b_opt"].to_numpy().copy()
    elif how == "kelly":
        b = .25 * kelly(p, o) * bank
    else:
        b = (1 / o) / (1 / o).sum() * RACE_SHARE * bank
    b = np.minimum(b, g["b_opt"].to_numpy())
    race_limit = RACE_SHARE * bank
    if cap is not None:
        race_limit = min(race_limit, cap)
    total = b.sum()
    if total > race_limit:
        b = b * race_limit / total
    return np.floor(b / 100) * 100  # 100원 단위


def run(c, how, start, cap, lo, hi, ledger=None):
    c = c[c["year"].between(lo, hi)]
    bank, peak, worst_dd, staked, n, hits = start, start, 0., 0., 0, 0
    year_start, year_ret = {}, {}
    for (date, race), g in c.groupby(["date", "race"], sort=False):
        y = int(date[:4])
        year_start.setdefault(y, bank)
        b = stakes(g, how, bank, cap)
        if b.sum() < 100:
            continue
        mine = b.sum()
        won = g["won"].to_numpy() == 1
        pay = np.where(won, g["official_win_dividend"].fillna(g["win_odds"]), g["win_odds"]).astype(float)
        held = g["W"].to_numpy() * .8 / pay
        odds = np.maximum((g["W"].to_numpy() + mine) * .8 / (held + b), 1)
        refund = np.where(won & (b > 0), net_refund(np.maximum(b, 1), odds), 0).sum()
        if ledger is not None:
            ledger.append((date, mine, refund - mine))
        bank += refund - mine
        staked, n, hits = staked + mine, n + int((b > 0).sum()), hits + int((won & (b > 0)).any())
        peak = max(peak, bank)
        worst_dd = max(worst_dd, 1 - bank / peak)
        year_ret[y] = bank / year_start[y] - 1
    years = hi - lo + 1
    return dict(method=how, start=start, cap="10만" if cap else "무제한", period=f"{lo}-{hi}", end=round(bank),
                profit=round(bank - start), cagr=(bank / start) ** (1 / years) - 1 if bank > 0 else -1,
                tickets=n, races_hit=hits, staked=round(staked), roi=(bank - start) / staked if staked else np.nan,
                max_drawdown=worst_dd, worst_year=min(year_ret.values()) if year_ret else np.nan,
                losing_years=sum(v < 0 for v in year_ret.values()))


def main(run_dir, features, exotics, out):
    c = candidates(Path(run_dir), features, exotics)
    rows = [run(c, how, s, cap, lo, hi) for lo, hi in PERIODS for cap in CAPS for s in STARTS
            for how in ("top1", "multi", "kelly", "dutch")]
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    for col in ("end", "roi", "max_drawdown", "worst_year"):
        print(col)
        print(r.pivot_table(index=["period", "cap", "start"], columns="method", values=col).round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:5])
