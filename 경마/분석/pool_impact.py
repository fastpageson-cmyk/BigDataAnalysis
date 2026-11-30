"""한국 단승 풀이 작아서 내 돈이 배당을 낮추는 효과를 넣은 베팅 크기별 수익 (걷기식 장부 재정산).

말 i에 걸린 돈 H_i = 총 단승 매출 W × 0.8 / 확정 배당. 내가 b원을 더 걸면 배당 = (W + b) × 0.8 / (H_i + b).
같은 표를 그대로 사되 장당 b원으로 정산하고, 환급 세금은 walkforward.net_refund를 그대로 쓴다.
사용: python pool_impact.py <exotics.csv.gz> <ledger.csv.gz> [...]
"""
import sys

import numpy as np
import pandas as pd

from walkforward import net_refund

STAKES = (1_000, 10_000, 50_000, 100_000, 300_000, 1_000_000)


def main(exotics, ledgers):
    ex = pd.read_csv(exotics)
    pool = ex[(ex["kind"] == "pool") & (ex["combo"] == "win")].copy()
    pool = pool.set_index(pool["track"] + "_" + pool["date"].str.replace("-", "") + "_" + pool["race_no"].astype(str))["value"]
    for path in ledgers:
        l = pd.read_csv(path)
        # 제주 경주 id는 번호 앞에 0이 붙어 있어 번호를 정수로 맞춘다
        key = l["race"].str.rsplit("_", n=1).str[0] + "_" + l["race"].str.rsplit("_", n=1).str[1].astype(int).astype(str)
        print("pool matched", key.isin(pool.index).mean())
        l, key = l[key.isin(pool.index)].reset_index(drop=True), key[key.isin(pool.index)].reset_index(drop=True)
        w = key.map(pool).to_numpy()
        won = l["dividend"].to_numpy() > 0
        rows = []
        for b in STAKES:
            final = l["dividend"].where(won, l["odds"]).to_numpy()  # 맞힌 표는 실제 환급 배당
            held = w * .8 / final
            odds = np.maximum((w + b) * .8 / (held + b), 1)
            refund = np.where(won, net_refund(b, odds), 0)
            per_year = l.assign(net=refund - b).groupby("year")["net"].sum()
            rows.append(dict(stake=b, bets=len(l), roi=(refund.sum() - b * len(l)) / (b * len(l)),
                             roi_17_26=(refund[l["year"] >= 2017].sum() - b * (l["year"] >= 2017).sum()) / (b * (l["year"] >= 2017).sum()),
                             odds_cut_median=np.median(1 - odds / final),
                             net_per_year_17_26=per_year[per_year.index >= 2017].mean()))
        print(path, f"(win pool median {np.nanmedian(w):,.0f})")
        print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
