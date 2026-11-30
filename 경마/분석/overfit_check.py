"""앙상블 4의 과적합 점검 (그라운드 제로 걷기식 결과만 사용).

(1) 모델 고르기를 발견 기간(2007~16) 확률 개선으로만 했을 때 무엇이 뽑히고, 확인 기간(2017~26)에 어떤가
(2) 연도별 확률 개선: 앙상블 4가 현행 LightGBM보다 나은 해의 수와 쌍체 t값
(3) 실제로 산 말의 예상 적중(Σp)과 실제 적중: 확률이 과대평가되면 과적합 신호
(4) 후보 여러 개를 시험한 효과: 주별 손익을 0 평균으로 맞춘 뒤 블록 재표집으로 "후보 중 최고 수익률"의
    분포를 만들어, 실제 최고 수익률이 우연으로 나올 확률(White reality check)을 본다.
사용: python overfit_check.py <features_search 폴더>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATES = ["model_lightgbm", "model_raceboost", "model_xgboost", "model_catboost", "model_lambdarank",
              "model_clogit", "model_ens3", "model_ens4", "window_40", "window_100", "window_150", "window_200"]


def gain(q, lo, hi):
    q = q[q["year"].between(lo, hi)]
    return (q["gain_mean"] * q["races"]).sum() / q["races"].sum()


def main(root):
    root = Path(root)
    q = {c: pd.read_csv(root / c / "quality.csv") for c in CANDIDATES}
    l = {c: pd.read_csv(root / c / "ledger.csv.gz") for c in CANDIDATES}
    t = pd.DataFrame({c: dict(gain_07_16=gain(q[c], 2007, 2016), gain_17_26=gain(q[c], 2017, 2026),
                              roi_07_16=l[c].query("year <= 2016")["net"].sum() / (1000 * (l[c]["year"] <= 2016).sum()),
                              roi_17_26=l[c].query("year >= 2017")["net"].sum() / (1000 * (l[c]["year"] >= 2017).sum()),
                              bets=len(l[c]), expected_hits=l[c]["p"].sum(), actual_hits=int((l[c]["dividend"] > 0).sum()))
                      for c in CANDIDATES}).T
    t["hits_ratio"] = t["actual_hits"] / t["expected_hits"]
    print(t.round(4).to_string())
    pick = t["gain_07_16"].astype(float).idxmax()
    print(f"\n(1) 발견 기간 확률 개선 1위: {pick} → 확인 기간 개선 순위 "
          f"{int(t['gain_17_26'].astype(float).rank(ascending=False)[pick])}/{len(t)}")

    a = q["model_ens4"].set_index("year")["gain_mean"]
    b = q["model_lightgbm"].set_index("year")["gain_mean"]
    d = (a - b).dropna()
    print(f"(2) 앙상블4 - LightGBM 연도별 확률 개선 차: {int((d > 0).sum())}/{len(d)}년 우위, "
          f"평균 {d.mean():.4f}, t = {d.mean() / d.std() * np.sqrt(len(d)):.2f}")

    weeks = pd.concat({c: l[c].assign(w=pd.to_datetime(l[c]["date"]).dt.to_period("W")).groupby("w")
                       .agg(net=("net", "sum"), n=("net", "size")) for c in CANDIDATES}, axis=1).fillna(0)
    nets = np.stack([weeks[(c, "net")].to_numpy() for c in CANDIDATES], 1)
    ns = np.stack([weeks[(c, "n")].to_numpy() for c in CANDIDATES], 1)
    roi = nets.sum(0) / (1000 * ns.sum(0))
    centred = nets - ns * 1000 * roi  # 각 후보의 평균 수익률을 0으로 만든 주별 손익
    rng = np.random.default_rng(20261130)
    block, reps, m = 4, 2000, len(nets)
    best = np.empty(reps)
    for r in range(reps):
        starts = rng.integers(0, m - block, m // block + 1)
        idx = (starts[:, None] + np.arange(block)).ravel()[:m]
        best[r] = (centred[idx].sum(0) / (1000 * ns[idx].sum(0))).max()
    print(f"(4) 후보 {len(CANDIDATES)}개 중 최고 수익률 {roi.max():+.3f} ({CANDIDATES[roi.argmax()]}); "
          f"우연으로 그 이상 나올 확률 p = {(best >= roi.max()).mean():.4f}; "
          f"앙상블4 {roi[CANDIDATES.index('model_ens4')]:+.3f}의 p = {(best >= roi[CANDIDATES.index('model_ens4')]).mean():.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
