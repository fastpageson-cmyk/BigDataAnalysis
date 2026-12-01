"""앙상블 4(본 모델)를 그라운드 제로와 같은 테스트 경주에서 평가한다.

앙상블 4 = LightGBM + XGBoost + 경주 단위 부스팅 + 조건부 로짓, 해마다 그 전 자료로만 다시 학습
(분석/walkforward.py --model ensemble:lightgbm_base+xgboost+raceboost+clogit --cross-pool-plus --track-bias).
확률은 그 실행이 저장한 분석/features_search/model_ens4/test_probabilities.csv.gz를 쓴다.
실행: .venv/bin/python 최종발표/02_앙상블4_평가.py   (팀플/경마 폴더에서, 01_분석.py 다음)
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "분석"))
from walkforward import net_refund  # noqa: E402

OUT = Path(__file__).resolve().parent / "결과"
rng = np.random.default_rng(20261201)

gz = pd.read_csv(OUT / "테스트_예측.csv.gz")
e4 = pd.read_csv(ROOT / "분석/features_search/model_ens4/test_probabilities.csv.gz")
e4 = e4[e4["date"].ge("2023-01-01")][["race", "gate", "p"]].rename(columns={"p": "p_e4"})
d = gz.merge(e4, on=["race", "gate"])
assert d["race"].nunique() == gz["race"].nunique() and len(d) == len(gz), "테스트 경주가 서로 다름"
d["year"] = d["date"].str[:4].astype(int)
rules = pd.read_csv(ROOT / "분석/features_search/model_ens4/by_year.csv").set_index("year")
w = d[d["won"].eq(1)]
days = w["date"].unique()


def ll(col):
    return -np.log(w[col])


def day_boot(values, by):
    g = pd.DataFrame({"v": values, "d": by}).groupby("d")["v"].agg(["sum", "size"])
    out = []
    for _ in range(2000):
        s = g.loc[rng.choice(g.index, g.index.size)].sum()
        out.append(s["sum"] / s["size"])
    return np.percentile(out, [2.5, 97.5])


# 1. 정확도: 기준선 대비
rows = []
for name, col in {"B0 단승 시장(기준선)": "p_b0", "그라운드 제로 M2(단순 모델, 하한)": "p_m2",
                  "앙상블 4(본 모델)": "p_e4"}.items():
    diff = ll(col) - ll("p_b0")
    lo, hi = day_boot(diff.to_numpy(), w["date"].to_numpy())
    top = d.loc[d.groupby("race")[col].idxmax()]
    rows.append({"모델": name, "로그손실": ll(col).mean(), "기준선 대비": diff.mean(),
                 "차이 95% 하한": lo, "차이 95% 상한": hi, "1위 적중률": top["won"].mean()})
acc = pd.DataFrame(rows)
acc.round(5).to_csv(OUT / "e4_정확도.csv", index=False, encoding="utf-8-sig")


# 2. 수익: 모델 × 규칙, 그리고 막판 배당 하락 민감도
def tickets(col, rule):
    c = d.assign(ev=d[col] * d["win_odds"] - 1)
    if rule == "이전 규칙(해마다 고른 문턱·상한)":
        c = c.assign(edge=c["year"].map(rules["edge"]), cap=c["year"].map(rules["cap"]))
        c = c[c["win_odds"].le(c["cap"])]
    else:
        c = c.assign(edge=0.0)
    c = c.loc[c.groupby("race")["ev"].idxmax()]
    return c[c["ev"] > c["edge"]]


rows = []
for col, name in (("p_m2", "그라운드 제로 M2"), ("p_e4", "앙상블 4")):
    for rule in ("단순 규칙(문턱 0, 상한 없음)", "이전 규칙(해마다 고른 문턱·상한)"):
        t = tickets(col, rule)
        for shrink in (0, .05, .10, .20):
            paid = np.where(t["won"].eq(1), net_refund(1000, t["win_odds"] * (1 - shrink)), 0)
            lo, hi = day_boot(paid / 1000 - 1, t["date"].to_numpy())
            rows.append({"모델": name, "규칙": rule, "배당 하락 가정": shrink, "장수": len(t),
                         "적중": int(t["won"].sum()), "수익률": paid.sum() / (1000 * len(t)) - 1,
                         "95% 하한": lo, "95% 상한": hi, "산 말 배당 중앙": t["win_odds"].median()})
roi = pd.DataFrame(rows)
roi.round(4).to_csv(OUT / "e4_수익과_민감도.csv", index=False, encoding="utf-8-sig")

with open(OUT / "e4_요약.txt", "w") as f:
    f.write(f"테스트 {d['race'].nunique():,}경주 (2023-01-01~2026-11-22)\n\n정확도\n")
    f.write(acc.round(4).to_string(index=False) + "\n\n수익\n" + roi.round(4).to_string(index=False) + "\n")
print((OUT / "e4_요약.txt").read_text())
