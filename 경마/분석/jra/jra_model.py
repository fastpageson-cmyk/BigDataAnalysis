"""한국 앙상블 모델 구조를 일본 JRA 1년치에 적용한다.

일본 자료에는 한국 성적표 기반 폼 피처가 없으므로, 옮길 수 있는 부분(교차 풀·시장 피처와 모델 구조)만 쓴다.
피처: 시장 로그 확률, 馬連 2착 안 확률과 그 차이, 馬連 우승 몫, 두 풀의 인기 순위 차, 단승 매출 로그,
     출주 두수, 거리, 잔디/더트, 경주번호.
모델: LightGBM + XGBoost + 조건부 로짓 점수를 표준화해 평균(앙상블), 이어서 시장과 결합(경주 내 소프트맥스).
기간: 학습 2025-11~2026-03, 결합·규칙 선택 2026-04~05, 시험 2026-06~11. 시점별(확정, 5분 전, 10분 전) 가격으로
     각각 학습·결정하고 공식 환급(세금 없음)으로 정산한다. 장당 1, 경주당 1마리.
사용: python jra_model.py <데이터/jra> <results 폴더(snapshots.pkl)>
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from compare_models import Races, conditional_logit  # noqa: E402
from jra_study import week_ci  # noqa: E402

EDGES = (0, .05, .10, .20, .30)
CAPS = (10, 20, 50, np.inf)
FIT_END, SELECT_END = "2026-04-01", "2026-06-01"


def features(d, races):
    d = d.merge(races, on="race_key", how="left").sort_values(["key", "umaban"]).reset_index(drop=True)
    g = d.groupby("key")
    d["log_market"] = np.log(d["market"])
    d["log_top2"] = np.log(d["top2"].clip(1e-4))
    d["top2_vs_win"] = d["log_top2"] - d["log_market"]
    d["log_qwin"] = np.log(d["quinella_win"].clip(1e-4))
    d["rank_gap"] = g["market"].rank(ascending=False) - g["top2"].rank(ascending=False)
    d["log_pool"] = np.log(d["win_pool"].clip(lower=1))
    d["field"] = g["umaban"].transform("size")
    d["turf"] = d["track_code"].astype(str).str[:1].eq("1").astype(float)
    d["race_no"] = d["race_key"].str[-2:].astype(int)
    cols = ["log_market", "log_top2", "top2_vs_win", "log_qwin", "rank_gap", "log_pool", "field", "distance", "turf", "race_no"]
    return d, cols


def fit_scores(x, train):
    y = train["won"].to_numpy().astype(int)
    r = Races(train.assign(race=train["key"]))
    gb = lgb.LGBMClassifier(n_estimators=240, learning_rate=.04, num_leaves=15, min_child_samples=130, reg_lambda=5,
                            verbosity=-1, random_state=1).fit(x, y)
    xg = XGBClassifier(n_estimators=260, max_depth=5, learning_rate=.04, min_child_weight=12, reg_lambda=8,
                       subsample=.85, colsample_bytree=.85, random_state=1).fit(x, y)
    cl = conditional_logit(x, y, r)
    logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
    parts = [lambda z: logit(gb.predict_proba(z)[:, 1]), lambda z: logit(xg.predict_proba(z)[:, 1]), lambda z: cl(z, None)]
    sds = [np.std(f(x)) + 1e-9 for f in parts]
    return lambda z: np.mean([f(z) / s for f, s in zip(parts, sds)], axis=0)


def blend(score, d):
    r = Races(d.assign(race=d["key"]))
    won = d["won"].to_numpy()

    def loss(w):
        return -np.mean(np.log(np.clip(r.prob(w[0] * r.market + w[1] * score)[won], 1e-20, 1)))
    w = minimize(loss, [1, .5], bounds=[(.15, 2.5), (0, 2.5)], method="L-BFGS-B").x
    return lambda s, dd: Races(dd.assign(race=dd["key"])).prob(w[0] * np.log(dd["market"].to_numpy()) + w[1] * s)


def bets(d, edge, cap):
    t = d[(d["ev"] > edge) & (d["win_odds"] <= cap)]
    return t.sort_values("ev", ascending=False).drop_duplicates("race_key")


def main(src, res):
    win = pd.read_pickle(res / "snapshots.pkl")
    races = pd.read_csv(src / "jra_races.csv", dtype={"race_key": str, "track_code": str})[["race_key", "distance", "track_code"]]
    rows = []
    for when in ("final", "T-5", "T-10"):
        d, cols = features(win[win["when"] == when], races)
        d = d.dropna(subset=cols)
        d = d[d.groupby("key")["won"].transform("sum") == 1]
        part = {"fit": d[d["date"] < FIT_END], "sel": d[(d["date"] >= FIT_END) & (d["date"] < SELECT_END)],
                "test": d[d["date"] >= SELECT_END]}
        score = fit_scores(part["fit"][cols].to_numpy(), part["fit"])
        mix = blend(score(part["sel"][cols].to_numpy()), part["sel"])
        for k in ("sel", "test"):
            p = part[k]
            p["p"] = mix(score(p[cols].to_numpy()), p)
            p["ev"] = p["p"] * p["win_odds"] - 1
            part[k] = p
        grid = [(bets(part["sel"], e, c)["paid"].sum() / max(len(bets(part["sel"], e, c)), 1) - 1, e, c)
                for e in EDGES for c in CAPS if len(bets(part["sel"], e, c)) >= 30]
        sel_roi, edge, cap = max(grid) if grid else (np.nan, np.inf, 0)
        te = part["test"]
        t = bets(te, edge, cap) if sel_roi > 0 else te.iloc[:0]
        lo, hi = week_ci(t)
        w = te[te["won"]]
        rows.append(dict(when=when, test_races=te["key"].nunique(), gain=(np.log(w["p"]) - np.log(w["market"])).mean(),
                         select_roi=sel_roi, edge=edge, cap=cap, bets=len(t), hits=int(t["won"].sum()),
                         roi=t["paid"].sum() / len(t) - 1 if len(t) else np.nan, ci_low=lo, ci_high=hi,
                         expected_hits=t["p"].sum()))
    r = pd.DataFrame(rows)
    r.to_csv(res / "ensemble_model.csv", index=False)
    print(r.round(4).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
