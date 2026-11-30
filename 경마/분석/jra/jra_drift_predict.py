"""마감 5분 전 정보로 확정 단승 확률의 막판 변동을 얼마나 맞히나 (일본 JRA, 2025-11~2026-11).

목표 y = log(확정 시장 확률) - log(5분 전 시장 확률). 입력은 5분 전까지 알 수 있는 값만 쓴다.
2026-06 이전 경주로 학습, 이후 경주로 평가한다(§26 전략 시험과 같은 분할).
실용 지표: 5분 전 확률 → 확정 확률 사이 우승마 로그 손실 차이 중 예측이 몇 %를 메우나.
사용: python jra_drift_predict.py <results 폴더(snapshots.pkl 있음)>
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

SPLIT = "2026-06-01"
COLS = ["market", "top2", "quinella_win", "win_pool", "place_pool", "place_min", "place_max", "win_rank"]


def table(snap):
    s = snap[snap["when"].isin(["T-10", "T-5", "final"])]
    wide = s.pivot_table(index=["race_key", "umaban"], columns="when", values=COLS, aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    meta = s[s["when"] == "T-5"].groupby(["race_key", "umaban"])[["n_run", "won", "date"]].first()
    d = wide.join(meta, how="inner").reset_index()
    d = d.dropna(subset=["market_T-5", "market_final", "market_T-10"])
    d = d[(d["market_T-5"] > 0) & (d["market_final"] > 0)]
    lm5 = np.log(d["market_T-5"])
    d["y"] = np.log(d["market_final"]) - lm5
    x = pd.DataFrame({
        "log_m5": lm5,
        "rank5": d["win_rank_T-5"],
        "n_run": d["n_run"],
        "rel_rank": d["win_rank_T-5"] / d["n_run"],
        "mom_10_5": lm5 - np.log(d["market_T-10"]),
        "log_pool5": np.log1p(d["win_pool_T-5"]),
        "pool_growth": np.log1p(d["win_pool_T-5"]) - np.log1p(d["win_pool_T-10"]),
        "place_vs_win": np.log1p(d["place_pool_T-5"]) - np.log1p(d["win_pool_T-5"]),
        "q_win_vs_win": np.log(d["quinella_win_T-5"].clip(1e-4)) - lm5,
        "q_top2": np.log(d["top2_T-5"].clip(1e-4)),
        "q_top2_vs_win": np.log(d["top2_T-5"].clip(1e-4)) - lm5,
        "place_mid": np.log((d["place_min_T-5"] + d["place_max_T-5"]) / 2),
        "place_vs_winodds": np.log((d["place_min_T-5"] + d["place_max_T-5"]) / 2) + lm5,
        "track": d["race_key"].str[8:10].astype(int),
        "race_no": d["race_key"].str[14:16].astype(int),
    })
    return d, x.replace([np.inf, -np.inf], np.nan)


def renorm(p, key):
    return p / p.groupby(key).transform("sum")


def winner_ll(p, d):
    won = d["won"].astype(bool).to_numpy()
    multi = d.loc[won, "race_key"].duplicated(keep=False).to_numpy()   # 동착 경주 제외
    return -np.log(p[won][~multi].clip(1e-9)).mean()


def report(name, pred, d, x, rows, split_name):
    y = d["y"].to_numpy()
    resid = y - pred
    big = np.abs(y) > 0.10
    p5 = d["market_T-5"].to_numpy()
    phat = renorm(pd.Series(p5 * np.exp(pred), index=d.index), d["race_key"]).to_numpy()
    ll5, llhat, llf = winner_ll(p5, d), winner_ll(phat, d), winner_ll(d["market_final"].to_numpy(), d)
    rows.append(dict(split=split_name, model=name, runners=len(y), races=d["race_key"].nunique(),
                     r2=1 - resid.var() / y.var(), corr=np.corrcoef(pred, y)[0, 1] if pred.std() > 0 else 0.0,
                     sign_acc_big=(np.sign(pred[big]) == np.sign(y[big])).mean() if pred.std() > 0 else np.nan,
                     mae=np.abs(resid).mean(), ll_T5=ll5, ll_pred=llhat, ll_final=llf,
                     gap_closed=(ll5 - llhat) / (ll5 - llf)))


def main(res):
    d, x = table(pd.read_pickle(res / "snapshots.pkl"))
    train = (d["date"] < SPLIT).to_numpy()
    test = ~train
    rows = []
    for part, mask in (("test", test),):
        dt, xt = d[mask], x[mask]
        report("zero (변동 없음)", np.zeros(mask.sum()), dt, xt, rows, part)
        # 평균 회귀만: 5분 전 확률 수준별 평균 변동
        bins = pd.qcut(x.loc[train, "log_m5"], 20, retbins=True, duplicates="drop")[1]
        mean_by = d.loc[train].groupby(pd.cut(x.loc[train, "log_m5"], bins, include_lowest=True), observed=True)["y"].mean()
        lvl = pd.cut(xt["log_m5"].clip(bins[0], bins[-1]), bins, include_lowest=True).map(mean_by).astype(float).fillna(0).to_numpy()
        report("확률 수준별 평균", lvl, dt, xt, rows, part)
        feats = [c for c in x.columns if c != "track"]
        xl = x[feats].fillna(x.loc[train, feats].median())
        beta, *_ = np.linalg.lstsq(np.c_[np.ones(train.sum()), xl[train]], d.loc[train, "y"], rcond=None)
        report("선형 회귀", np.c_[np.ones(mask.sum()), xl[mask]] @ beta, dt, xt, rows, part)
        fit = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=200,
                                subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=5,
                                verbosity=-1, random_state=7)
        fit.fit(x[train], d.loc[train, "y"], categorical_feature=["track"])
        gb = fit.predict(x[mask])
        report("LightGBM", gb, dt, xt, rows, part)
    out = pd.DataFrame(rows)
    out.to_csv(res / "drift_predict.csv", index=False)
    imp = pd.Series(fit.booster_.feature_importance("gain"), index=x.columns).sort_values(ascending=False)
    (imp / imp.sum()).rename("gain_share").to_csv(res / "drift_predict_importance.csv")
    # 풀 크기 3분위별 LightGBM 설명력
    dt = d[test].assign(pred=gb)
    dt["pool_q"] = pd.qcut(np.log1p(dt["win_pool_T-5"]), 3, labels=["작은 풀", "중간", "큰 풀"])
    by = dt.groupby("pool_q", observed=True).apply(
        lambda g: pd.Series(dict(runners=len(g), med_abs_move=g["y"].abs().median(),
                                 r2=1 - (g["y"] - g["pred"]).var() / g["y"].var(),
                                 corr=np.corrcoef(g["pred"], g["y"])[0, 1])), include_groups=False)
    by.to_csv(res / "drift_predict_by_pool.csv")
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    print(by.round(4).to_string())
    print((imp / imp.sum()).round(3).head(8).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
