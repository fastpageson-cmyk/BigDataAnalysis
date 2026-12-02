"""경주 단위 단승·복승 정확도 차, 조건별 분석, 학습 시작 연도 실험. 01_분석.py 정제를 그대로 따른다."""
from pathlib import Path
import sys, json
import lightgbm as lgb, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT / "분석"))
from rank_form import CATEGORICAL, FEATURES
from walkforward import net_refund, quinella_top2
OUT = Path(sys.argv[1]); OUT.mkdir(exist_ok=True)
SEED = 20261201
d = pd.read_csv(ROOT / "데이터/features_2003_2026.csv.gz", low_memory=False)
d = d[d["track"].ne("영천")]
d = d[~d["date"].between("2020-02-23", "2021-10-31")]
ex = pd.read_csv(ROOT / "데이터/exotics_2003_2026.csv.gz")
d["race_no"] = d["race"].str.rsplit("_", n=1).str[1].astype(int)
ex = ex.merge(d[["race", "date", "track", "race_no"]].drop_duplicates(), on=["date", "track", "race_no"])
pools = ex[ex["kind"].eq("pool")].pivot_table(index="race", columns="combo", values="value")
d = d[d["race"].map(pools["win"]).ge(10_000_000)]
d = d[d.groupby("race")["won"].transform("sum").eq(1)]
ok = (d["win_odds"].ge(1) & np.isfinite(d["win_odds"])).groupby(d["race"]).transform("all"); d = d[ok]
top2 = quinella_top2(ex[ex["kind"].eq("quinella_odds")][["race", "combo", "value"]])
d["top2"] = top2.reindex(pd.MultiIndex.from_frame(d[["race", "gate"]])).to_numpy()
d = d[d.groupby("race")["top2"].transform(lambda x: x.notna().all() and (x > 0).all())]
d = d[d["date"].ge("2007-01-01")].sort_values(["race", "gate"]).copy()
print("races", d.race.nunique())
d["year"] = d["date"].str[:4].astype(int)
rn = lambda x: x / x.groupby(d.loc[x.index, "race"]).transform("sum")
d["p_b0"] = rn(1 / d["win_odds"])
trw = d["date"].between("2007-01-01", "2019-12-31") & d["won"].eq(1)
k = minimize_scalar(lambda k: -np.log(rn(d["top2"] ** k)[trw]).mean(), bounds=(.5, 4), method="bounded").x
d["p_b1"] = rn(d["top2"] ** k); print("k", round(k, 3))

# ---------- 경주 단위 표 ----------
w = d[d["won"].eq(1)].copy()
w["gap"] = np.log(w["p_b1"]) - np.log(w["p_b0"])        # 양수 = 복승이 우승마에 확률을 더 줌
w["ratio"] = w["p_b1"] / w["p_b0"]
w["dt"] = pd.to_datetime(w["date"]); w["month"] = w["dt"].dt.month; w["ym"] = w["dt"].dt.to_period("M").astype(str)
w["wd"] = w["dt"].dt.dayofweek  # 0=월
w["holiday_proxy"] = w["wd"].le(3)  # 월~목 경주일 = 대부분 공휴일 개최
w["pool_win"] = w["race"].map(pools["win"]); w["qratio"] = w["race"].map(pools["quinella"] / pools["win"])
w["field"] = w["race"].map(d.groupby("race").size())
w[["date","race","track","race_no","year","ym","month","wd","holiday_proxy","n","grade","distance","win_odds","p_b0","p_b1","gap","ratio","pool_win","qratio","field"]].to_csv(OUT / "race_gap.csv.gz", index=False)

# ---------- 학습 시작 연도 실험 (M2 설정 그대로) ----------
d["relative_weight"] = d["weight"] - d.groupby("race")["weight"].transform("mean")
d["relative_body"] = d["body"] - d.groupby("race")["body"].transform("mean")
d["body_change_pct"] = 100 * d["body_change"].where(d["body_change"].abs() <= 60, 0) / d["body"]
for c in CATEGORICAL: d[c] = d[c].astype("category")
d["lb0"], d["lb1"] = np.log(d["p_b0"]), np.log(d["p_b1"])
va = d["date"].between("2021-11-01", "2022-12-31"); te = d["date"].between("2023-01-01", "2026-11-22")
def softmax(s, t):
    e = np.exp(t * (s - s.groupby(d.loc[s.index, "race"]).transform("max"))); return rn(e)
def wll(p, m): return -np.log(np.clip(p[m & d["won"].eq(1)], 1e-12, 1))
base = wll(d["p_b0"], te).mean()
rows = []
cols = ["lb0", "lb1"] + FEATURES
for start in ("2007-01-01", "2012-01-01", "2016-01-01", "2018-01-01"):
    tr = d["date"].between(start, "2019-12-31")
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=31, random_state=SEED,
                           subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1)
    m.fit(d.loc[tr, cols], d.loc[tr, "won"], categorical_feature=[c for c in CATEGORICAL if c in cols])
    s = pd.Series(m.predict(d[cols], raw_score=True), index=d.index)
    t = minimize_scalar(lambda t: wll(softmax(s, t), va).mean(), bounds=(.1, 5), method="bounded").x
    p = softmax(s, t)
    c = d[te].assign(p=p[te], ev=p[te] * d.loc[te, "win_odds"] - 1); c = c.loc[c.groupby("race")["ev"].idxmax()]; c = c[c.ev > 0]
    paid = np.where(c["won"].eq(1), net_refund(1000, c["win_odds"]), 0)
    rows.append({"학습 시작": start[:4], "학습 경주": d.loc[tr, "race"].nunique(), "테스트 로그손실 차": wll(p, te).mean() - base,
                 "우승마 확률 개선 %": (np.exp(base - wll(p, te).mean()) - 1) * 100,
                 "장수": len(c), "수익률": paid.sum() / (1000 * len(c)) - 1})
    print(rows[-1])
    if start == "2007-01-01":  # SHAP(LightGBM 내장 기여도) 평균 절댓값 상위
        X = d.loc[te, cols].sample(20000, random_state=SEED)
        contrib = m.predict(X, pred_contrib=True)[:, :-1]
        imp = pd.Series(np.abs(contrib).mean(0), index=cols).sort_values(ascending=False)
        imp.head(15).round(4).to_csv(OUT / "shap_top15.csv", encoding="utf-8-sig"); print(imp.head(15).round(4))
pd.DataFrame(rows).round(4).to_csv(OUT / "train_window.csv", index=False, encoding="utf-8-sig")
