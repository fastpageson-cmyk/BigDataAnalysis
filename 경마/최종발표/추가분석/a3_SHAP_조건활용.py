"""SHAP(M2) + 조건 활용 성능 개선 확인. 정제는 01_분석.py와 같다."""
from pathlib import Path
import sys
import lightgbm as lgb, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT / "분석"))
from rank_form import CATEGORICAL, FEATURES
from walkforward import net_refund, quinella_top2
OUT = Path(sys.argv[1]); SEED = 20261201
d = pd.read_csv(ROOT / "데이터/features_2003_2026.csv.gz", low_memory=False)
d = d[d["track"].ne("영천")]; d = d[~d["date"].between("2020-02-23", "2021-10-31")]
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
rn = lambda x: x / x.groupby(d.loc[x.index, "race"]).transform("sum")
d["p_b0"] = rn(1 / d["win_odds"]); d["p_b1"] = rn(d["top2"] ** 1.402)
d["relative_weight"] = d["weight"] - d.groupby("race")["weight"].transform("mean")
d["relative_body"] = d["body"] - d.groupby("race")["body"].transform("mean")
d["body_change_pct"] = 100 * d["body_change"].where(d["body_change"].abs() <= 60, 0) / d["body"]
dt = pd.to_datetime(d["date"]); d["month"] = dt.dt.month; d["wd"] = dt.dt.day_of_week
d["track_c"] = d["track"].astype("category")
for c in CATEGORICAL: d[c] = d[c].astype("category")
d["lb0"], d["lb1"] = np.log(d["p_b0"]), np.log(d["p_b1"])
tr = d["date"].between("2007-01-01", "2019-12-31"); va = d["date"].between("2021-11-01", "2022-12-31"); te = d["date"].between("2023-01-01", "2026-11-22")
def softmax(s, t):
    e = np.exp(t * (s - s.groupby(d.loc[s.index, "race"]).transform("max"))); return rn(e)
def wll(p, m): return -np.log(np.clip(p[m & d["won"].eq(1)], 1e-12, 1))
base = wll(d["p_b0"], te).mean()
def run(cols, tag):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=31, random_state=SEED,
                           subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1)
    cat = [c for c in CATEGORICAL + ["track_c"] if c in cols]
    m.fit(d.loc[tr, cols], d.loc[tr, "won"], categorical_feature=cat)
    s = pd.Series(m.predict(d[cols], raw_score=True), index=d.index)
    t = minimize_scalar(lambda t: wll(softmax(s, t), va).mean(), bounds=(.1, 5), method="bounded").x
    p = softmax(s, t)
    c = d[te].assign(p=p[te], ev=p[te] * d.loc[te, "win_odds"] - 1); c = c.loc[c.groupby("race")["ev"].idxmax()]; c = c[c.ev > 0]
    paid = np.where(c["won"].eq(1), net_refund(1000, c["win_odds"]), 0)
    r = {"모델": tag, "우승마 확률 개선 %": round((np.exp(base - wll(p, te).mean()) - 1) * 100, 2), "장수": len(c), "수익률": round(paid.sum() / (1000 * len(c)) - 1, 4)}
    print(r); return m, r
cols = ["lb0", "lb1"] + FEATURES
m, r0 = run(cols, "M2 그대로")
rows = [r0]
for extra, tag in ((["race_no"], "+ 경주 순서"), (["month"], "+ 월"), (["wd"], "+ 요일"), (["track_c"], "+ 경마장"),
                   (["race_no", "month", "wd", "track_c"], "+ 조건 4개 모두")):
    rows.append(run(cols + extra, tag)[1])
pd.DataFrame(rows).to_csv(OUT / "cond_features.csv", index=False, encoding="utf-8-sig")

# ---------- SHAP (M2, 테스트 표본) ----------
X = d.loc[te, cols].sample(30000, random_state=SEED)
sh = pd.DataFrame(m.predict(X, pred_contrib=True)[:, :-1], index=X.index, columns=cols)
imp = sh.abs().mean().sort_values(ascending=False)
print("총 |SHAP| 중 두 가격 비중", round(imp[["lb0", "lb1"]].sum() / imp.sum(), 3))
print(imp.head(12).round(4).to_string())
gap = (d.loc[X.index, "lb1"] - d.loc[X.index, "lb0"])
q = pd.qcut(gap, 5, labels=["복승이 훨씬 낮게", "2", "3", "4", "복승이 훨씬 높게"])
print("lb1 SHAP by 복승-단승 차 5분위\n", sh["lb1"].groupby(q, observed=True).mean().round(3).to_string())
imp.round(4).to_csv(OUT / "shap_all.csv", encoding="utf-8-sig")

# ---------- 조건으로 베팅 거르기: 2018~2022에서 고르고 2023~26에 적용 (앙상블 4) ----------
e4 = pd.read_csv(ROOT / "분석/features_search/model_ens4/test_probabilities.csv.gz")[["date", "race", "gate", "p", "won"]]
e4 = e4.merge(d[["race", "gate", "win_odds", "track", "race_no", "month", "wd"]], on=["race", "gate"])
e4["ev"] = e4["p"] * e4["win_odds"] - 1
t = e4.loc[e4.groupby("race")["ev"].idxmax()]; t = t[t.ev > 0].copy()
t["paid"] = np.where(t["won"].eq(1), net_refund(1000, t["win_odds"]), 0)
t["odds_band"] = pd.cut(t.win_odds, [0, 3, 6, 12, 25, 1e9], labels=["~3", "3-6", "6-12", "12-25", "25~"]).astype(str)
t["rno"] = pd.cut(t.race_no, [0, 3, 6, 9, 20], labels=["1-3", "4-6", "7-9", "10+"]).astype(str)
t["season"] = np.where(t.month.between(6, 9), "6-9월", "그 외")
t["wdn"] = np.where(t.wd.eq(4), "금", np.where(t.wd.ge(5), "토일", "평일"))
sel, test = t[t.date.between("2018-01-01", "2022-12-31")], t[t.date.ge("2023-01-01")]
roi = lambda g: g.paid.sum() / (1000 * len(g)) - 1
print("\n기준 테스트:", len(test), round(roi(test), 4), "이익", test.paid.sum() - 1000 * len(test))
res = []
for col in ["track", "odds_band", "rno", "season", "wdn"]:
    s_roi = sel.groupby(col).apply(roi, include_groups=False); t_roi = test.groupby(col).apply(roi, include_groups=False)
    print(f"\n[{col}] 고른 기간(2018-22) / 테스트 수익률\n", pd.DataFrame({"sel": s_roi.round(3), "n_sel": sel.groupby(col).size(), "test": t_roi.round(3), "n_test": test.groupby(col).size()}).to_string())
    keep = s_roi[s_roi > 0].index
    f = test[test[col].isin(keep)]
    res.append({"조건": col, "뺀 구간": ",".join(map(str, s_roi[s_roi <= 0].index)) or "없음", "장수": len(f), "수익률": round(roi(f), 4), "이익": f.paid.sum() - 1000 * len(f)})
print(pd.DataFrame(res).to_string())
pd.DataFrame(res).to_csv(OUT / "cond_filter.csv", index=False, encoding="utf-8-sig")
