"""그라운드 제로 재분석. 계획은 00_사전계획.md에 실행 전 고정했다.

실행: .venv/bin/python 최종발표/01_분석.py   (팀플/경마 폴더에서)
출력: 최종발표/결과/
"""
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "분석"))
from rank_form import CATEGORICAL, FEATURES  # noqa: E402
from walkforward import net_refund, quinella_top2  # noqa: E402

OUT = Path(__file__).resolve().parent / "결과"
OUT.mkdir(exist_ok=True)
BROKEN = ("2020-02-23", "2021-10-31")
SPLITS = {"train": ("2007-01-01", "2019-12-31"), "valid": ("2021-11-01", "2022-12-31"),
          "test": ("2023-01-01", "2026-11-22")}
SEED = 20261201
log_rows = []


def log(step, d, reason):
    log_rows.append({"단계": step, "행": len(d), "경주": d["race"].nunique(), "근거": reason})
    print(f"{step}: {len(d):,}행 {d['race'].nunique():,}경주")


# ---------- 1. 불러오기와 정제 ----------
d = pd.read_csv(ROOT / "데이터/features_2003_2026.csv.gz", low_memory=False)
log("0 원자료 전체", d, "마사회 성적표 가공본 2003~2026")
d = d[d["track"].ne("영천")]
log("1 영천 제외", d, "경주 수가 적고 기간이 짧음")
d = d[~d["date"].between(*BROKEN)]
log("2 무관중 기간 제외", d, "2020-02-23~2021-10-31 단승 매출 중앙값: 2020년 구간 5,200원, 2021년 구간 2,671,300원")
ex = pd.read_csv(ROOT / "데이터/exotics_2003_2026.csv.gz")
d["race_no"] = d["race"].str.rsplit("_", n=1).str[1].astype(int)
ex = ex.merge(d[["race", "date", "track", "race_no"]].drop_duplicates(), on=["date", "track", "race_no"])
pools = ex[ex["kind"].eq("pool")].pivot_table(index="race", columns="combo", values="value")
d = d[d["race"].map(pools["win"]).notna()]
log("3a 단승 매출 기록 없는 경주 제외", d, "매출표가 없는 날은 풀 크기 기준을 적용할 수 없음")
d = d[d["race"].map(pools["win"]).ge(10_000_000)]
log("3b 단승 매출 1천만 원 미만 제외", d, "작은 풀은 몇 장 구매로 배당이 크게 바뀜")
d = d[d.groupby("race")["won"].transform("sum").eq(1)]
log("4 우승마 1두가 아닌 경주 제외", d, "우승마가 한 마리인 경주만 대상으로 로그 손실 비교")
ok = (d["win_odds"].ge(1) & np.isfinite(d["win_odds"])).groupby(d["race"]).transform("all")
d = d[ok]
log("5 단승 배당 결측·1 미만 경주 제외", d, "확률 계산 불가(취소·무효마 포함 경주)")
top2 = quinella_top2(ex[ex["kind"].eq("quinella_odds")][["race", "combo", "value"]])
d["top2"] = top2.reindex(pd.MultiIndex.from_frame(d[["race", "gate"]])).to_numpy()
d = d[d.groupby("race")["top2"].transform(lambda x: x.notna().all() and (x > 0).all())]
log("6 양의 복승 배당 조합에 등장하지 않는 말이 있는 경주 제외", d, "말별 2위 안 확률 산출에 필요한 출전마 포함 여부를 확인")
d = d[d["date"].ge("2007-01-01")].sort_values(["race", "gate"]).copy()
log("7 2003~2006 제외(성적 누적용)", d, "과거 성적 피처에 쓸 기록을 쌓는 기간으로 지정")
assert not d.duplicated(["race", "gate"]).any()

d["year"] = d["date"].str[:4].astype(int)
d["split"] = None
for name, (a, b) in SPLITS.items():
    d.loc[d["date"].between(a, b), "split"] = name
d["relative_weight"] = d["weight"] - d.groupby("race")["weight"].transform("mean")
d["relative_body"] = d["body"] - d.groupby("race")["body"].transform("mean")
d["body_change_pct"] = 100 * d["body_change"].where(d["body_change"].abs() <= 60, 0) / d["body"]
for c in CATEGORICAL:
    d[c] = d[c].astype("category")


def race_norm(x):
    return x / x.groupby(d.loc[x.index, "race"]).transform("sum")


def softmax(score, t=1.0):
    e = np.exp(t * (score - score.groupby(d.loc[score.index, "race"]).transform("max")))
    return race_norm(e)


def winner_ll(p, mask):
    w = mask & d["won"].eq(1)
    return -np.log(np.clip(p[w], 1e-12, 1))


# ---------- 2. 기준선 ----------
d["p_b0"] = race_norm(1 / d["win_odds"])
tr_w = d["split"].eq("train") & d["won"].eq(1)


def quin_p(k):
    return race_norm(d["top2"] ** k)


k = minimize_scalar(lambda k: -np.log(quin_p(k)[tr_w]).mean(), bounds=(.5, 4), method="bounded").x
d["p_b1"] = quin_p(k)
d["lb0"], d["lb1"] = np.log(d["p_b0"]), np.log(d["p_b1"])
print(f"복승 지수 k = {k:.3f}")

# ---------- 3. H1: 연도별 두 가격의 정확도 ----------
w = d[d["won"].eq(1)].copy()
w["gap"] = -np.log(w["p_b0"]) + np.log(w["p_b1"])  # 양수 = 단승이 더 부정확
by = w.groupby("year").agg(경주=("race", "size"), 단승_로그손실=("p_b0", lambda p: -np.log(p).mean()),
                           복승_로그손실=("p_b1", lambda p: -np.log(p).mean()), 차이=("gap", "mean"))
ratio = (pools["quinella"] / pools["win"]).rename("ratio")
by["복승_단승_매출비"] = w.groupby("year")["race"].apply(lambda r: ratio.reindex(r).median())
by["단승_매출_중앙_백만"] = w.groupby("year")["race"].apply(lambda r: pools["win"].reindex(r).median() / 1e6)
by.round(4).to_csv(OUT / "h1_연도별.csv", encoding="utf-8-sig")

rng = np.random.default_rng(SEED)
pre, post = w.loc[w["year"].le(2017), "gap"].to_numpy(), w.loc[w["year"].ge(2018), "gap"].to_numpy()
boot = [rng.choice(post, post.size).mean() - rng.choice(pre, pre.size).mean() for _ in range(2000)]
h1 = {"2007-2017 평균 차": pre.mean(), "2018-2026 평균 차": post.mean(), "변화": post.mean() - pre.mean(),
      "95% 하한": np.percentile(boot, 2.5), "95% 상한": np.percentile(boot, 97.5),
      "연도 상관(매출비, 차이)": by["복승_단승_매출비"].corr(by["차이"])}

# ---------- 4. H2: 모델 ----------
tr, va, te = (d["split"].eq(s) for s in ("train", "valid", "test"))
lr = LogisticRegression(C=1.0, max_iter=1000).fit(d.loc[tr, ["lb0", "lb1"]], d.loc[tr, "won"])
d["s_m1"] = lr.decision_function(d[["lb0", "lb1"]])

def fit_lgb(cols):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=31, random_state=SEED,
                           subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1)
    m.fit(d.loc[tr, cols], d.loc[tr, "won"], categorical_feature=[c for c in CATEGORICAL if c in cols])
    return pd.Series(m.predict(d[cols], raw_score=True), index=d.index)

d["s_m2"] = fit_lgb(["lb0", "lb1"] + FEATURES)
d["s_m2_noq"] = fit_lgb(["lb0"] + FEATURES)  # 민감도 2

for s in ("s_m1", "s_m2", "s_m2_noq"):
    t = minimize_scalar(lambda t: winner_ll(softmax(d[s], t), va).mean(), bounds=(.1, 5), method="bounded").x
    d["p_" + s[2:]] = softmax(d[s], t)

MODELS = {"B0 단승 시장(기준선)": "p_b0", "B1 복승 유래": "p_b1", "M1 두 가격 로지스틱": "p_m1",
          "M2 LightGBM": "p_m2", "M2 복승 정보 제외(민감도)": "p_m2_noq"}
day = d.loc[te & d["won"].eq(1), "date"]
days = day.unique()
rows = []
for name, col in MODELS.items():
    ll = winner_ll(d[col], te)
    diff = (ll - winner_ll(d["p_b0"], te)).groupby(day).agg(["sum", "size"])
    bs = [diff.loc[s].sum().pipe(lambda x: x["sum"] / x["size"]) for s in
          (rng.choice(days, days.size) for _ in range(2000))]
    top = d[te].loc[d[te].groupby("race")[col].idxmax()]
    brier = ((d.loc[te, col] - d.loc[te, "won"]) ** 2).groupby(d.loc[te, "race"]).sum().mean()
    rows.append({"모델": name, "로그손실": ll.mean(), "기준선 대비": ll.mean() - winner_ll(d["p_b0"], te).mean(),
                 "차이 95% 하한": np.percentile(bs, 2.5), "차이 95% 상한": np.percentile(bs, 97.5),
                 "1위 적중률": top["won"].mean(), "브라이어": brier})
h2 = pd.DataFrame(rows)
h2.round(5).to_csv(OUT / "h2_테스트_성능.csv", index=False, encoding="utf-8-sig")

# 확률 구간별 보정(테스트)
bins = [0, .02, .05, .1, .2, .35, 1]
cal = d[te].assign(구간=pd.cut(d.loc[te, "p_m2"], bins)).groupby("구간", observed=True).agg(
    말=("won", "size"), 예측=("p_m2", "mean"), 실제=("won", "mean"))
cal.round(4).to_csv(OUT / "h2_보정표_M2.csv", encoding="utf-8-sig")

# ---------- 5. H3: 이익 확인과 민감도 1 ----------
def tickets(mask, col, edge):
    c = d[mask].assign(ev=d.loc[mask, col] * d.loc[mask, "win_odds"] - 1)
    c = c.loc[c.groupby("race")["ev"].idxmax()]
    return c[c["ev"] > edge]


def roi(t, shrink=0.0):
    paid = np.where(t["won"].eq(1), net_refund(1000, t["win_odds"] * (1 - shrink)), 0)
    return (paid.sum() - 1000 * len(t)) / (1000 * len(t)), paid


rows = []
for col in ("p_m1", "p_m2"):
    cand = [(e, tickets(va, col, e)) for e in (0, .05, .1, .2, .3)]
    valid_n = {e: len(t) for e, t in cand}
    cand = [(e, t) for e, t in cand if len(t) >= 100]
    # 변경 기록 1: 100장 이상인 문턱이 없으면 규칙 미성립. 참고용으로 문턱 0을 테스트에 적용해 보고한다.
    edge = max(cand, key=lambda x: roi(x[1])[0])[0] if cand else "미성립(참고 0)"
    t = tickets(te, col, edge if cand else 0)
    print(col, "검증 기간 문턱별 장수", valid_n)
    for shrink in (0, .05, .1, .2):
        r, paid = roi(t, shrink)
        g = pd.DataFrame({"date": t["date"].to_numpy(), "p": paid})
        agg = g.groupby("date")["p"].agg(["sum", "size"])
        bs = []
        for _ in range(2000):
            s = agg.loc[rng.choice(agg.index, agg.index.size)].sum()
            bs.append((s["sum"] - 1000 * s["size"]) / (1000 * s["size"]))
        rows.append({"모델": col, "검증에서 고른 문턱": edge, "배당 하락 가정": shrink, "장수": len(t),
                     "적중": int(t["won"].sum()), "수익률": r, "95% 하한": np.percentile(bs, 2.5),
                     "95% 상한": np.percentile(bs, 97.5)})
h3 = pd.DataFrame(rows)
h3.round(4).to_csv(OUT / "h3_수익과_민감도.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(log_rows).to_csv(OUT / "정제로그.csv", index=False, encoding="utf-8-sig")

# ---------- 6. 요약 ----------
split_n = d.groupby("split")["race"].nunique()
with open(OUT / "요약.txt", "w") as f:
    f.write(f"복승 지수 k = {k:.3f}\n분할 경주 수: {split_n.to_dict()}\n\nH1\n")
    f.write("\n".join(f"  {a}: {b:.4f}" for a, b in h1.items()))
    f.write("\n\nH1 연도별\n" + by.round(4).to_string())
    f.write("\n\nH2 테스트(2023-01~2026-11)\n" + h2.round(4).to_string(index=False))
    f.write("\n\nM2 보정표\n" + cal.round(4).to_string())
    f.write("\n\nH3\n" + h3.round(4).to_string(index=False) + "\n")
d[te][["date", "race", "gate", "won", "win_odds", "p_b0", "p_b1", "p_m1", "p_m2"]].to_csv(
    OUT / "테스트_예측.csv.gz", index=False)
print((OUT / "요약.txt").read_text())
