"""JRA 시계열 배당으로 보고서 §17의 세 질문을 잰다.

(1) 마감 전 → 확정 사이에 단승 확률과 馬連이 말하는 2착 안 확률이 같이 움직이는가
(2) 시점별로 단승 시장과 馬連 시장 중 어느 쪽이 우승마를 더 잘 맞히는가, 막판 돈에 정보가 있는가
(3) 교차 풀 단승 규칙(그라운드 제로 §7과 같은 피처)을 앞 절반에서 정하고 뒤 절반에서 시점별 가격으로 결정,
    공식 환급으로 정산하면 수익이 남는가

시점: 발주 m분 전(m = 10, 5, 0) 마지막 중간 배당, 最終(kubun 3, 발매 마감), 確定(kubun 4).
수집본에서 最終과 確定의 단승 배당은 같다.
JRA 환급은 세금 없이 100엔당 금액이다. 사용: python jra_study.py <데이터/jra> <결과 폴더>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

MINUTES = (10, 5, 0)  # 중간 배당은 약 5분 간격이라 2분 전은 5분 전과 같은 발표가 된다
EDGES = (0, .05, .10, .20, .30)
CAPS = (10, 20, 50, np.inf)
SPLIT = "2026-06-01"  # 이전: 규칙 학습·선택, 이후: 시험


def stamp(race_key, announce):
    """race_key의 연도 + 발표 MMDDhhmm → Timestamp (연말 경주의 1월 발표 없음: 경주 전날까지만 발표)."""
    return pd.to_datetime(race_key.str[:4] + announce, format="%Y%m%d%H%M", errors="coerce")


def snapshots(ts, races):
    """경주·시점별로 한 번의 발표를 고른다. 반환: race_key, announce, when(시점 이름)."""
    head = ts[["race_key", "announce", "kubun"]].drop_duplicates()
    head = head.merge(races[["race_key", "post_at"]], on="race_key")
    head["at"] = stamp(head["race_key"], head["announce"])
    out = []
    for name, k in (("close", "3"), ("final", "4")):
        h = head[head["kubun"] == k].sort_values("announce").drop_duplicates("race_key", keep="last")
        out.append(h.assign(when=name))
    mid = head[head["kubun"] == "1"]
    for m in MINUTES:
        h = mid[mid["at"] <= mid["post_at"] - pd.Timedelta(minutes=m)]
        out.append(h.sort_values("at").drop_duplicates("race_key", keep="last").assign(when=f"T-{m}"))
    return pd.concat(out)[["race_key", "announce", "kubun", "when"]]


def quinella_top2(q):
    """馬連 배당표가 말하는 말별 2착 안 확률 (그라운드 제로 walkforward.quinella_top2와 같은 계산)."""
    w = (1 / q["quinella_odds"]) / (1 / q["quinella_odds"]).groupby(q["key"]).transform("sum")
    a = q["pair"].str[:2].astype(int)
    b = q["pair"].str[3:].astype(int)
    return pd.concat([q.assign(umaban=a, w=w), q.assign(umaban=b, w=w)]).groupby(["key", "umaban"])["w"].sum()


def load(src):
    races = pd.read_csv(src / "jra_races.csv", dtype=str)
    races = races[races["race_key"].str[:4] >= "2025"]
    races["post_at"] = pd.to_datetime(races["race_key"].str[:8] + races["post"], format="%Y%m%d%H%M")
    runners = pd.read_csv(src / "jra_runners.csv", dtype={"race_key": str})
    pay = pd.read_csv(src / "jra_payouts.csv", dtype={"race_key": str})
    ts = pd.read_csv(src / "jra_win_place_ts.csv.gz", dtype={"race_key": str, "announce": str, "kubun": str})
    snap = snapshots(ts, races)
    win = ts.merge(snap, on=["race_key", "announce", "kubun"])
    keep = set(zip(snap["race_key"], snap["announce"], snap["kubun"]))
    parts = []
    for chunk in pd.read_csv(src / "jra_quinella_ts.csv.gz", chunksize=5_000_000,
                             usecols=["race_key", "announce", "kubun", "pair", "quinella_odds"],
                             dtype={"race_key": str, "announce": str, "kubun": str}):
        idx = [k in keep for k in zip(chunk["race_key"], chunk["announce"], chunk["kubun"])]
        parts.append(chunk[idx])
    q = pd.concat(parts).merge(snap, on=["race_key", "announce", "kubun"]).dropna(subset=["quinella_odds"])
    q["key"] = q["race_key"] + "|" + q["when"]
    top2 = quinella_top2(q)
    win["key"] = win["race_key"] + "|" + win["when"]
    win = win.dropna(subset=["win_odds"])
    win["top2"] = top2.reindex(pd.MultiIndex.from_frame(win[["key", "umaban"]])).to_numpy()
    win = win.merge(runners[["race_key", "umaban", "finish"]], on=["race_key", "umaban"], how="left")
    winners = pay[["race_key", "win_gate0", "win_pay0", "win_gate1", "win_pay1"]]
    win = win.merge(winners, on="race_key")
    win["won"] = (win["umaban"] == win["win_gate0"]) | (win["umaban"] == win["win_gate1"])
    win["paid"] = np.where(win["umaban"] == win["win_gate0"], win["win_pay0"],
                           np.where(win["umaban"] == win["win_gate1"], win["win_pay1"], 0)) / 100
    win["date"] = pd.to_datetime(win["race_key"].str[:8])
    inv = 1 / win["win_odds"]
    win["market"] = inv / inv.groupby(win["key"]).transform("sum")
    share = np.exp(1.5 * np.log(win["top2"].clip(1e-4)))
    win["quinella_win"] = share / share.groupby(win["key"]).transform("sum")
    # 시점마다 모든 말에 두 풀 값이 있고 우승마가 하나인 경주만 쓴다.
    ok = win.groupby("key").apply(lambda g: g["top2"].notna().all() and g["won"].sum() == 1)
    return win[win["key"].map(ok)]


def comovement(win):
    """확정 대비 각 시점의 로그 변화: 단승 확률과 馬連 2착 안 확률의 상관과 기울기."""
    final = win[win["when"] == "final"].set_index(["race_key", "umaban"])[["market", "top2", "won"]]
    rows = []
    for when in [f"T-{m}" for m in MINUTES] + ["close"]:
        s = win[win["when"] == when].set_index(["race_key", "umaban"])[["market", "top2"]]
        j = s.join(final.add_suffix("_f"), how="inner").rename(columns={"won_f": "won"})
        dw = np.log(j["market_f"] / j["market"])
        dq = np.log(j["top2_f"] / j["top2"])
        ok = np.isfinite(dw) & np.isfinite(dq)
        j, dw, dq = j[ok], dw[ok], dq[ok]
        slope = np.cov(dw, dq)[0, 1] / dw.var()
        rows.append(dict(when=when, runners=len(j), win_move_median=dw.abs().median(), win_move_p90=dw.abs().quantile(.9),
                         quinella_move_median=dq.abs().median(), corr=np.corrcoef(dw, dq)[0, 1], slope=slope,
                         shortened_won=j.loc[dw > .1, "won"].mean(), shortened_expected=j.loc[dw > .1, "market"].mean(),
                         drifted_won=j.loc[dw < -.1, "won"].mean(), drifted_expected=j.loc[dw < -.1, "market"].mean()))
    return pd.DataFrame(rows)


def accuracy(win):
    """시점별 우승마 로그 손실: 단승 시장, 馬連에서 뽑은 우승 몫."""
    w = win[win["won"]]
    return w.groupby("when").agg(races=("key", "size"), logloss_win=("market", lambda x: -np.log(x).mean()),
                                 logloss_quinella=("quinella_win", lambda x: -np.log(x).mean())).reset_index()


def features(d):
    return np.column_stack([np.log(d["market"]), np.log(d["quinella_win"]), np.log(d["top2"].clip(1e-4)) - np.log(d["market"])])


def fit(d):
    """조건부 로짓: p ∝ exp(w · features). 시장만 쓰면 w = (1, 0, 0)."""
    x, key, won = features(d), d["key"].to_numpy(), d["won"].to_numpy()

    def nll(w):
        z = x @ w
        z = z - pd.Series(z).groupby(key).transform("max").to_numpy()
        lse = np.log(pd.Series(np.exp(z)).groupby(key).transform("sum").to_numpy())
        return -(z - lse)[won].mean()
    return minimize(nll, [1, 0, 0], method="L-BFGS-B").x


def prob(d, w):
    z = features(d) @ w
    e = np.exp(z - pd.Series(z).groupby(d["key"].to_numpy()).transform("max").to_numpy())
    return e / pd.Series(e).groupby(d["key"].to_numpy()).transform("sum").to_numpy()


def bets(d, edge, cap):
    t = d[(d["ev"] > edge) & (d["win_odds"] <= cap)]
    return t.sort_values("ev", ascending=False).drop_duplicates("race_key")


def week_ci(t, reps=2000, seed=20261130):
    if len(t) < 10:
        return np.nan, np.nan
    g = t.groupby(t["date"].dt.to_period("W"))[["paid"]].agg(["sum", "size"])
    s, n = g[("paid", "sum")].to_numpy(), g[("paid", "size")].to_numpy()
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(s), (reps, len(s)))
    r = s[i].sum(1) / n[i].sum(1) - 1
    return np.quantile(r, .025), np.quantile(r, .975)


def strategy(win):
    """앞 절반: 확정 배당(final)으로 가중치를 맞추고 같은 기간 결정 시점 가격으로 문턱을 고른다.
    뒤 절반: 같은 시점 가격으로 표를 정하고 공식 환급으로 정산한다. 장당 1."""
    train = win[win["date"] < SPLIT]
    test = win[win["date"] >= SPLIT]
    w = fit(train[train["when"] == "final"])
    rows = []
    for when in ["final", "close"] + [f"T-{m}" for m in MINUTES]:
        tr, te = train[train["when"] == when].copy(), test[test["when"] == when].copy()
        for d in (tr, te):
            d["p"] = prob(d, w)
            d["ev"] = d["p"] * d["win_odds"] - 1
        grid = []
        for edge in EDGES:
            for cap in CAPS:
                t = bets(tr, edge, cap)
                if len(t) >= 50:
                    grid.append((t["paid"].sum() / len(t) - 1, edge, cap))
        roi_tr, edge, cap = max(grid)
        t = bets(te, edge, cap)
        lo, hi = week_ci(t)
        ww = te[te["won"]]
        rows.append(dict(when=when, weights=np.round(w, 3).tolist(), edge=edge, cap=cap, train_roi=roi_tr,
                         test_races=te["key"].nunique(), bets=len(t), hits=int(t["won"].sum()),
                         test_roi=t["paid"].sum() / len(t) - 1 if len(t) else np.nan, ci_low=lo, ci_high=hi,
                         gain=(np.log(ww["p"]) - np.log(ww["market"])).mean()))
    return pd.DataFrame(rows)


def main(src, out):
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "snapshots.pkl"
    if cache.exists():
        win = pd.read_pickle(cache)
    else:
        win = load(src)
        win.to_pickle(cache)
    print("races", win["race_key"].nunique(), "rows", len(win), flush=True)
    for name, f in (("comovement", comovement), ("accuracy", accuracy), ("strategy", strategy)):
        r = f(win)
        r.to_csv(out / f"{name}.csv", index=False)
        print(name, "\n", r.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
