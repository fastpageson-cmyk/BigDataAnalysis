"""그라운드 제로 §15 `--drift-quinella` 가정을 JRA 실측으로 검증한다.

가정: 마감 전 馬連 조합 배당 = 확정 배당 × exp((두 말의 단승 로그 변동 평균)).
실측 마감 전 馬連 배당과 가정으로 만든 배당에서 각각 말별 2착 안 확률을 뽑아, 확정 대비 변화가 얼마나 같은지 본다.
사용: python jra_drift_check.py <데이터/jra> <results 폴더(snapshots.pkl 있음)>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jra_study import quinella_top2


def main(src, res):
    win = pd.read_pickle(res / "snapshots.pkl")
    want = win[win["when"].isin(["T-10", "T-5", "final"])][["race_key", "announce", "kubun", "when"]].drop_duplicates()
    keep = set(zip(want["race_key"], want["announce"], want["kubun"]))
    parts = []
    for chunk in pd.read_csv(src / "jra_quinella_ts.csv.gz", chunksize=5_000_000,
                             usecols=["race_key", "announce", "kubun", "pair", "quinella_odds"],
                             dtype={"race_key": str, "announce": str, "kubun": str}):
        parts.append(chunk[[k in keep for k in zip(chunk["race_key"], chunk["announce"], chunk["kubun"])]])
    q = pd.concat(parts).merge(want, on=["race_key", "announce", "kubun"]).dropna(subset=["quinella_odds"])
    odds = win.set_index(["race_key", "when", "umaban"])["win_odds"]
    final_q = q[q["when"] == "final"].set_index(["race_key", "pair"])["quinella_odds"]
    rows = []
    for when in ("T-10", "T-5"):
        pre = q[q["when"] == when].copy()
        a, b = pre["pair"].str[:2].astype(int), pre["pair"].str[3:].astype(int)
        da = np.log(odds.reindex(pd.MultiIndex.from_arrays([pre["race_key"], [when] * len(pre), a])).to_numpy()
                    / odds.reindex(pd.MultiIndex.from_arrays([pre["race_key"], ["final"] * len(pre), a])).to_numpy())
        db = np.log(odds.reindex(pd.MultiIndex.from_arrays([pre["race_key"], [when] * len(pre), b])).to_numpy()
                    / odds.reindex(pd.MultiIndex.from_arrays([pre["race_key"], ["final"] * len(pre), b])).to_numpy())
        fq = final_q.reindex(pd.MultiIndex.from_frame(pre[["race_key", "pair"]])).to_numpy()
        sim = pre.assign(quinella_odds=fq * np.exp((da + db) / 2)).dropna(subset=["quinella_odds"])
        fin = pre.assign(quinella_odds=fq).dropna(subset=["quinella_odds"])
        t = {}
        for name, d in (("actual", pre), ("assumed", sim), ("final", fin)):
            d = d.assign(key=d["race_key"])
            t[name] = quinella_top2(d)
        j = pd.concat(t, axis=1).dropna()
        act = np.log(j["actual"] / j["final"])
        asm = np.log(j["assumed"] / j["final"])
        ok = np.isfinite(act) & np.isfinite(asm)
        act, asm = act[ok], asm[ok]
        pair_act = np.log(pre["quinella_odds"].to_numpy() / fq)
        pair_asm = (da + db) / 2
        m = np.isfinite(pair_act) & np.isfinite(pair_asm)
        rows.append(dict(when=when, runners=len(act), corr_top2=np.corrcoef(act, asm)[0, 1],
                         slope_actual_on_assumed=np.cov(asm, act)[0, 1] / asm.var(),
                         move_actual_median=act.abs().median(), move_assumed_median=asm.abs().median(),
                         pairs=int(m.sum()), corr_pair=np.corrcoef(pair_act[m], pair_asm[m])[0, 1],
                         pair_move_actual_median=np.median(np.abs(pair_act[m])),
                         pair_move_assumed_median=np.median(np.abs(pair_asm[m])),
                         pair_beta=np.cov(pair_asm[m], pair_act[m])[0, 1] / pair_asm[m].var(),
                         pair_resid_sd=np.std(pair_act[m] - np.cov(pair_asm[m], pair_act[m])[0, 1] / pair_asm[m].var() * pair_asm[m])))
    r = pd.DataFrame(rows)
    r.to_csv(res / "drift_assumption.csv", index=False)
    print(r.round(4).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
