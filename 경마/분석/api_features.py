"""공공데이터 API로 만든 새 피처 (date, race, gate 키, walkforward.py --extra 입력).

pedigree (혈통정보기본, 1990~2024년생): 도사지(Dosage) 점수 B·I·C·S·P로
  ped_cd    : 중심분포 CD = (2B + I - S - 2P) / 합. 클수록 스피드형
  ped_di    : 도사지 지수 DI = (B + I + C/2) / (C/2 + S + P)의 로그
  ped_cd_x_dist : CD × (거리 - 1400) / 400. 스피드형이 장거리를 뛰는지
  ped_coi   : 근친 계수, ped_known : 혈통 결합 여부
  결합은 마명 + 출생연도(경주연도 - 나이, ±1년)로 한다.
judge (심판리포트, 2020년 이후만 있음): 직전 출전 경주의 심판 기록에서 이 말이 언급된 내용
  prev_trouble  : 진로 방해를 받음·밀림·접촉·주행 불편
  prev_slow     : 출발 늦음·출발 불량
  prev_misbehave: 기대며 달림·주행 불량·출발/주행심사 처분
  prev_poor     : 능력 미달·부진 판정, prev_vet : 마체검사·출혈·파행
  prev_judged   : 직전 출전에 심판리포트가 있음 (2020년 이전 직전 출전은 0)
gates (주행심사·출발심사·출발훈련, 2008년부터; 경주 전날까지의 기록만):
  qual_z, qual_ord, qual_pass, qual_new, qual_days : 가장 최근 주행심사(신마 능력검사 포함)의 같은 조 내 주파 기록 z값,
                                         조 내 순위 비율, 합격 여부, 신마 심사 여부, 경과 일수
  qual_n_365, qual_fail_365        : 1년 안 주행심사 횟수·불합격 횟수
  gtest_days, gtest_n_365, gtest_fail_365 : 출발심사(서울만) 경과 일수·횟수·불합격 횟수
  gtrain_n30, gtrain_n90           : 출발훈련 횟수
  말은 경마장 + 마명으로 잇는다. API의 '영남'은 부산경남이다.
사용: python api_features.py pedigree|judge|gates|gates_train <출력.csv> <원자료/API> <성적 archive ...>
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from collections import Counter

from prepare import parse_races

CIRCLED = {chr(0x2460 + i): i + 1 for i in range(20)}
MENTION = re.compile(r"([①-⑳])\s*[“\"]([^”\"]+)[”\"]")
FLAGS = {
    "prev_trouble": r"불편|밀려|밀렸|막혀|막혔|부딪|충돌|균형을 잃|걸려|접촉|방해를 받",
    "prev_slow": r"출발이 늦|늦게 나|출발.{0,10}불량|점프",
    "prev_misbehave": r"기대며|기대는|주행이 좋지 못|주행이 불량|주행을 거부|「주행심사」|「출발심사」",
    "prev_poor": r"능력이 미달|부진",
    "prev_vet": r"마체검사|출혈|파행",
}
LINK = re.compile(r"^\s*(와|과|및|,|그리고)\s*$")


def items(folder):
    out = []
    for f in sorted(glob.glob(str(folder / "*.json"))):
        it = json.loads(Path(f).read_text())["items"]
        if it:
            x = it["item"]
            out += x if isinstance(x, list) else [x]
    return out


def table(archives, cache):
    """성적표 .rpt 전부에서 (date, race, track, gate, horse). 해석이 안 되는 날(파싱실패_제외일)은 건너뛴다.
    race 형식은 피처 표와 같은 '경마장_YYYYMMDD_번호'(번호 앞 0 없음)."""
    if cache.exists():
        return pd.read_csv(cache)
    rows, failed = [], 0
    for archive in map(Path, archives):
        for path in sorted(archive.glob("*.rpt")):
            try:
                races = list(parse_races(path, Counter(), True, True))
            except Exception:  # 형식이 달라 prepare.py가 해석하지 못하는 날(파싱실패_제외일과 같은 날들)
                failed += 1
                continue
            for race in races:
                for r in race:
                    rows.append((r["date"].isoformat(), r["track"] + "_" + r["race"],  # prepare.py와 같은 형식
                                 r["track"], r["gate"], r["horse"]))
    print("skipped report files", failed, flush=True)
    d = pd.DataFrame(rows, columns=["date", "race", "track", "gate", "horse"]).drop_duplicates(["date", "race", "gate"])
    d.to_csv(cache, index=False)
    return d


def pedigree(api, runs, feats):
    p = pd.DataFrame(items(api / "pedigree"))
    b, i, c, s, q = (p[k].astype(float) for k in ("dsaBriVl", "dsaIerVl", "dsaClcVl", "dsaSldVl", "dsaPrfVl"))
    tot = b + i + c + s + q
    p = pd.DataFrame(dict(horse=p["korHrnm"].str.strip(), born=p["foalgDt"] // 10000,
                          ped_cd=((2 * b + i - s - 2 * q) / tot).where(tot > 0),
                          ped_di=np.log((b + i + c / 2 + .5) / (c / 2 + s + q + .5)).where(tot > 0),
                          ped_coi=p["dsaCoiRt"].astype(float)))
    f = feats[["date", "race", "gate", "age", "distance"]].merge(runs[["date", "race", "gate", "horse"]],
                                                                 on=["date", "race", "gate"])
    f["born"] = f["date"].str[:4].astype(int) - f["age"]
    m = f.merge(p, on="horse", how="left", suffixes=("", "_ped"))
    m["gap"] = (m["born"] - m["born_ped"]).abs()
    m = m[m["gap"].le(1) | m["born_ped"].isna()].sort_values("gap").drop_duplicates(["date", "race", "gate"])
    m = f[["date", "race", "gate", "distance"]].merge(m.drop(columns="distance"), on=["date", "race", "gate"], how="left")
    m["ped_known"] = m["ped_cd"].notna().astype(float)
    m["ped_cd_x_dist"] = m["ped_cd"] * (m["distance"] - 1400) / 400
    return m[["date", "race", "gate", "ped_cd", "ped_di", "ped_cd_x_dist", "ped_coi", "ped_known"]]


def mentions(text):
    """심판 기록에서 (마번, 그 말 뒤에 이어지는 서술)을 뽑는다. '①와 ②가 밀렸음'처럼 접속사만 있으면 다음 서술을 함께 쓴다."""
    out = []
    for seg in text.split("●"):
        ms = list(MENTION.finditer(seg))
        ctx = [seg[m.end(): ms[k + 1].start() if k + 1 < len(ms) else len(seg)] for k, m in enumerate(ms)]
        for k in range(len(ms) - 2, -1, -1):
            if LINK.match(ctx[k]):
                ctx[k] = ctx[k + 1]
        out += [(CIRCLED[m.group(1)], c) for m, c in zip(ms, ctx)]
    return out


def judge(api, runs, feats):
    rows = []
    for r in items(api / "judge"):
        day = str(r["rcDate"])
        for gate, ctx in mentions(str(r.get("judgement", ""))):
            rows.append(dict(date=f"{day[:4]}-{day[4:6]}-{day[6:]}", track=r["meet"], race_no=int(r["rcNo"]), gate=gate,
                             **{k: float(bool(re.search(v, ctx))) for k, v in FLAGS.items()}))
    j = pd.DataFrame(rows).groupby(["date", "track", "race_no", "gate"]).max().reset_index()
    reported = pd.DataFrame([(f"{str(r['rcDate'])[:4]}-{str(r['rcDate'])[4:6]}-{str(r['rcDate'])[6:]}", r["meet"], int(r["rcNo"]))
                             for r in items(api / "judge")], columns=["date", "track", "race_no"]).drop_duplicates()
    runs = runs.copy()
    runs["race_no"] = runs["race"].str.rsplit("_", n=1).str[1].astype(int)
    runs = runs.merge(j, on=["date", "track", "race_no", "gate"], how="left")
    runs = runs.merge(reported.assign(prev_judged=1.0), on=["date", "track", "race_no"], how="left")
    cols = list(FLAGS) + ["prev_judged"]
    runs[cols] = runs[cols].fillna(0)
    runs.loc[runs["prev_judged"].eq(0), list(FLAGS)] = np.nan
    runs = runs.sort_values(["date", "race_no"])
    shifted = runs.groupby(["track", "horse"])[cols].shift()  # 직전 출전의 기록
    out = runs[["date", "race", "gate"]].join(shifted.fillna({"prev_judged": 0}))
    return feats[["date", "race", "gate"]].merge(out, on=["date", "race", "gate"], how="left")


TRACK = {"영남": "부산경남", "부경": "부산경남"}


def frame(api, name, day_key):
    d = pd.DataFrame(items(api / name))
    d["track"] = d["meet"].replace(TRACK)
    d["horse"] = d["hrName"].astype(str).str.strip()
    d["day"] = pd.to_datetime(d[day_key].astype(str), format="%Y%m%d", errors="coerce")
    return d.dropna(subset=["day"])


def history(runs, events, cols, windows):
    """각 출전 직전(전날까지) 마지막 사건의 cols와, windows 일 안의 사건 수(·불합격 수)."""
    r = runs[["date", "race", "gate", "track", "horse"]].copy()
    r["day"] = pd.to_datetime(r["date"])
    e = events.sort_values("day")
    last = pd.merge_asof(r.sort_values("day"), e[["track", "horse", "day"] + cols].rename(columns={"day": "ev_day"}),
                         left_on="day", right_on="ev_day", by=["track", "horse"], allow_exact_matches=False)
    last["days"] = (last["day"] - last["ev_day"]).dt.days
    key = e.groupby(["track", "horse"])
    times = {k: g["day"].to_numpy() for k, g in key}
    fails = {k: g.loc[g["fail"] == 1, "day"].to_numpy() for k, g in key} if "fail" in e else {}
    for w in windows:
        n, f = [], []
        for t, h, d in zip(last["track"], last["horse"], last["day"].to_numpy()):
            arr = times.get((t, h))
            lo = d - np.timedelta64(w, "D")
            n.append(0 if arr is None else int(((arr < d) & (arr >= lo)).sum()))
            fa = fails.get((t, h))
            f.append(0 if fa is None else int(((fa < d) & (fa >= lo)).sum()))
        last[f"n_{w}"], last[f"fail_{w}"] = n, f
    return last


def gates(api, runs, feats, train=False):
    q = frame(api, "riding_test", "trainDate")
    q["rc"] = pd.to_numeric(q["rcTime"], errors="coerce").where(lambda x: x > 0)
    heat = q.groupby(["track", "day", "trainNo"])
    q["qual_z"] = -(q["rc"] - heat["rc"].transform("mean")) / heat["rc"].transform("std")
    q["qual_ord"] = pd.to_numeric(q["ord"], errors="coerce") / heat["horse"].transform("size")
    q["qual_pass"] = (q["passFlag"] == "합격").astype(float)
    q["qual_new"] = q["reason"].astype(str).str.contains("신").astype(float)
    q["fail"] = 1 - q["qual_pass"]
    a = history(runs, q, ["qual_z", "qual_ord", "qual_pass", "qual_new"], [365])
    a = a.rename(columns={"days": "qual_days", "n_365": "qual_n_365", "fail_365": "qual_fail_365"})
    g = frame(api, "gate_test", "trainDate")
    g["fail"] = (g["passFlag"] != "합격").astype(int)
    b = history(runs, g, [], [365]).rename(columns={"days": "gtest_days", "n_365": "gtest_n_365", "fail_365": "gtest_fail_365"})
    keys = ["date", "race", "gate"]
    out = a[keys + ["qual_z", "qual_ord", "qual_pass", "qual_new", "qual_days", "qual_n_365", "qual_fail_365"]]
    out = out.merge(b[keys + ["gtest_days", "gtest_n_365", "gtest_fail_365"]], on=keys)
    if train:  # 출발훈련은 양이 많아 다운로드가 끝난 뒤에만 쓴다
        t = frame(api, "gate_train", "trDate")
        c = history(runs, t, [], [30, 90]).rename(columns={"n_30": "gtrain_n30", "n_90": "gtrain_n90"})
        out = out.merge(c[keys + ["gtrain_n30", "gtrain_n90"]], on=keys)
    return feats[keys].merge(out, on=keys, how="left")


def main():
    kind, out, api = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    runs = table(sys.argv[4:], out.parent / "runners_named.csv")
    feats = pd.read_csv(Path(__file__).parent.parent / "데이터/features_2003_2026.csv.gz",
                        usecols=["date", "race", "gate", "age", "distance"], low_memory=False)
    d = {"pedigree": pedigree, "judge": judge, "gates": gates,
         "gates_train": lambda *a: gates(*a, train=True)}[kind](api, runs, feats)
    d.to_csv(out, index=False)
    print(len(d), "rows")
    print(d.drop(columns=["date", "race", "gate"]).describe().round(3).to_string())


if __name__ == "__main__":
    main()
