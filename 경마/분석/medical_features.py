"""Equipment and vet-record features from KRA '출전마진료및장구사용' reports (dacom71, published before the race).

Output keyed by date, race, gate (race ids as in prepare_extended.py):
  equip_n, equip_added, equip_removed : gear items today and changes from the horse's previous start in these files
  blinkers_on, blinkers_off           : an eye-mask item (눈가면/눈귀가면) newly added / dropped
  vet_30, vet_lame_60, vet_days       : vet entries in the 30 days before the race, musculoskeletal entries within
                                        60 days, days since the latest entry (NaN if none listed)
  bleeder                             : the bleeding column is filled
The reports are fixed-width in cp949 bytes, so columns are cut at the header's byte offsets.
Usage: python medical_features.py output.csv features.csv meet1_dir [meet2_dir meet3_dir]
"""
from datetime import date
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

TRACKS = {"meet1": "서울", "meet2": "제주", "meet3": "부산경남"}
RACE_MARK = "경주일".encode("cp949")
ROW = re.compile(rb"^\s*(\d{1,2})\s+(\S)")
DATE = re.compile(rb"\d{4}\.\d{2}\.\d{2}")
LAME = re.compile(r"파행|골막염|굴건|근육통|부종|관절|인대|건염|골절|제엽염|좌상")
EYE = re.compile(r"눈가면|눈귀가면")
RULE = ("-".encode(), "─".encode("cp949"), "━".encode("cp949"))


def text(b):
    return b.decode("cp949", "replace").strip()


def parse(path):
    out = []
    for block in path.read_bytes().split(RACE_MARK)[1:]:
        lines = block.replace(b"\r", b"").split(b"\n")
        head = text(lines[0])
        m = re.search(r"(\d+)\s*경주", head)
        when = re.search(r"(\d{4})\.(\d{2})\.(\d{2})", head)  # race day; the file name is the publication day
        header = next((l for l in lines if "보조장구".encode("cp949") in l), None)
        if not m or not when or header is None:
            continue
        c_eq = header.index("보조장구".encode("cp949"))
        c_bl = header.index("폐출혈".encode("cp949"))
        current = None
        for line in lines[1:]:
            stripped = line.strip()
            if not stripped or stripped.startswith(RULE) or "마명".encode("cp949") in line:
                continue
            row = ROW.match(line[:c_eq])
            if row:
                current = dict(day=date(*map(int, when.groups())), race_no=int(m.group(1)), gate=int(row.group(1)),
                               horse=text(line[row.end(1):c_eq]), equip=set(), vet=[], bleed=False)
                out.append(current)
            if current is None:
                continue
            found = DATE.search(line, c_eq)
            stop = found.start() if found else len(line)
            equip = text(line[c_eq:min(c_bl, stop)])
            if equip:
                current["equip"].add(equip)
            if stop > c_bl and text(line[c_bl:stop]):
                current["bleed"] = True
            if found:
                current["vet"].append(text(line[found.start():]))
    return out


def main():
    out, features = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []
    for folder in map(Path, sys.argv[3:]):
        for path in sorted(folder.glob("*.rpt")):
            for r in parse(path):
                day = r["day"]
                ages = []
                for v in r["vet"]:
                    try:
                        ages.append(((day - date(int(v[:4]), int(v[5:7]), int(v[8:10]))).days, v[10:]))
                    except ValueError:
                        pass
                rows.append(dict(date=day.isoformat(), track=TRACKS[folder.name], race_no=r["race_no"],
                                 gate=r["gate"], horse=r["horse"], equip=frozenset(r["equip"]),
                                 bleeder=float(r["bleed"]),
                                 vet_30=sum(0 <= a <= 30 for a, _ in ages),
                                 vet_lame_60=sum(0 <= a <= 60 and bool(LAME.search(t)) for a, t in ages),
                                 vet_days=min((a for a, _ in ages if a >= 0), default=np.nan)))
    d = pd.DataFrame(rows).drop_duplicates(["date", "track", "race_no", "gate"]).sort_values(["date", "race_no"])
    prev = d.groupby(["track", "horse"])["equip"].shift()
    has_prev = prev.notna()
    prev = prev.where(has_prev, frozenset())
    d["equip_n"] = d["equip"].map(len)
    d["equip_added"] = [len(a - b) for a, b in zip(d["equip"], prev)]
    d["equip_removed"] = [len(b - a) for a, b in zip(d["equip"], prev)]
    eye_now = d["equip"].map(lambda s: any(EYE.search(x) for x in s))
    eye_before = prev.map(lambda s: any(EYE.search(x) for x in s))
    d["blinkers_on"] = (eye_now & ~eye_before & has_prev).astype(float)
    d["blinkers_off"] = (~eye_now & eye_before & has_prev).astype(float)
    for c in ("equip_added", "equip_removed"):
        d[c] = d[c].where(has_prev)

    # Attach the feature table's race ids by date, track and race number.
    f = pd.read_csv(features, usecols=["date", "race", "track", "gate"], low_memory=False)
    f["race_no"] = f["race"].str.rsplit("_", n=1).str[1].astype(int)
    m = f.merge(d, on=["date", "track", "race_no", "gate"], how="inner")
    cols = ["equip_n", "equip_added", "equip_removed", "blinkers_on", "blinkers_off", "vet_30", "vet_lame_60",
            "vet_days", "bleeder"]
    m[["date", "race", "gate"] + cols].to_csv(out, index=False)
    print(f"{len(d)} report rows from {d['date'].nunique()} days; matched {len(m)} of {len(f)} feature rows")
    print(m[cols].describe().round(3).to_string())


if __name__ == "__main__":
    main()
