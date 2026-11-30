"""JRA 경주·결과 표: race_*.txt의 RA(레이스 상세)·SE(마별 성적)·HR(환급)을 CSV로 만든다.

바이트 위치(1부터 센 위치 - 1)는 JV-Data 사양서 4.9.0.1 「2. レース詳細」「3. 馬毎レース情報」「4. 払戻」.
같은 키가 속보·월요 확정으로 여러 번 오므로 데이터 작성일이 가장 늦은 것을 쓴다.
사용: python jra_tables.py <race_*.txt> <저장 폴더>
"""
import os
import sys

import pandas as pd

from jra_parse import raw


def pick_latest(rows):
    d = pd.DataFrame(rows)
    return d.sort_values("made").drop_duplicates(d.columns[:2].tolist() if "umaban" in d else ["race_key"], keep="last")


def main(src, save):
    ra, se, hr = [], [], []
    with open(src, encoding="utf-8") as f:
        for line in f:
            b = raw(line.rstrip("\n"))
            rid, key, made = b[:2], b[11:27].decode(), b[3:11].decode()
            if b[2:3] in (b"0", b"9"):  # 0 삭제, 9 레이스 중지
                continue
            if rid == b"RA":
                ra.append(dict(race_key=key, made=made, post=b[873:877].decode(), distance=int(b[697:701]),
                               track_code=b[705:707].decode(), runners=int(b[883:885] or 0)))
            elif rid == b"SE":
                fin = b[334:336].decode().strip()
                se.append(dict(race_key=key, umaban=int(b[28:30]), made=made, abnormal=b[331:332].decode(),
                               finish=int(fin) if fin.isdigit() else None))
            elif rid == b"HR":
                row = dict(race_key=key, made=made)
                for i in range(3):
                    blk = b[102 + 13 * i: 115 + 13 * i]
                    row[f"win_gate{i}"] = int(blk[:2]) if blk[:2].strip() else 0
                    row[f"win_pay{i}"] = int(blk[2:11]) if blk[2:11].strip() else 0
                    q = b[245 + 16 * i: 261 + 16 * i]
                    row[f"q_pair{i}"] = (q[:2] + b"-" + q[2:4]).decode() if q[:4].strip() else ""
                    row[f"q_pay{i}"] = int(q[4:13]) if q[4:13].strip() else 0
                hr.append(row)
    os.makedirs(save, exist_ok=True)
    pick_latest(ra).to_csv(os.path.join(save, "jra_races.csv"), index=False)
    pick_latest(se).to_csv(os.path.join(save, "jra_runners.csv"), index=False)
    pick_latest(hr).to_csv(os.path.join(save, "jra_payouts.csv"), index=False)
    print(len(ra), len(se), len(hr))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
