"""JRA-VAN 시계열 배당 수집기 (Windows VM 전용, 32비트 Python + pywin32).

1단계 races : JVOpen("RACE")로 지난 1년 경주의 RA(레이스 상세)·SE(마별)·HR(환급) 레코드를 받는다.
2단계 odds  : RA에서 경주 키를 뽑아 JVRTOpen 0B41(단승·복승·枠連 시계열)·0B42(馬連 시계열)을 받는다.

레코드는 가공하지 않고 한 줄씩 UTF-8 텍스트로 저장한다. JVRead는 Shift-JIS 바이트를 문자 하나씩
그대로 넘기는 경우가 있어(예: '\x81'), Mac에서 원바이트로 되돌려 파싱한다(jra_parse.py). 근거: JV-Link 인터페이스 사양서 4.9.0.1,
JV-Data 사양서 4.9.0.1 — 0B41·0B42는 경주 단위, 보존 1년.

사용:
  py -3.11-32 jra_collect.py races  [--from 20251101000000]
  py -3.11-32 jra_collect.py odds   [--specs 0B41,0B42]
  py -3.11-32 jra_collect.py probe  --key 2026112905050811   (키 한 개 시험)
"""
import argparse
import os
import sys
import time

import pythoncom
import win32com.client

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
BUF = 110000  # 가장 긴 레코드보다 크게


def pump(seconds):
    """JV-Link는 다운로드를 창 메시지로 진행하므로 기다리는 동안 메시지를 처리해 준다."""
    end = time.time() + seconds
    while time.time() < end:
        pythoncom.PumpWaitingMessages()
        time.sleep(0.05)


def jv_init():
    jv = win32com.client.Dispatch("JVDTLab.JVLink")
    rc = jv.JVInit("UNKNOWN")
    if rc != 0:
        sys.exit(f"JVInit 실패 {rc}")
    return jv


def read_all(jv, sink):
    """JVRead를 EOF(0)까지 돌린다. -1은 파일 전환, -3은 다운로드 중."""
    n = 0
    while True:
        rc, buff, _size, _fname = jv.JVRead("", BUF, "")
        if rc > 0:
            sink(buff.rstrip("\r\n\x00"))
            n += 1
        elif rc == 0:
            return n
        elif rc == -1:
            continue
        elif rc == -3:
            pump(0.5)
        else:
            raise RuntimeError(f"JVRead {rc}")


def cmd_races(args):
    os.makedirs(OUT, exist_ok=True)
    jv = jv_init()
    rc, readcount, dlcount, last = jv.JVOpen("RACE", args.from_, 1, 0, 0, "")
    print(f"JVOpen rc={rc} files={readcount} download={dlcount} last={last}")
    if rc < 0:
        sys.exit(f"JVOpen 실패 {rc}")
    while dlcount and (st := jv.JVStatus()) < dlcount:
        if st < 0:
            sys.exit(f"JVStatus 오류 {st}")
        print(f"  다운로드 {st}/{dlcount}", flush=True)
        pump(5)
    keep = {"RA", "SE", "HR"}
    path = os.path.join(OUT, f"race_{args.from_[:8]}.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        n = read_all(jv, lambda r: f.write(r + "\n") if r[:2] in keep else None)
    jv.JVClose()
    print(f"레코드 {n}건 읽음 -> {path}")


def race_keys():
    """race_*.txt의 RA 레코드에서 YYYYMMDDJJKKHHRR 키(바이트 12~27)를 뽑는다."""
    keys = set()
    for name in os.listdir(OUT):
        if name.startswith("race_"):
            with open(os.path.join(OUT, name), encoding="utf-8") as f:
                for line in f:
                    if line.startswith("RA"):
                        keys.add(line[11:27])  # 1~27바이트는 ASCII라 문자 위치 = 바이트 위치
    return sorted(keys)


def fetch(jv, spec, key):
    rc = jv.JVRTOpen(spec, key)
    if rc == -1:  # 해당 데이터 없음
        return []
    if rc < 0:
        raise RuntimeError(f"JVRTOpen {spec} {key} -> {rc}")
    rows = []
    try:
        read_all(jv, rows.append)
    finally:
        jv.JVClose()
    return rows


def cmd_odds(args):
    jv = jv_init()
    keys = race_keys()
    print(f"경주 {len(keys)}개")
    for spec in args.specs.split(","):
        d = os.path.join(OUT, spec)
        os.makedirs(d, exist_ok=True)
        done = set(x[:-4] for x in os.listdir(d))
        todo = [k for k in keys if k not in done]
        print(f"{spec}: 남은 {len(todo)}개")
        for i, key in enumerate(todo, 1):
            rows = fetch(jv, spec, key)
            tmp = os.path.join(d, key + ".tmp")
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                f.writelines(r + "\n" for r in rows)
            os.replace(tmp, os.path.join(d, key + ".txt"))  # 완료된 경주만 .txt
            if i % 50 == 0 or i == len(todo):
                print(f"  {spec} {i}/{len(todo)} {key} {len(rows)}행", flush=True)
            time.sleep(args.wait)


def cmd_probe(args):
    jv = jv_init()
    for spec in ("0B41", "0B42"):
        rows = fetch(jv, spec, args.key)
        print(spec, len(rows), "행")
        for r in rows[:3]:
            print("  ", r[:60])


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("races")
    r.add_argument("--from", dest="from_", default="20251101000000")
    o = sub.add_parser("odds")
    o.add_argument("--specs", default="0B41,0B42")
    o.add_argument("--wait", type=float, default=0.2)
    b = sub.add_parser("probe")
    b.add_argument("--key", required=True)
    a = p.parse_args()
    {"races": cmd_races, "odds": cmd_odds, "probe": cmd_probe}[a.cmd](a)


if __name__ == "__main__":
    main()
