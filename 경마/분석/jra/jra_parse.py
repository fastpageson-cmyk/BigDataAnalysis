"""jra_collect.py가 VM에서 저장한 O1·O2 원문을 긴 형식 CSV로 바꾼다 (Mac에서 실행).

바이트 위치는 JV-Data 사양서 4.9.0.1 「7. オッズ1(単複枠)」「8. オッズ2(馬連)」 기준(1부터 센 위치 - 1).
원문은 UTF-8로 저장돼 있으므로 raw()로 원바이트로 되돌려 바이트 단위로 자른다.

사용: python jra_parse.py <out 폴더> <저장 폴더>
"""
import codecs
import csv
import os
import sys


def _passthrough(err):
    """cp1252에 없는 0x81·0x8D·0x8F·0x90·0x9D는 Windows가 같은 번호 문자로 넘긴다."""
    return bytes(ord(c) for c in err.object[err.start:err.end]), err.end


codecs.register_error("jv_passthrough", _passthrough)


def raw(s):
    """저장된 문자열을 JV-Data 원바이트(Shift-JIS)로 되돌린다. 영문 Windows의 JVRead는 Shift-JIS 바이트를
    시스템 코드페이지 cp1252로 풀어서 넘기므로 cp1252로 다시 인코딩한다."""
    return s.encode("cp1252", errors="jv_passthrough")


def num(b, scale=10):
    """'0123' -> 12.3. 공백·'----'(발매 전 취소)·'****'(발매 후 취소)·'0000'(무투표)은 None."""
    s = b.decode("ascii")
    if not s.strip() or not s.isdigit() or int(s) == 0:
        return None
    return int(s) / scale


def head(b):
    return {
        "race_key": b[11:27].decode(),     # YYYYMMDDJJKKHHRR
        "announce": b[27:35].decode(),     # 発表月日時分 MMDDhhmm
        "kubun": b[2:3].decode(),          # 1 중간 2 전날 최종 3 최종 4 확정 5 확정(월)
        "made": b[3:11].decode(),
        "n_reg": b[35:37].decode(),
        "n_run": b[37:39].decode(),
    }


def parse_o1(b):
    h = head(b)
    h["win_pool"] = num(b[927:938], 1)     # 단위 100엔
    h["place_pool"] = num(b[938:949], 1)
    rows = []
    for i in range(28):
        w = b[43 + 8 * i: 51 + 8 * i]
        p = b[267 + 12 * i: 279 + 12 * i]
        if not w[:2].strip():
            continue
        rows.append({**h, "umaban": int(w[:2]),
                     "win_odds": num(w[2:6]), "win_rank": w[6:8].decode().strip(),
                     "place_min": num(p[2:6]), "place_max": num(p[6:10])})
    return rows


def parse_o2(b):
    h = head(b)
    h["quinella_pool"] = num(b[2029:2040], 1)
    rows = []
    for i in range(153):
        q = b[40 + 13 * i: 53 + 13 * i]
        if not q[:4].strip():
            continue
        rows.append({**h, "pair": q[:2].decode() + "-" + q[2:4].decode(),
                     "quinella_odds": num(q[4:10]), "quinella_rank": q[10:13].decode().strip()})
    return rows


def convert(src_dir, dst, parser, rid, length):
    n_bad = 0
    with open(dst, "w", newline="", encoding="utf-8") as fo:
        w = None
        for name in sorted(os.listdir(src_dir)):
            if not name.endswith(".txt"):
                continue
            with open(os.path.join(src_dir, name), encoding="utf-8") as fi:
                for line in fi:
                    b = raw(line.rstrip("\n"))
                    if not b.startswith(rid.encode()):
                        continue
                    if len(b) < length - 2:   # CR/LF 제외 길이
                        n_bad += 1
                        continue
                    for r in parser(b):
                        if w is None:
                            w = csv.DictWriter(fo, fieldnames=list(r))
                            w.writeheader()
                        w.writerow(r)
    print(f"{dst}: 길이 부족 레코드 {n_bad}건 제외")


def main(out, save):
    os.makedirs(save, exist_ok=True)
    convert(os.path.join(out, "0B41"), os.path.join(save, "jra_win_place_ts.csv"), parse_o1, "O1", 962)
    convert(os.path.join(out, "0B42"), os.path.join(save, "jra_quinella_ts.csv"), parse_o2, "O2", 2042)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
