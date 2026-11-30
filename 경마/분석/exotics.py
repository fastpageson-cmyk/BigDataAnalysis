"""Extract every bet type's dividends, pool sales and the full quinella odds table from KRA reports.

Output rows (long format):
  kind=quinella_odds : final quinella odds for every pair (a<b), known for all pairs before settlement
  kind=<type>_paid   : official dividend of each paying combination (win, place, quinella, exacta,
                       quinella_place, trio, trifecta)
  kind=pool          : pool sales in won per bet type
"""
import argparse
import csv
from pathlib import Path
import re

TITLE = re.compile(r"^제목\s*:\s*(?:20)?(\d{2})년\s*(\d{2})월\s*(\d{2})일.*?제\s*(\d+)경주", re.M)  # same as prepare.py
TRACK = re.compile(r"\((서울|제주|부산|부경|부산경남|영천)\)")
PAIR = re.compile(r"(\d+)-\s*(\d+):?\s+([\d.]+)")  # Jeju writes "7- 9:   182.0"
CIRCLED = {chr(0x2460 + i): i + 1 for i in range(20)}
PAID = {"단": "win", "연": "place", "복": "quinella", "쌍": "exacta",
        "복연": "quinella_place", "삼복": "trio", "삼쌍": "trifecta"}
POOLS = {"단식": "win", "연식": "place", "복식": "quinella", "복연": "quinella_place",
         "쌍식": "exacta", "삼복": "trio", "삼쌍": "trifecta"}
# "단: ③2.6" or "복연: ③⑧1.9 ③⑨3.0" ; old reports put a space after the label or the horses.
PAID_ITEM = re.compile(r"((?:[①-⑳]\s*)+)([\d,]+\.\d)")
LABEL = re.compile(r"(삼쌍|삼복|복연|단|연|복|쌍)식?\s*:")  # old Jeju: 단식:, 연식:


def races(path):
    text = path.read_text(encoding="cp949", errors="replace")
    titles = list(TITLE.finditer(text))
    for i, title in enumerate(titles):
        yy, mm, dd, number = title.groups()
        block = text[title.end(): titles[i + 1].start() if i + 1 < len(titles) else len(text)]
        track = TRACK.search(block)
        yield f"20{yy}-{mm}-{dd}", track[1] if track else "", int(number), block


def parse(block):
    rows = []
    if "(복승식 배당률)" in block:
        table = re.split(r"\n\s*(?:-{5,}|─{5,})", block.split("(복승식 배당률)", 1)[1], maxsplit=1)[0]
        for a, b, odds in PAIR.findall(table):
            a, b, odds = int(a), int(b), float(odds)
            if a and b and odds > 0:
                rows.append(("quinella_odds", f"{min(a, b)}-{max(a, b)}", odds))
    sales = block.split("매출액", 1)[1] if "매출액" in block else ""
    sales = re.split(r"\n배당률", sales, maxsplit=1)[0]
    for label, amount in re.findall(r"(단식|연식|복식|복연|쌍식|삼복|삼쌍)\s*:\s*([\d,]+)", sales):
        rows.append(("pool", POOLS[label], float(amount.replace(",", ""))))
    paid = re.split(r"\n배당률", block, maxsplit=1)
    if len(paid) == 2:
        paid = paid[1]
        paid = re.split(r"\n\s*-{5,}|\n─", paid, maxsplit=1)[0]
        marks = list(LABEL.finditer(paid))
        for j, mark in enumerate(marks):
            segment = paid[mark.end(): marks[j + 1].start() if j + 1 < len(marks) else len(paid)]
            segment = re.split(r"\s(?:4F|3F|주로):", segment)[0]
            for horses, value in PAID_ITEM.findall(segment):
                combo = "-".join(str(CIRCLED[h]) for h in horses if h in CIRCLED)
                rows.append((PAID[mark[1]] + "_paid", combo, float(value.replace(",", ""))))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("archives", type=Path, nargs="+")
    args = ap.parse_args()
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["date", "track", "race_no", "kind", "combo", "value"])
        count = 0
        for archive in args.archives:
            for path in sorted(archive.glob("*.rpt")):
                for day, track, number, block in races(path):
                    track = "부산경남" if track in ("부산", "부경") else track
                    for row in parse(block):
                        writer.writerow([day, track, number, *row])
                    count += 1
    print(f"{count} races → {args.output}")


if __name__ == "__main__":
    main()
