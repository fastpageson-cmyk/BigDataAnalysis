"""Fetch public race-result reports from the KRA archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time
from urllib.parse import urljoin
from urllib.request import urlopen

ARCHIVE = "https://race.kra.co.kr/dbdata/textDataList.do?Act=12&Sub=1&meet={track}&fileType={file_type}&siteFlag=company"


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=20) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--track", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--start", default="20240101")
    parser.add_argument("--end", default="20261122")
    parser.add_argument("--workouts", action="store_true", help="daily workout reports (dacom55)")
    parser.add_argument("--medical", action="store_true", help="runners' vet records and equipment (dacom71)")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    file_type = b"dacom55" if args.workouts else b"dacom71" if args.medical else b"dacom11"
    file_link = re.compile(rb'href="([^"]*/fileDownLoad\.do\?[^"]*?(\d{8})' + file_type + rb'\.rpt[^"]*)"')
    archive_url = ARCHIVE.format(track=args.track, file_type=file_type.decode())

    links = {}
    seen = set()
    page = 1
    with ThreadPoolExecutor(max_workers=4) as pool:
        width = 4 if args.workouts or args.medical else 1
        reached_start = False
        while not reached_start:
            urls = [f"{archive_url}&pageIndex={index}" for index in range(page, page + width)]
            for body in pool.map(fetch, urls):
                matches = [(date.decode(), link.decode()) for link, date in file_link.findall(body)]
                dates = tuple(date for date, _ in matches)
                if not dates and links:  # ran past the oldest page of the archive
                    reached_start = True
                    break
                if not dates or dates in seen:
                    raise RuntimeError(f"Archive pagination failed on page {page}")
                seen.add(dates)
                links.update((date, link) for date, link in matches if args.start <= date <= args.end)
                if min(dates) <= args.start or len(dates) < 10:
                    reached_start = True
                    break
                page += 1
    if not links:
        raise RuntimeError("The archive returned no reports for the requested dates.")

    def save(item):
        date, link = item
        path = args.destination / f"{date}.rpt"
        if path.exists():
            return
        body = fetch(urljoin(archive_url, link.replace("&amp;", "&")))
        marker = "조교" if args.workouts else "장구" if args.medical else "경주"
        if marker.encode("cp949") not in body[:2048]:
            return date  # some old archive entries are not race reports; skip and list them
        path.write_bytes(body)

    with ThreadPoolExecutor(max_workers=4) as pool:
        bad = sorted(filter(None, pool.map(save, sorted(links.items()))))
    good = sorted(set(links) - set(bad))
    (args.destination / "dates.txt").write_text("\n".join(good) + "\n")
    print(f"Received {len(good)} reports, {min(good)}–{max(good)}." + (f" Skipped {len(bad)}: {' '.join(bad)}" if bad else ""))


if __name__ == "__main__":
    main()
