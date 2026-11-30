"""Audit indicative-odds JSON against official final win odds."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import quantiles

VENUES = {"서울": "SEOUL", "제주": "JEJU", "부산경남": "BUSAN"}
PANELS = ("T8", "T3", "CLOSE")


def official_books(file):
    races = defaultdict(dict)
    missing = set()
    with file.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            venue = VENUES.get(row["track"])
            if venue is None:
                continue
            _, day, number = row["race"].rsplit("_", 2)
            key = (day, f"{venue}_{int(number):02}")
            if not row["win_odds"]:
                missing.add(key)
                continue
            races[key][str(int(row["gate"]))] = float(row["win_odds"])
    for key in missing:
        races.pop(key, None)
    return races


def compare(books, directory):
    changes = {name: defaultdict(list) for name in PANELS}
    confirmed = set()
    matched_races = set()
    for raw in sorted(directory.glob("*.json")):
        for name, panel in json.loads(raw.read_text()).items():
            key = raw.stem, name
            if key not in books:
                continue
            matched_races.add(key)
            official = books[key]
            for label in PANELS:
                displayed = panel.get(label, {})
                if set(displayed) != set(official):
                    continue
                if any(not isinstance(odds, (int, float)) or not math.isfinite(odds) or odds < 1
                       for odds in displayed.values()):
                    continue
                if not 1.17 <= sum(1 / odds for odds in displayed.values()) <= 1.35:
                    continue
                changes[label][key] = [official[gate] / odds - 1 for gate, odds in displayed.items()]
                if label == "CLOSE" and all(abs(official[gate] - odds) <= .11 for gate, odds in displayed.items()):
                    confirmed.add(key)
    return changes, confirmed, matched_races


def describe(label, groups):
    values = [abs(delta) for deltas in groups.values() for delta in deltas]
    if len(values) < 2:
        print(label, "races", len(groups), "horses", len(values))
        return
    points = quantiles(values, n=100, method="inclusive")
    print(label, "races", len(groups), "horses", len(values),
          "median abs %", round(100 * points[49], 2), "90th pct abs %", round(100 * points[89], 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_csv", type=Path)
    parser.add_argument("snapshots", type=Path)
    args = parser.parse_args()
    changes, confirmed, matched = compare(official_books(args.official_csv), args.snapshots)
    print("Matched official races", len(matched), "| source close within 0.1 for full field", len(confirmed))
    for name, groups in changes.items():
        describe(name, groups)
    describe("T8, only source close-confirmed races",
             {key: rows for key, rows in changes["T8"].items() if key in confirmed})
    print("T-5m/T-2m/T-30s: exact timestamps unavailable in this source; no execution replay.")


if __name__ == "__main__":
    main()
