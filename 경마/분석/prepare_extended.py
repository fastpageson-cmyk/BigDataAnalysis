"""Build expanded, timestamp-safe racing features from the official KRA archives."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

from prepare import build_features, parse_races
from workouts import WorkoutArchive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--domain", action="store_true")
    parser.add_argument("--advanced", action="store_true")
    parser.add_argument("--workouts-seoul", type=Path)
    args = parser.parse_args()
    domain = args.domain or args.advanced
    workouts = WorkoutArchive(args.workouts_seoul) if args.workouts_seoul else None
    tracks = defaultdict(list)
    audits = defaultdict(Counter)
    history = Counter()
    for archive in args.archives:
        dates = (archive / "dates.txt").read_text().splitlines()
        assert dates == sorted(set(dates))
        for day in dates:
            for race in parse_races(archive / f"{day}.rpt", audits[archive.name], domain, args.advanced):
                tracks[race[0]["track"]].append(race)

    writer = None
    for track, races in sorted(tracks.items()):
        tracks[track] = sorted(races, key=lambda race: race[0]["date"])
    keys = [(race[0]["track"], race[0]["race"]) for races in tracks.values() for race in races]
    assert len(keys) == len(set(keys))
    with args.output.open("w", encoding="utf-8", newline="") as output:
        for track, races in sorted(tracks.items()):
            for row in build_features(races, history, extended=True, domain=domain,
                                      advanced=args.advanced, workouts=workouts):
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
            print(track, len(races), sum(map(len, races)))
    for archive, audit in sorted(audits.items()):
        print(archive, dict(audit))
    print(dict(history))


if __name__ == "__main__":
    main()
