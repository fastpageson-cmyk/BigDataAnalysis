"""Join Seoul daily KRA workouts on horse and trainer, strictly before race day."""
from collections import defaultdict
from datetime import datetime, timedelta
import re

WORKOUT_ROW = re.compile(r"^\s*\d+\s+\d+\s*조\(([^)]+)\)\s*(?:\d+\s+)?(.*?)\s+\S+\s+\d+:\d+\s+\d+:\d+\s+(\d+):(\d+)(?:\s+\S+)?\s*$")
ANY_ROW = re.compile(r"^\s*\d+\s+\d+\s*조\(")


class WorkoutArchive:
    def __init__(self, archive):
        self.workouts = {}
        self.matched = self.unparsed = 0
        manifest = (archive / "dates.txt").read_text().splitlines()
        for name in manifest:
            day = datetime.strptime(name, "%Y%m%d").date()
            rows = defaultdict(list)
            report = (archive / f"{name}.rpt").read_text(encoding="cp949")
            for line in report.splitlines():
                match = WORKOUT_ROW.fullmatch(line)
                if match:
                    trainer, horse, h, m = match.groups()
                    rows[(horse.replace(" ", ""), trainer.strip())].append(60 * int(h) + int(m))
                    self.matched += 1
                elif ANY_ROW.match(line):
                    self.unparsed += 1
            self.workouts[day] = rows
        print(f"Workout archive: {len(self.workouts)} days, {self.matched} parsed, {self.unparsed} unresolved rows")

    def features(self, day, runner):
        key = (runner["horse"].replace(" ", ""), runner["trainer"])
        windows = (7, 14)
        features = {}
        for window in windows:
            snapshots = ([self.workouts.get(day - timedelta(days=offset), {}) for offset in range(1, window + 1)]
                         if runner["track"] == "서울" else [])
            sessions = [duration for report in snapshots for duration in report.get(key, [])]
            features[f"workout_count_{window}"] = len(sessions)
            features[f"workout_minutes_{window}"] = sum(sessions)
            features[f"workout_days_available_{window}"] = sum(bool(report) for report in snapshots)
        return features
