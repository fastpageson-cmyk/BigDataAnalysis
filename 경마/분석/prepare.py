"""Parse official KRA reports and reproduce the initial Seoul-only prototype."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from itertools import groupby
from pathlib import Path
import re
from statistics import mean, median

TITLE = re.compile(r"^제목\s*:\s*(?:20)?(\d{2})년\s*(\d{2})월\s*(\d{2})일.*?제\s*(\d+)경주", re.M)
CONDITION = re.compile(r"^\((서울|제주|부산|부경|부산경남|영천)\)\s*제\s*\d+일\s+(\d+)\s*M\s+([^\n]+)", re.M)
WEIGHT_RULE = re.compile(r"핸디캡|별정[A-Z]?|마령")
GRADE = re.compile(r"^(?:[국혼제외]?\d등급|[국혼제외]?OPEN)")
WEATHER = re.compile(r"날씨\s*:\s*(.*?)\s*주로\s*:\s*([^\s(]+)\s*(?:\(\s*(\d+)\s*%\s*\))?")
ENTRY = re.compile(r"^\s*(?:(\d+)\s+)?(\d+)\s+(.+?)\s+(\S+)\s+(암|수|거)\s+(\d+)\s+([\d.]+)\s+(.+?)\s*$")
RESULT = re.compile(r"^\s*(?:(\d+)\s+)?(\d+)\s+.+?\s+(\d+)(?:\(\s*([+-]?\s*\d+)\s*\)|([+-]\d+))?\s+(\d+:\d+\.\d+|0)(\s.*|$)")
SECTION = re.compile(r"^\s*(?:(\d+)\s+)?(\d+)\s+((?:\d+:)?\d+\.\d+)\s+(\d+:\d+\.\d+)")
DECIMAL = re.compile(r"\d+\.\d+")
WIN_PAYOUT = re.compile(r"^\s*배당률\s*단\s*:\s*(.*?)\s*연\s*:", re.M)
PAYOUT_RUNNER = re.compile(r"(?:([①-⑳])|\((\d+)\))\s*(\d+\.\d+)")
PASSAGE = re.compile(r"\s*(\d+)\s*-\s*(\d*)\s*-\s*(\d*)\s*-\s*(\d*)\s*-\s*(\d*)\s*-\s*(\d+)\s*$")
LONG_PASSAGE = re.compile(r"\s*(\d+)\s*-\s*(\d*)\s*-\s*(\d*)\s*-\s*(\d*)\s*-\s*(\d*)\s*-\s*(\d*)\s*-\s*(\d+)\s*$")
NON_FINISH = ("주행중지", "실격", "경주중지")
SCRATCH = ("경주제외", "출주취소", "출전제외", "출전취소", "출발제외", "발주제외")


def table(lines, label):
    for idx, line in enumerate(lines):
        compact = "".join(line.split())
        # Reports before about 2015 say 착순 instead of 순위 and draw rules with ─.
        if compact.startswith(("순위마번", "착순마번")) and label in compact:
            rows = []
            for row in lines[idx + 2:]:
                if row.startswith(("--------", "────")):
                    break
                if row.strip():
                    rows.append(row)
            return rows
    raise ValueError(f"table missing: {label}")


def seconds(value):
    if ":" not in value:
        return float(value)
    minutes, remainder = value.split(":")
    return int(minutes) * 60 + float(remainder)


def valid_rank(value):
    return int(value) if value and 0 < int(value) < 90 else None


def parse_races(path, audit, domain=False, advanced=False):
    text = path.read_text(encoding="cp949")
    titles = list(TITLE.finditer(text))
    if not titles:
        raise ValueError(f"No race headers in {path}")
    seen_races = set()
    for i, title in enumerate(titles):
        yy, mm, dd, number = title.groups()
        assert path.stem == "20" + yy + mm + dd
        assert number not in seen_races
        seen_races.add(number)
        audit["race_headers"] += 1
        end = titles[i + 1].start() if i + 1 < len(titles) else len(text)
        block = text[title.end():end]
        condition = CONDITION.search(block)
        if not condition:
            raise ValueError(f"Unrecognized conditions: {path.stem} race {number}")
        track, distance, condition_text = condition.groups()
        track = "부산경남" if track in ("부산", "부경") else track
        rule_match = WEIGHT_RULE.search(condition_text)
        weight_rule = rule_match[0] if rule_match else "기타"
        grade_match = GRADE.search(condition_text)
        grade = grade_match[0] if grade_match else ""
        weather_match = WEATHER.search(block)
        weather, going, moisture = weather_match.groups() if weather_match else ("", "", None)
        moisture = int(moisture) if moisture is not None else None
        day = date(int("20" + yy), int(mm), int(dd))
        entries, results, sections = {}, {}, {}
        lines = block.splitlines()
        passage_pattern = LONG_PASSAGE if "S1F-S8F" in block else PASSAGE
        try:
            entry_lines = table(lines, "부담중량")  # old reports have no 레이팅 column
            result_lines = table(lines, "체중")
            section_lines = table(lines, "단승식")
        except ValueError as error:
            if "경주취소" in block or "경주불성립" in block:
                audit["cancelled_races"] += 1
                continue
            raise ValueError(f"{path.stem} race {number}: {error}") from error
        for line in entry_lines:
            match = ENTRY.fullmatch(line)
            if not match:
                raise ValueError(f"Unparsed entry in {path.stem} race {number}: {line}")
            rank, gate, horse, _, sex, age, weight, remainder = match.groups()
            fields = remainder.split()
            last_field = fields[-1]
            rating = int(last_field) if last_field.isdigit() else None
            assert gate not in entries
            entries[gate] = dict(horse=horse.strip(), jockey=fields[0], trainer=fields[1],
                                 sex=sex, age=int(age), gate=int(gate),
                                 weight=float(weight), rating=rating, rank=valid_rank(rank))
        for line in result_lines:
            match = RESULT.fullmatch(line)
            if not match:
                unfinished = re.match(r"^\s*(?:(9\d)\s+)?(\d+)\s+.+?\s+0\s+(.*)$", line)
                if unfinished and any(word in unfinished[3] for word in SCRATCH + NON_FINISH):
                    gate = unfinished[2]
                    assert gate not in results
                    results[gate] = (None, 0, unfinished[3], 0, 0)
                    continue
                raise ValueError(f"Unparsed result in {path.stem} race {number}: {line}")
            rank, gate, body, change, alternate_change, clock, end_fields = match.groups()
            assert gate not in results
            change = change or alternate_change or "0"
            results[gate] = (valid_rank(rank), seconds(clock), end_fields,
                             int(body), int(change.replace(" ", "")))
        for line in section_lines:
            match = SECTION.match(line)
            if match:
                _, gate, late, early = match.groups()
                assert gate not in sections
                odds = line.split()[-2:]
                if len(odds) != 2 or not all(DECIMAL.fullmatch(item) for item in odds):
                    odds = (None, None)
                else:
                    odds = tuple(float(item) for item in odds)
                sections[gate] = (seconds(early), seconds(late), *odds)
        assert entries.keys() == results.keys(), (path, number)
        runners = []
        if domain:
            payout = WIN_PAYOUT.search(block)
            dividends = {str(ord(mark) - ord("①") + 1) if mark else str(int(number)): float(value)
                         for mark, number, value in PAYOUT_RUNNER.findall(payout[1])} if payout else {}
        for gate, entry in entries.items():
            rank, clock, finish, body, body_change = results[gate]
            assert rank == entry["rank"]
            if rank is None and any(word in finish for word in SCRATCH):
                audit["scratches"] += 1
                continue
            if rank is None and not any(word in finish for word in NON_FINISH):
                raise ValueError(f"Unknown finish status: {path.stem} race {number}, {finish}")
            if rank is None:
                audit["non_finishers"] += 1
            early, late, win_odds, place_odds = sections.get(gate, (None, None, None, None))
            max_early, max_late = (27, 80) if track == "제주" else (25, 60)
            if rank is None or early is None or not 8 <= early <= max_early or not 25 <= late <= max_late:
                early, late = None, None
            runners.append({**entry, "date": day, "race": f"{path.stem}_{number}",
                            "track": track, "distance": int(distance), "weight_rule": weight_rule, "grade": grade,
                            "weather": weather, "going": going, "moisture": moisture,
                            "body": body, "body_change": body_change,
                            "clock": clock if rank is not None and clock > 0 else None,
                            "early": early, "late": late, "win_odds": win_odds, "place_odds": place_odds,
                            "top3": int(rank is not None and rank <= 3)})
            if domain:
                runners[-1]["official_win_dividend"] = dividends.get(gate) if rank == 1 else None
            if advanced:
                passage = passage_pattern.search(finish) if rank is not None else None
                runners[-1]["passage"] = tuple(int(v) if v else None for v in passage.groups()) if passage else None
        if len(runners) < 5 or sum(row["top3"] for row in runners) != 3:
            audit["excluded_small_or_nonstandard_races"] += 1
            continue
        if len({row["horse"] for row in runners}) != len(runners):
            raise ValueError(f"Duplicate horse name within {path.stem} race {number}")
        audit["eligible_races"] += 1
        audit["eligible_starts"] += len(runners)
        audit["unrated_starts"] += sum(row["rating"] is None for row in runners)
        audit["missing_section_starts"] += sum(row["early"] is None for row in runners)
        yield runners


def racing_context(row, recent, early, starters):
    # Historical residuals are relative to the other runners in the same race.
    # Compare nearby distances on the same going first, shrinking sparse matches.
    matches = [past for past in recent if past["relative_time"] is not None
               and abs(past["distance"] - row["distance"]) <= 200]
    weighted = [(past["relative_time"], (1 if past["distance"] == row["distance"] else .5)
                 * (1 if past["wet"] == is_wet(row["going"]) else .35)) for past in matches]
    context_speed = sum(value * w for value, w in weighted) / (sum(w for _, w in weighted) + 2)
    bodies = [past["body"] for past in recent if past["body"] > 0]
    typical_body = median(bodies) if bodies else row["body"]
    pressure = (sum(speed > .15 for speed in starters) - int(early > .15)) / (len(starters) - 1)
    late = [past["relative_late"] for past in recent if past["relative_late"] is not None]
    closing = -sum(late) / (len(late) + 2)
    return dict(
        pace_pressure_early=early * pressure,
        pace_pressure_late=closing * pressure,
        pace_outer_early=early * (row["gate"] / row["max_gate"] - .5),
        matched_context_speed=context_speed,
        matched_context_n=sum(w for _, w in weighted),
        carried_body_pct=100 * row["weight"] / typical_body if typical_body > 0 else 0,
        weight_vs_prior=row["weight"] - recent[-1]["weight"] if recent else 0,
        body_vs_typical=100 * (row["body"] / typical_body - 1) if min(typical_body, row["body"]) > 0 else 0,
    )


def daily_par(row, pars):
    base, grade, going = par_keys(row)
    total, count = pars[base]
    if not count:
        return None, None
    overall = total / count
    subtotal, subcount = pars[grade]
    by_class = (subtotal + 12 * overall) / (subcount + 12)
    subtotal, subcount = pars[going]
    conditions = (subtotal + 8 * by_class) / (subcount + 8)
    return by_class - conditions, conditions


def par_keys(row):
    return ((row["distance"],), (row["distance"], row["grade"]),
            (row["distance"], row["grade"], row["moisture"] // 4 if row["moisture"] is not None else -1))


def racing_style(past):
    runs = [v["style"] for v in past if v["style"] is not None]
    fields = [sum(values) / (len(runs) + 2) for values in zip(*runs)] if runs else [0.] * 5
    return (*fields, len(runs))


def advanced_context(row, recent, styles, position, day, workouts):
    front, steady, fade, closer, gain, known = styles[position]
    front_pressure = (sum(s[0] > .35 for s in styles) - int(front > .35)) / (len(styles) - 1)
    rest = (day - recent[-1]["date"]).days if recent else 0
    second = len(recent) > 1 and (recent[-1]["date"] - recent[-2]["date"]).days >= 60 and 0 < rest <= 45
    grade = grade_number(row["grade"]) or (0 if "OPEN" in row["grade"] else None)
    old_grade = recent[-1]["class_level"] if recent else None
    changed = old_grade - grade if old_grade is not None and grade is not None else 0
    def prior_mean(name, matching=False):
        values = [r[name] for r in recent if r[name] is not None and
                  (not matching or abs(r["distance"] - row["distance"]) <= 200)]
        return sum(values) / (len(values) + 2)
    return dict(
        speed_class_par=prior_mean("speed_class_par"), speed_distance_par=prior_mean("speed_class_par", True),
        speed_common_par=prior_mean("speed_common_par"), prior_class_level=prior_mean("class_quality"),
        corner_front=front, corner_hold=steady, corner_fade=fade, corner_closer=closer,
        corner_gain=gain, corner_n=known, corner_pressure=front_pressure,
        lead_pressure=front * front_pressure, chase_pressure=closer * front_pressure,
        wide_leader=front * row["gate"] / row["max_gate"],
        promotion=changed > 0, promotion_weight=changed * (row["weight"] - recent[-1]["weight"]) if recent else 0,
        first_after_layoff=rest >= 60, second_after_layoff=second,
        **(workouts.features(day, row) if workouts is not None else {}),
    )


def build_features(races, audit, extended=False, domain=False, advanced=False, workouts=None):
    history = defaultdict(list)
    jockey_results = defaultdict(list)
    trainer_results = defaultdict(list)
    pair_results = defaultdict(list)
    elo_scores = defaultdict(float)
    pars = defaultdict(lambda: (0., 0))
    for day, daily_races in groupby(races, key=lambda race: race[0]["date"]):
        updates = []
        jockey_updates = []
        trainer_updates = []
        pair_updates = []
        elo_changes = []
        par_updates = []
        for runners in daily_races:
            n = len(runners)
            if domain:
                recent_by_horse = [history[row["horse"]][-5:] for row in runners]
                early_by_horse = [[past["relative_early"] for past in recent
                                   if past["relative_early"] is not None] for recent in recent_by_horse]
                starters = [-sum(early) / (len(early) + 2) for early in early_by_horse]
                max_gate = max(row["gate"] for row in runners)
            if advanced:
                styles = [racing_style(recent) for recent in recent_by_horse]
            horse_elos = [elo_scores[row["horse"]] for row in runners] if extended else []
            elo_mean = mean(horse_elos) if extended else 0
            ratings = [row["rating"] for row in runners if row["rating"] is not None]
            avg_rating = mean(ratings) if ratings else 0
            odds = [row["win_odds"] for row in runners]
            implied_total = (sum(1 / value for value in odds)
                             if extended and all(value is not None and value >= 1 for value in odds)
                             else 0)
            for position, row in enumerate(runners):
                prior = history[row["horse"]]
                recent = prior[-5:]
                same_distance = [past for past in prior if past["distance"] == row["distance"]][-5:]
                speed = [past["relative_time"] for past in recent if past["relative_time"] is not None]
                matched_speed = [past["relative_time"] for past in same_distance if past["relative_time"] is not None]
                sections = [past for past in recent if past["relative_early"] is not None]
                matched_sections = [past for past in same_distance if past["relative_early"] is not None]
                exact_distance_strength = len(matched_speed) / (len(matched_speed) + 2)
                recent_speed = mean(speed) if speed else 0
                matched_speed_shift = exact_distance_strength * (mean(matched_speed) - recent_speed) if matched_speed else 0
                recent_late = mean(item["relative_late"] for item in sections) if sections else 0
                late_shift = (len(matched_sections) / (len(matched_sections) + 2)
                              * (mean(item["relative_late"] for item in matched_sections) - recent_late)
                              if matched_sections else 0)
                audit["no_local_history_starts"] += int(not prior)
                features = dict(
                    date=day.isoformat(), race=row["race"], gate=row["gate"], top3=row["top3"],
                    sex=row["sex"], age=row["age"], weight=row["weight"], n=n,
                    distance=row["distance"], weight_rule=row["weight_rule"],
                    rating=row["rating"] if row["rating"] is not None else "",
                    rating_rel=row["rating"] - avg_rating if row["rating"] is not None else 0,
                    unrated=int(row["rating"] is None), history_n=len(recent),
                    rest_days=min((day - recent[-1]["date"]).days, 365) if recent else 0,
                    last_finish=recent[-1]["finish"] if recent else .5,
                    recent_finish=mean(past["finish"] for past in recent) if recent else .5,
                    recent_speed=recent_speed, matched_speed_shift=matched_speed_shift,
                    speed_n=len(speed), recent_early=mean(item["relative_early"] for item in sections) if sections else 0,
                    recent_late=recent_late, matched_late_shift=late_shift, section_n=len(sections),
                )
                if extended:
                    fitness_days = [(day - past["date"]).days for past in reversed(prior)]
                    wet = is_wet(row["going"])
                    same_going = [past["finish"] for past in recent if past["wet"] == wet and wet is not None]
                    jockey_form = [top3 for run_date, top3 in jockey_results[row["jockey"]]
                                   if (day - run_date).days <= 90]
                    trainer_form = [top3 for run_date, top3 in trainer_results[row["trainer"]]
                                    if (day - run_date).days <= 90]
                    pair_form = pair_results[(row["horse"], row["jockey"])][-8:]
                    finish = [past["finish"] for past in recent]
                    usual_finish = mean(finish) if finish else .5
                    past_markets = [past for past in recent if past["market"] is not None]
                    current_grade = grade_number(row["grade"])
                    prior_grade = recent[-1]["grade"] if recent else None
                    features.update(
                        race=row["track"] + "_" + row["race"], track=row["track"],
                        weather=row["weather"], going=row["going"], moisture=row["moisture"], grade=row["grade"],
                        wet=int(wet is True), going_known=int(wet is not None),
                        body=row["body"], body_change=row["body_change"],
                        won=int(row["rank"] == 1), finish_rank=row["rank"],
                        finish_seconds=row["clock"], first_200_seconds=row["early"], last_600_seconds=row["late"],
                        win_odds=row["win_odds"], place_odds=row["place_odds"],
                        n30=sum(days <= 30 for days in fitness_days),
                        n60=sum(days <= 60 for days in fitness_days),
                        n90=sum(days <= 90 for days in fitness_days),
                        form_trend=(finish[-1] - mean(finish[:-1])) if len(finish) > 1 else 0,
                        going_fit=(sum(same_going) - len(same_going) * features["recent_finish"])
                                  / (len(same_going) + 3),
                        jockey_form=(sum(jockey_form) + 9) / (len(jockey_form) + 30),
                        trainer_form=(sum(trainer_form) + 9) / (len(trainer_form) + 30),
                        pair_form_shift=(sum(pair_form) - len(pair_form) * usual_finish) / (len(pair_form) + 3),
                        grade_shift=(current_grade - prior_grade) if current_grade and prior_grade else 0,
                        distance_shift=(row["distance"] - recent[-1]["distance"]) if recent else 0,
                        past_market_n=len(past_markets),
                        past_market_p=(sum(past["market"] for past in past_markets) + 0.2)
                                      / (len(past_markets) + 2),
                        past_market_residual=(sum(past["won"] - past["market"] for past in past_markets)
                                              / (len(past_markets) + 3)),
                        elo_rel=elo_scores[row["horse"]] - elo_mean,
                    )
                if domain:
                    features["official_win_dividend"] = row["official_win_dividend"]
                    features.update(racing_context({**row, "max_gate": max_gate}, recent,
                                                   starters[position], starters))
                if advanced:
                    features.update(advanced_context({**row, "max_gate": max_gate}, recent, styles,
                                                     position, day, workouts))
                yield features
            # Use the completed race only for future dates. Race-median centring
            # gives sectionals relative to the same conditions and opponents.
            available = [(row["early"], row["late"]) for row in runners if row["early"] is not None]
            early_center, late_center = (map(median, zip(*available)) if available else (None, None))
            clocks = [row["clock"] for row in runners if row["clock"] is not None]
            clock_center = median(clocks)
            if advanced:
                going_offset, class_par = daily_par(runners[0], pars)
                track_par = pars[par_keys(runners[0])[0]]
                par_updates.append((par_keys(runners[0]), 1000 * clock_center / runners[0]["distance"]))
            for row in runners:
                adjusted_finish = ((row["rank"] or n) - 1) / (n - 1)
                updates.append((row["horse"], dict(
                    date=day, distance=row["distance"],
                    weight=row["weight"], body=row["body"],
                    finish=adjusted_finish,
                    relative_time=(row["clock"] - clock_center) * 1000 / row["distance"] if row["clock"] is not None else None,
                    relative_early=row["early"] - early_center if row["early"] is not None else None,
                    relative_late=row["late"] - late_center if row["late"] is not None else None,
                    wet=is_wet(row["going"]),
                    grade=grade_number(row["grade"]),
                    market=(1 / row["win_odds"] / implied_total) if implied_total else None,
                    won=int(row["rank"] == 1),
                )))
                if advanced:
                    rank_path = row["passage"]
                    style = None
                    if rank_path:
                        start = (rank_path[0] - 1) / (n - 1)
                        turn = (next((v for v in reversed(rank_path[1:-1]) if v), rank_path[-1]) - 1) / (n - 1)
                        style = (start <= .25, start <= .25 and adjusted_finish <= .35,
                                 start <= .25 and adjusted_finish - min(turn, start) >= .25,
                                 start >= .5 and turn - adjusted_finish >= .20, turn - adjusted_finish)
                    speed = 1000 * row["clock"] / row["distance"] if row["clock"] else None
                    level = grade_number(row["grade"])
                    if level is None and "OPEN" in row["grade"]:
                        level = 0
                    updates[-1][1].update(
                        style=style, class_level=level, class_quality=7 - level if level is not None else None,
                        speed_class_par=speed - class_par if speed is not None and class_par is not None else None,
                        speed_common_par=(speed + going_offset - track_par[0] / track_par[1]
                                          if speed is not None and going_offset is not None else None),
                    )
                if extended:
                    jockey_updates.append((row["jockey"], row["top3"]))
                    trainer_updates.append((row["trainer"], row["top3"]))
                    pair_updates.append(((row["horse"], row["jockey"]), adjusted_finish))
                    own_elo = elo_scores[row["horse"]]
                    expected = sum(1 / (1 + 10 ** ((other - own_elo) / 400))
                                   for other in horse_elos) - .5
                    own_rank = row["rank"] or n + 1
                    observed = sum(1 if own_rank < (other["rank"] or n + 1)
                                   else .5 if own_rank == (other["rank"] or n + 1) else 0
                                   for other in runners) - .5
                    elo_changes.append((row["horse"], 32 * (observed - expected) / (n - 1)))
        for horse, result in updates:
            history[horse].append(result)
        for jockey, top3 in jockey_updates:
            jockey_results[jockey].append((day, top3))
        for trainer, top3 in trainer_updates:
            trainer_results[trainer].append((day, top3))
        for pair, finish in pair_updates:
            pair_results[pair].append(finish)
        for horse, change in elo_changes:
            elo_scores[horse] += change
        for keys, pace in par_updates:
            for key in keys:
                total, count = pars[key]
                pars[key] = total + pace, count + 1


def is_wet(going):
    if going in {"다습", "포화", "불량"}:
        return True
    if going in {"건조", "양호"}:
        return False
    return None


def grade_number(grade):
    match = re.search(r"\d", grade)
    return int(match[0]) if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dates = (args.archive / "dates.txt").read_text().splitlines()
    assert dates == sorted(set(dates))
    audits = defaultdict(Counter)
    races = (race for day in dates
             for race in parse_races(args.archive / f"{day}.rpt", audits[day[:4]]))
    history_audit = Counter()
    rows = build_features(races, history_audit)
    first = next(rows)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    print(f"Reports: {len(dates)}")
    for year, audit in sorted(audits.items()):
        print(year, dict(audit))
    print(dict(history_audit))


if __name__ == "__main__":
    main()
