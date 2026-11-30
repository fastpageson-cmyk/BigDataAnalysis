#!/bin/sh
# Forward test of the preregistered rules (분석/forward/사전등록.md) from 2026-11-23 to END.
#   sh 전진검증.sh [END]   # END = YYYYMMDD, default yesterday (today's report may be incomplete)
# Needs internet for new KRA reports and .venv from requirements.txt (see README).
set -eu
export LC_ALL=ko_KR.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

project_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$project_dir"
start=20261123
end=${1:-$(date -v-1d +%Y%m%d)}
new=원자료/미사용_경주성적
work=$(mktemp -d "${TMPDIR:-/tmp}/kra-forward.XXXXXX")
trap 'rm -rf "$work"' EXIT

# 1. Official reports after the last seen date (existing files are kept).
python3 -B 분석/collect.py "$new/archive" --track 1 --start $start --end "$end"
python3 -B 분석/collect.py "$new/archive-2" --track 2 --start $start --end "$end"
python3 -B 분석/collect.py "$new/archive-3" --track 3 --start $start --end "$end"
python3 -B 분석/collect.py "$new/workouts-seoul" --workouts --start $start --end "$end"

# 2. Archived history plus the new days, then timestamp-safe features.
tar -xzf 원자료/경주성적_2022-2026.tar.gz -C "$work"
tar -xzf 원자료/서울_조교_2022-2026.tar.gz -C "$work"
for dir in archive archive-2 archive-3 workouts-seoul
do
    for file in "$new/$dir"/*.rpt
    do
        day=$(basename "$file" .rpt)
        [ "$day" -le "$end" ] || continue
        cp "$file" "$work/$dir/"
        echo "$day" >> "$work/$dir/dates.txt"
    done
    sort -u -o "$work/$dir/dates.txt" "$work/$dir/dates.txt"
done
python3 -B 분석/prepare_extended.py --advanced --workouts-seoul "$work/workouts-seoul" "$work/features.csv" \
    "$work/archive" "$work/archive-2" "$work/archive-3" > "$work/prepare.log"

# 3. Frozen model → orders (no results) → settlement.
first=$(echo $start | sed 's/\(....\)\(..\)\(..\)/\1-\2-\3/')
last=$(echo "$end" | sed 's/\(....\)\(..\)\(..\)/\1-\2-\3/')
run=분석/forward/runs/${first}_$last
.venv/bin/python -B 분석/forward.py "$work/features.csv" "$run" --start "$first" --end "$last"
Rscript 분석/forward.R orders "$run"
Rscript 분석/forward.R settle "$run"

# 4. walkforward_win (added 2026-11-29): full 2003– history, rule fixed at the 11/23 start.
full=$work/full
for dir in archive archive-2 archive-3
do
    mkdir -p "$full/$dir"
    for file in 원자료/과거_경주성적/$dir/*.rpt "$work/$dir"/*.rpt
    do
        day=$(basename "$file" .rpt)
        grep -qx "$dir/$day" 원자료/과거_경주성적/파싱실패_제외일.txt && continue
        cp "$file" "$full/$dir/"
        echo "$day" >> "$full/$dir/dates.txt"
    done
    sort -u -o "$full/$dir/dates.txt" "$full/$dir/dates.txt"
done
python3 -B 분석/prepare_extended.py --advanced "$full/features.csv" "$full/archive" "$full/archive-2" "$full/archive-3" > "$work/prepare_full.log"
python3 -B 분석/exotics.py "$full/exotics.csv" "$full/archive" "$full/archive-2" "$full/archive-3"
win_run=분석/forward/runs/walkforward_win_${first}_$last
(cd 분석 && ../.venv/bin/python -B walkforward.py "$full/features.csv" "$full/exotics.csv" "../$win_run" \
    --forward "$first" "$last" --types win)
cross_run=분석/forward/runs/walkforward_win_cross_${first}_$last
(cd 분석 && ../.venv/bin/python -B walkforward.py "$full/features.csv" "$full/exotics.csv" "../$cross_run" \
    --forward "$first" "$last" --types win --cross-pool)
plus_run=분석/forward/runs/walkforward_win_cross_plus_${first}_$last
(cd 분석 && ../.venv/bin/python -B walkforward.py "$full/features.csv" "$full/exotics.csv" "../$plus_run" \
    --forward "$first" "$last" --types win --cross-pool-plus)
# 5. walkforward_win_ens4 (added 2026-11-30): ensemble 4 + track bias, judged from 2026-12-04 only.
ens4_run=""
if [ "$end" -ge 20261204 ]
then
    ens4_run=분석/forward/runs/walkforward_win_ens4_2026-12-04_$last
    (cd 분석 && ../.venv/bin/python -B walkforward.py "$full/features.csv" "$full/exotics.csv" "../$ens4_run" \
        --forward 2026-12-04 "$last" --types win --cross-pool-plus --track-bias \
        --model ensemble:lightgbm_base+xgboost+raceboost+clogit)
fi
printf '%s\n' "결과: $run/results.csv, $win_run/results.csv, $cross_run/results.csv, $plus_run/results.csv${ens4_run:+, $ens4_run/results.csv}"
