#!/bin/sh
set -eu
export LC_ALL=ko_KR.UTF-8

project_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
analysis_dir="$project_dir/분석"
replay_dir=$(mktemp -d "${TMPDIR:-/tmp}/kra-handoff.XXXXXX")
trap 'rm -rf "$replay_dir"' EXIT

for name in valid_probabilities test_probabilities valid_seoul test_seoul valid_ablations test_ablations
do
    gzip -dc "$analysis_dir/ml_holdout/$name.csv.gz" > "$replay_dir/$name.csv"
done

cd "$analysis_dir"
Rscript compare_policy.R "$replay_dir" roi_holdout/test_2026_labels.csv.gz

for name in test_models test_policy test_calibration locked_all band_shifts_all
do
    cmp "$replay_dir/$name.csv" "$analysis_dir/ml_holdout/$name.csv"
done

Rscript audit_calibration.R roi_holdout "$replay_dir/previous_calibration.csv"
cmp "$replay_dir/previous_calibration.csv" "$analysis_dir/roi_holdout/selected_calibration.csv"
printf '%s\n' '최신 모델 성능·손익·배당대 보정·고정 규칙, 이전 후보 보정표 재현 확인'
