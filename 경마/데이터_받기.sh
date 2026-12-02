#!/bin/sh
# 저장소에 없는 대용량 데이터를 받아 제자리에 푼다. 경마/ 폴더에서 실행: sh 데이터_받기.sh
# 1) 마사회 자료·가공본·분석 산출물: 이 저장소 GitHub Release(horse-data-v1)
# 2) 홍콩 자료: 원 출처 저장소(nch015/horserace_data)에서 직접
# JRA-VAN·민간 배당 화면은 재배포 불가라 받지 않는다(데이터_받기.md 참고).
set -eu
cd "$(dirname "$0")"

base=https://github.com/fastpageson-cmyk/BigDataAnalysis/releases/download/horse-data-v1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

get() { # url 파일 sha256
    echo "받는 중: $2"
    curl -fL --retry 3 -o "$tmp/$2" "$1"
    echo "$3  $tmp/$2" | shasum -a 256 -c - >/dev/null || { echo "체크섬 불일치: $2" >&2; exit 1; }
}

get "$base/kra_raw.tar.gz" kra_raw.tar.gz 0d46ab2664911efb9828c596cbf5769076756b04faf2284193ce11f988b1859b
get "$base/kra_data.tar" kra_data.tar f3e515d65ff99c70a623bdad06a6bd385fffd6e2f13b60e87d2a48adb14cef34
get "$base/analysis_outputs.tar.gz" analysis_outputs.tar.gz e8c86122d739b0e9a44d48c162f12a4b074fb4d6ed8d11ea01845b6d80fa1e06
for f in kra_raw.tar.gz kra_data.tar analysis_outputs.tar.gz; do tar -xf "$tmp/$f"; done

hk=https://raw.githubusercontent.com/nch015/horserace_data/master/data
mkdir -p 원자료/홍콩_nch015
while read -r sum name; do
    get "$hk/$name" "$name" "$sum"
    mv "$tmp/$name" 원자료/홍콩_nch015/
done <<'EOF'
db098ba72e2d8f98d4cd60697b3edea4e92456a1b88a82b22ae045b448ccd1db all_dividends.csv.gz
b3183ccb1baf0e4a1c6c2655497b4ad7601c0f9d46c236f66b4e78229e7e890f horses.csv.gz
635893af061406697860851c1b509400949360044e16f1573f6d7b84660b8f8e live_odds.csv.gz
eaac71b41de78bf56c66f9ab8301f7729d7018935bf35e63eba33c5090282982 performances.csv.gz
d3b4ae2631e55baee7aa479d29de094a12ae10d9190de7cd99770a679cb4623c races.csv.gz
0f9f528e9c16d6771a239c21904ec0a3d615637cbbade4ec6a1116007079f552 sectional_times.csv.gz
EOF

echo "완료. 다음: 데이터_받기.md의 '실행' 절"
