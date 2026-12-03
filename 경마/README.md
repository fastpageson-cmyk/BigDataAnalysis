# 경마 분석

## 최종 발표용 (2026-12-01~, 12/11 발표)

**데이터는 저장소에 없다. 먼저 `sh 데이터_받기.sh`로 받는다([데이터_받기.md](데이터_받기.md)).**

**과제 제출·발표는 [최종발표/](최종발표/)만 보면 된다.** 순서: [사전계획](최종발표/00_사전계획.md) → [결과](최종발표/결과.md) → [제출자료(원자료·정제 로그·AI 활용 로그·기여도)](최종발표/제출자료_원자료·정제로그·AI활용로그·기여도.md) → [남은 일](최종발표/남은일.md).

- 본 모델: 앙상블 4. 테스트 2023~2026에서 단승 시장보다 정확(로그 손실 −0.038), 단순 규칙 세후 +27.9%(95% 구간 +18~+38%, 확정 배당 기준).
- 제출용 재실행: [Colab에서 바로 열기](https://colab.research.google.com/github/fastpageson-cmyk/BigDataAnalysis/blob/main/%EA%B2%BD%EB%A7%88/%EC%B5%9C%EC%A2%85%EB%B0%9C%ED%91%9C/07%EC%A1%B0_%EA%B2%BD%EB%A7%88%EB%8B%A8%EC%8A%B9%EC%8B%9C%EC%9E%A5_Colab_%EC%9E%AC%ED%98%84.ipynb) → **런타임 → 모두 실행**. (노트북 파일: [최종발표/07조_경마단승시장_Colab_재현.ipynb](최종발표/07조_경마단승시장_Colab_재현.ipynb)) 가공 자료를 검증한 뒤 M2를 재학습하고 저장된 앙상블 4 확률을 재평가한다.

아래는 11/29 이전 탐색 단계 기록이다.

---

## 탐색 단계 (11/29 이전)

**처음 이어받으면 [인수인계.md](인수인계.md)부터 읽으세요.** 최신 분석은 공식 성적표로 한국 경마 단승 예측과 배분 규칙을 비교한 과거 모의실험입니다. 2025년에 고정한 LightGBM 규칙의 2026년 테스트 수익률은 **+59.96%**, 10만 원 시작 기준 순이익은 **16,670원**입니다. 주 단위 재표집 95% 구간에 손실이 포함됐으며, 마감 직전 보이는 배당을 확정배당으로 가정했습니다.

| 위치 | 내용 |
|---|---|
| [인수인계.md](인수인계.md) | 검증 설계, 고정 규칙, 확정된 결과, 남은 과제 |
| [출처와_데이터.md](출처와_데이터.md) | 자료 범위, 원자료 위치와 출처, 결합 키와 정답 열 |
| [분석](분석/) | 원래 코드·보고서·검증 산출물. 보고서 간 상대 링크를 유지 |
| [원자료](원자료/) | 공식 경주성적·서울 조교 압축본, 배당 스냅샷, 11월 28일 공식 표본 |
| [데이터](데이터/) | 최신 전처리 CSV와 과거 LambdaRank 점수 압축본 |
| [실행기록](실행기록/) | 주요 단계의 출력과 최신 학습 로그 |

## 보고서 찾기

1. [서울 프로토타입](분석/검증보고서.md)과 [전국 데이터 확장](분석/확장_검증보고서.md)
2. [단승 환급·세후 손익](분석/단승_손익_검증.md)과 [가변 예산·피처 검증](분석/가변_예산과_피처_검증.md)
3. [선행연구·배당 스냅샷](분석/선행연구와_시점별_배당_검증.md)과 [마감 직전 가정 비교](분석/마감직전_고정_재검증.md)
4. [시간순 홀드아웃과 배분 탐색](분석/수익률_중심_홀드아웃_검증.md)
5. [최신 머신러닝·경마 피처·보정 결과](분석/머신러닝_경마피처_수익률_재검증.md)

## 저장된 예측으로 손익 재현

이 폴더에서 실행합니다. 인터넷, API 키, Python 패키지가 필요 없는 단계입니다. R로 동결된 확률과 별도 정답을 다시 결합해 기존 보정표 및 최신 수익표를 검증합니다.

```sh
sh 재현.sh
```

결과를 자세히 보려면 [최신 모델별 손익](분석/ml_holdout/test_policy.csv), [검증에서 고정한 규칙](분석/ml_holdout/locked_all.csv), [신규 배당대별 보정표](분석/ml_holdout/test_calibration.csv)를 읽으세요.

## 전진 검증 (2026-11-23 이후)

[사전등록](분석/forward/사전등록.md)에 고정한 규칙을 새 경주에 적용합니다. 인터넷과 `.venv`가 필요합니다. 기본은 어제까지입니다.

```sh
sh 전진검증.sh
```

## 원자료부터 다시 학습

이 폴더에서 실행합니다. 임시 작업 폴더에서 모델을 재학습하고 검증합니다. 저장된 최신 피처를 그대로 쓰려면 첫 네 줄 대신 `work_dir=$(mktemp -d)`와 `gzip -dc 데이터/features_advanced.csv.gz > "$work_dir/features.csv"`를 실행합니다.

```sh
work_dir=$(mktemp -d)
tar -xzf 원자료/경주성적_2022-2026.tar.gz -C "$work_dir"
tar -xzf 원자료/서울_조교_2022-2026.tar.gz -C "$work_dir"
python3 -B 분석/prepare_extended.py --advanced --workouts-seoul "$work_dir/workouts-seoul" "$work_dir/features.csv" "$work_dir/archive" "$work_dir/archive-2" "$work_dir/archive-3"

python3.11 -m venv "$work_dir/venv"
"$work_dir/venv/bin/python" -m pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$work_dir/venv/bin/python" -B 분석/compare_models.py "$work_dir/features.csv" "$work_dir/ml"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$work_dir/venv/bin/python" -B 분석/compare_models.py "$work_dir/features.csv" "$work_dir/ml" --ablations
Rscript 분석/compare_policy.R "$work_dir/ml" 분석/roi_holdout/test_2026_labels.csv.gz
```

최신 모델 학습에 Python 3.11과 [requirements.txt](requirements.txt)를 썼습니다. 이전 회귀 분석을 재학습할 때는 R의 `survival`이 필요합니다. 체크섬은 이 폴더에서 `shasum -a 256 -c SHA256SUMS.txt`로 확인합니다.
