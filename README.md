# 어느 브랜드를, 어디에 낼까 — 서울 치킨 가맹점 폐업 분석

AI 기반 비즈니스 데이터 분석(HUFS GBT, 2026-2) 7조 팀 프로젝트.
발표 상황: **50대 예비 창업자가 서울에서 치킨 가맹점을 낸다면, 어떤 브랜드를 어디에 내야 오래 살아남는가.**

처음 보는 사람은 이 순서로 읽으면 됨:
- **[PPT_제작지시서.md](PPT_제작지시서.md): 발표 PPT 제작 지시서(본문 10장, 장별 제목·그림·대본·출처, 채점 기준 대응). Claude에 이 문서와 figures/를 넣어 만든다**
- **[발표보고서_스토리.md](발표보고서_스토리.md): 분석 마감 후 확정한 발표 10장·보고서 목차·인사이트 배치·예상 질문**
- **[팀공유_현황.md](팀공유_현황.md): 팀원용 한 장 요약. 지금까지 한 일, 쓸 수 있는 인사이트, 발표 10장 구성, 제출물 상태, 역할 분담**
0. [분석정리.md](분석정리.md): 결론과 근거를 한 문서로
1. 이 README: 결론, 데이터, 실행 순서
2. [인수인계.md](인수인계.md): 지금 어디까지 왔고 다음에 뭘 할지, 버린 방향과 이유
3. [data/SOURCES.md](data/SOURCES.md): 데이터 출처·이용조건 (모두 공개 데이터)
4. [AI활용로그.md](AI활용로그.md): 날짜별로 AI가 한 일과 사람이 판단한 것 (과제 제출용)

## 두 번째 주제: 한국 경마 단승 시장 분석 ([경마/](경마/))

마사회 공개 성적표(2003~2026)로 단승 확률 모델을 걷기식으로 검증하고, 단승 최종 가격의 비효율을 근거로 마사회 시장 무결성 권고를 만든 프로젝트. **최종 발표(12/11)용 정리는 [경마/최종발표/](경마/최종발표/)에 있다(사전계획·결과·제출자료·남은 일).** 탐색 과정을 이어받는 사람은 [경마/에이전트_인수인계.md](경마/에이전트_인수인계.md)부터 읽는다. 원자료·가공 데이터(약 3.5GB)와 5MB 넘는 파일, JRA-VAN 행 단위 자료는 저장소에 없고, 받는 법은 [경마/출처와_데이터.md](경마/출처와_데이터.md)에 있다.

## 결론 요약

| 질문 | 답 | 근거 (스크립트) |
|---|---|---|
| 프랜차이즈가 개인 치킨집보다 오래 사나 | 예. 3년 실제 폐업 13% vs 35% (OR ≈ 0.3). 표본 정의를 바꿔도 유지 | `chicken_wide.py` |
| 어떤 브랜드가 오래 사나 | 차이 큼. 서울 3년 실제 폐업 교촌 1.1% ~ 멕시카나 36.8%. 전국 이탈률(공정위)도 같은 방향 | `chicken_brand_table.py` |
| 입지로 폐업을 미리 가를 수 있나 | 거의 못 함. 상권 정의 6종·반경 5종·이력 15년·사람/이동 특성 군집·KNN 모두 AUC 0.50–0.54 | `location_units.py`, `location_clusters.py` |
| 입지에서 건질 것 | 저녁 수요가 많은 곳엔 치킨집이 몰림(상관 0.40). 수요가 낮은 동네에선 경쟁 적은 곳 17% vs 많은 곳 34% (p<0.001) | `location_units.py` |
| 브랜드마다 맞는 입지가 있나 | 프랜차이즈는 주거지 상권에서 덜 망함(18% vs 먹자골목 26%, p=0.002). 브랜드별 궁합은 검증하면 대부분 사라짐(교촌이 어디서나 낮은 것만 확인) | `brand_fit.py`, `fit_validate.py` |
| 동 단위 시장은 어떤가 | 서울 치킨집 2021→25년 16% 감소, 매출은 2023년 정점 후 −22%. 동에서 치킨집이 1% 늘면 점포당 매출 −0.64%(포화). 다만 개별 점포 폐업은 동 매출로 못 가름 | `dong_market.py` |
| 수익과 위험을 같이 보면 | 교촌·굽네·60계가 '덜 망하고 많이 파는' 쪽. 창업비가 비싸다고 덜 망하지는 않음(순위상관 −0.14) | `brand_risk_return.py`, `figures/brand_risk_return.png` |
| 입지 변수를 전부 합치면 | 브랜드+면적 AUC 0.674에 입지 20개 변수를 더해도 0.672. 개업 후 주변 변화를 넣은 연 단위 모형도 같음. 직전 가게가 1년 못 버틴 자리만 약한 신호(32% vs 26%) | `location_max.py` |
| 예측 모델이 기준선을 넘나 | 예. 브랜드+면적+브랜드 업력 3변수 로지스틱이 2021–22 개업 평가 AUC 0.700 vs 브랜드 평균 0.655(+0.045, 95% +0.025~+0.065). 위험 상위 20% 폐업 47% vs 하위 8%. 보조지표 36개·상권 매출·변화지표를 더해도 개선 없음 | `model.py`, `indicators.py`, `trdar_test.py` |
| 모델을 바꾸면 더 오르나 | 아니오. 로지스틱 4종·랜덤포레스트·ExtraTrees·GBM·배깅·조사별 스태킹·소프트보팅 모두 평가 AUC 0.697–0.706, 현행 대비 유의한 차이 없음(최고 ExtraTrees +0.006, 95% −0.008~+0.018). 스태킹 가중치는 브랜드 0.78 > 점포 0.58 > 경쟁 0.21 > 수요 0.14 > 상권유형·자리 0.13 | `model_compare.py` |
| 매출(인기)과 폐업을 같이 보면 | 브랜드는 사분면이 80% 유지(① 교촌·bhc·60계). 상권은 폐업률이 기간마다 섞이지만, 앞 기간 매출이 높던 상권이 뒤에 덜 망함(하위 25% 12.0% vs 상위 25% 6.9%, p=0.0001) | `quadrant.py`, `figures/quadrant_trdar.png` |
| 건물·땅값 정보 | 지하 매장이 더 망함(프랜차이즈 26% vs 1층 12%, p=0.009). 공시지가·층·건축물대장·자리 이력을 더해도 예측 AUC +0.009(유의하지 않음). 건물 나이·층수·용도는 효과 없음(건축물대장 85%로 마감) | `parcel_fetch.py`, `parcel_test.py` |
| 몇 년 버티면 안전한가 | 개인은 2–3년차가 고비(연 15%), 5년 넘기면 9–10%로 줄지만 안전 구간은 없음. 프랜차이즈는 연차와 무관하게 브랜드가 위험을 정함 | `survival_threshold.py`, `figures/survival_by_age.png` |
| 브랜드 위험을 미리 알 수 있나 (11/12) | 예. 공정위 올해 이탈률 하위 25% 브랜드의 다음 해 이탈 5.5% vs 상위 25% 26.7%, 다음 해 위험 브랜드 AUC 0.85. 급팽창·본부 재무는 이 위에 더해주는 것 없음 | `brand_signal.py`, `hq_finance.py` |
| 안전한 브랜드로 새로 열 수 있나 (11/12) | 어렵다. 신규 개점 1곳당 기존 점포 인수 교촌 10곳·지코바 7곳·60계 5곳 vs BBQ 0.8곳 | `brand_signal.py` → `brand_entry.csv` |
| 치킨만 입지가 약한가 (11/12) | 점주 교체 보정·브랜드 통제 후 동네 과거 폐업률 AUC 치킨 0.50 vs 한식·커피 0.57. 보정 안 하면 비슷해져, 치킨의 '나쁜 동네' 효과는 주로 점주 교체 | `industry_location.py` |
| 정보공개서로 본 것 (11/12) | 계약 만료 때 몰려 닫는 효과 약함, 치킨 브랜드 94%가 입지는 창업자가 결정, 건물 나이·층수 효과 없음, 인허가 상호로 센 브랜드 점포 수는 공정위 서울 수의 0.94배 | `contract_expiry.py`, `brand_match_check.py` |
| 그럼 어디를 추천하나 | 250m 칸 중 '상권 점포당 매출 상위 25% + 같은 브랜드 1km 밖'. 매출 상위 25% 조건은 검증됨(2024–26 폐업 14.2% vs 21.4%, p=0.003). '경쟁 적은 칸'은 프랜차이즈에서 오히려 폐업↑라 뺌. 웹 지도에서 브랜드·전략별로 확인 | `grid_v2_backtest.py`, `web_map_data.py`, `web/index.html` |

y(폐업)의 정의: 개업 후 3년(또는 5년) 안에 인허가상 폐업했고, 같은 자리(30m)에서 1년 안에 치킨집이 다시 등록되지 않은 경우(=점주만 바뀐 경우 제외).

## 폴더

| 경로 | 내용 |
|---|---|
| `code/` | 분석 스크립트. 각 파일 첫 줄 주석이 목적. 아래 '실행 순서'가 현재 쓰는 것 |
| `code/_참고/` | 이전 주제(카페 상권) 탐색 스크립트. 경로가 옛 구조라 그대로는 안 돌아감 |
| `data/raw/` | 원천. 저장소에 있는 것과 직접 받아야 하는 것은 아래 표 참고 |
| `data/processed/` | 집계 결과 CSV. 점포 단위 파일·pkl은 저장소에 없고 스크립트가 다시 만듦 |
| `archive/` | 폐기한 주제(카페 4분면)의 결과 |
| `인수인계.md`, `AI활용로그.md` | 진행 상황·다음 할 일, AI 사용 기록 |

## 데이터

| 데이터 | 저장소에 있나 | 받는 법 |
|---|---|---|
| 서울 일반·휴게음식점 인허가 (OA-16094, OA-16095) | ✗ (214MB+) | [OA-16094](https://data.seoul.go.kr/dataList/OA-16094/S/1/datasetView.do), [OA-16095](https://data.seoul.go.kr/dataList/OA-16095/S/1/datasetView.do)에서 CSV 받아 `data/raw/인허가/일반음식점_인허가_서울.csv`, `휴게음식점_인허가_서울.csv`로 저장 |
| 공정위 브랜드 목록·가맹점 현황·외식 통합현황 | ✅ `data/raw/ftc_*.csv` | 다시 받으려면 `ftc_brand_fetch.py`, `ftc_stats_fetch.py`, `ftc_fetch.py` (data.go.kr 키 필요) |
| 공정위 정보공개서: 본부 재무·가맹기간·브랜드×시도 점포 수 (11/12) | ✅ `data/raw/ftc_disclosure/`, `data/raw/ftc_region/` (가맹점 목록 stores.csv는 점포 단위라 제외) | `ftc_disclosure_fetch.py`, `ftc_region_fetch.py` (data.go.kr 키, 서비스별 활용신청 필요) |
| 지하철 역별 시간대 승하차 2015–2026 | ✅ `data/raw/지하철/` | 다시 받으려면 `subway_fetch.py` (서울 열린데이터 키 필요) |
| 지하철 출입구·역 좌표 | ✅ `data/raw/출입구/` | |
| 서울시 상권 영역 폴리곤 1,650개 | ✅ `data/raw/상권영역/area.*` | |
| 상권 단위 유동·상주·직장인구 2021–26 | ✅ `data/raw/막시무스/상권/` | |
| 상권 단위 외식 추정매출·상권변화지표 2021–26 | ✗ (76MB) | `python code/trdar_api_fetch.py` (서울 열린데이터 키) |
| 행정동 경계, 서울 생활인구 2017–22 | ✗ (3.5GB) | `python code/get_public_data.py` (로그인 불필요) |
| 상권분석서비스 행정동 점포·추정매출 2021–25 | ✗ (210MB) | [OA-22172](https://data.seoul.go.kr/dataList/OA-22172/S/1/datasetView.do), [OA-22175](https://data.seoul.go.kr/dataList/OA-22175/S/1/datasetView.do)에서 연도별 CSV를 받아 `data/raw/상권분석_행정동/점포/점포_행정동_YYYY.csv`, `추정매출/추정매출_행정동_YYYY.csv`로 저장 |
| 소상공인 상가정보 2026-06 (서울) | ✗ (302MB) | [data.go.kr 15083033](https://www.data.go.kr/data/15083033/fileData.do)에서 받아 서울만 `data/raw/막시무스/상가정보/sbiz_store_info_seoul_202606.csv`로 저장 (`mobility_feats.py`만 씀) |

API 키는 `.env`에 둠(저장소에 올리지 않음). 이미 받아 둔 데이터만 쓸 거면 키 없이 돌아감.

```
DATA_GO_KR_KEY2=...      # data.go.kr, 공정위 15125467·15110241·15165094 활용신청 필요
SEOUL_OPENAPI_KEY_A=...  # data.seoul.go.kr OpenAPI 인증키
```

## 실행 순서 (치킨 분석)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

| 순서 | 스크립트 | 만드는 것 / 하는 일 | 필요한 원천 |
|---|---|---|---|
| 1 | `review.py` | 인허가 2종 결합 → `data/processed/_lic_all.pkl` | 인허가 |
| 2 | `chicken_wide.py` | 치킨 표본 정의 3단계(좁음·넓음·최대) 비교. 다른 스크립트가 import해서 표본으로 씀 | 1 |
| 3 | `chicken_brand_table.py` | 브랜드 비교표 → `data/processed/chicken_brand_table.csv` | 2, 공정위 |
| 4 | `mobility_feats.py` | 생활인구 동×연도, 지하철 역×연도 집계 | 생활인구, 지하철, 상가정보 |
| 5 | `location_units.py` | 지역 단위·반경·수요→경쟁→폐업 경로·이동 변수 검증 | 2, 4, 행정동 경계, 상권 폴리곤 |
| 6 | `location_clusters.py` | 긴 기간·사람/이동 특성 군집·KNN 검증 | 2, 상권 폴리곤·상권 인구 |
| 7 | `grid_screen.py` | 250m 격자 선별 백테스트 + 브랜드별 현재 후보 칸 → `data/processed/grid_candidates.csv` | 2 |
| 8 | `dong_market.py` | 상권분석서비스 동 단위 치킨 시장 현황·인허가 교차검증·포화·동 매출→폐업 → `data/processed/dong_chicken_panel.csv` | 2, 상권분석서비스 행정동, 행정동 경계 |
| 9 | `brand_risk_return.py` | 브랜드 수익·위험 지도 → `figures/brand_risk_return.png` | 3 |
| 10 | `location_max.py` | 입지 변수 전부 합친 예측 한계 + 연 단위 위험 모형 (약 6분) | 2, 상권 폴리곤, 출입구 |
| 11 | `indicators.py` | 개업 시점 보조지표 36개 생성·검증 → `indicator_tests.csv`, `_indicators.pkl` | 2, 5의 `location_units_sample.pkl`, 공정위 |
| 12 | `model.py` | 지표 선택(학습 2018–20)·예측 방정식·기준선 비교 → `model_equation.csv`, `model_eval.csv` | 11 |
| 13 | `trdar_api_fetch.py` → `trdar_test.py 3` (또는 `2`) | 상권 추정매출·상권변화지표 OpenAPI 수집, 개업 직전 분기 값 검증 → `trdar_tests_3y/2y.csv` | 2, 서울 OpenAPI 키 |
| 12b | `model_compare.py` | 모델 9종 × 피처 3묶음·배깅·조사별 스태킹 비교(약 20분) → `model_compare_cv/test/repeat.csv` | 11 |
| 14 | `site_history.py` | 자리 이력(가게 회전)과 단계별 거름망 | 2 |
| 15 | `trdar_fetch.py` → `quadrant.py` | 상권 단위 치킨 매출·점포 수집 → 매출×폐업 사분면(상권·구·유형·브랜드)과 기간 검증 | 2, 서울 열린데이터 키 |
| 16 | `parcel_fetch.py` → `parcel_test.py` | 공시지가·건축물대장 필지 수집 → 필지 정보 폐업 검증 | 2, 서울 열린데이터·data.go.kr 키 |
| 17 | `survival_threshold.py` | 영업 연차별 폐업 위험(마의 구간) | 2, `quadrant.py` 결과 |

| 18 | `grid_v2_backtest.py` → `web_map_data.py` | 후보 규칙 검증 → 웹 지도 데이터·`grid_candidates_v2.csv`. 지도는 `python3 -m http.server 8765 --directory web` | 2, `quadrant.py` 결과, 행정동 경계 |

1→2만 돌리면 3, 6, 7은 바로 돌아감(각 20초 안팎). 4, 5는 생활인구가 있어야 함.
나머지 스크립트(`fit_*`, `exit_*`, `rec_*`, `micro_feats.py` 등)는 업종 전체를 보던 이전 단계 탐색이고, 결과는 [인수인계.md](인수인계.md)의 '버린 방향'에 정리돼 있음.
