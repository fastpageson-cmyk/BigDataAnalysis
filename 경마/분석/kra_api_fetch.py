"""공공데이터포털 마사회 API 원자료 받기 (키: 환경변수 DATA_GO_KR_KEY, 개발계정 하루 3,000건).

  pedigree : 혈통정보기본(API284) 1990~2024년생, 연도별 조회
  judge    : 심판리포트(API215) 2020~2026년 (2019년 이전은 0건)
  riding_test / gate_test / gate_train : 주행심사(능력검사 기록 포함)·출발심사·출발훈련, 2008~2026년
JSON 페이지를 그대로 원자료/API/<이름>/에 저장하고, 이미 받은 페이지는 건너뛴다.
사용: python kra_api_fetch.py <원자료/API> pedigree|judge
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://apis.data.go.kr/B551015/"
ROWS = 1000
JOBS = {
    "pedigree": ("API284/HorseBloodBasicInfo",
                 [dict(foalg_dt_fr=f"{y}0101", foalg_dt_to=f"{y}1231") for y in range(1990, 2025)]),
    "judge": ("API215/JudgeReport", [dict(rc_year=str(y)) for y in range(2020, 2027)]),
    "riding_test": ("API20_1/ridingTestResult_1", [dict(tr_year=str(y)) for y in range(2008, 2027)]),
    "gate_test": ("API21_1/startingTestResult_1", [dict(tr_year=str(y)) for y in range(2008, 2027)]),
    "gate_train": ("API22_1/startingTranning_1", [dict(tr_year=str(y)) for y in range(2008, 2027)]),
}


def get(path, params):
    q = urllib.parse.urlencode(dict(numOfRows=ROWS, _type="json", **params))
    url = f"{BASE}{path}?serviceKey={os.environ['DATA_GO_KR_KEY']}&{q}"
    for attempt in range(4):
        try:
            body = json.load(urllib.request.urlopen(url, timeout=120))["response"]
            if body["header"]["resultCode"] != "00":
                raise RuntimeError(body["header"])
            return body["body"]
        except Exception as e:  # 일시 오류는 다시 시도
            err = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{path} {params}: {err}")


def main(root, name):
    path, queries = JOBS[name]
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    calls = 0
    for params in queries:
        tag = "_".join(params.values())
        page, total = 1, None
        while total is None or (page - 1) * ROWS < total:
            f = out / f"{tag}_p{page:03d}.json"
            if f.exists():
                total = json.loads(f.read_text())["totalCount"]
            else:
                body = get(path, dict(params, pageNo=page))
                calls += 1
                total = body["totalCount"]
                f.write_text(json.dumps(body, ensure_ascii=False))
            page += 1
        print(name, tag, total, flush=True)
    print("calls", calls)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
