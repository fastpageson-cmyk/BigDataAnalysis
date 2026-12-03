"""사전계획 7절의 차트 3종. 01_분석.py, 02_앙상블4_평가.py 결과 CSV를 읽는다."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

OUT = Path(__file__).resolve().parent / "결과"
for f in Path.home().joinpath("Library/Fonts").glob("Pretendard-*.otf"):
    font_manager.fontManager.addfont(str(f))
colab_font = OUT.parent / "글꼴/NotoSansCJKkr-Regular.otf"
if colab_font.is_file():
    font_manager.fontManager.addfont(str(colab_font))
available_fonts = set(font_manager.get_font_names())
font = next((name for name in ("Pretendard", "Noto Sans CJK KR") if name in available_fonts), "sans-serif")
plt.rcParams.update({"font.family": font, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "axes.unicode_minus": False})
INK, GREY, ACCENT = "#2E3136", "#A0A4AA", "#C8102E"

by = pd.read_csv(OUT / "h1_연도별.csv")
partial = by["year"].isin([2020, 2021])  # 무관중 기간을 뺀 나머지만 남은 해

# 1. 선 그래프: 연도별 로그 손실 차
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.axhline(0, color=GREY, lw=1)
ax.axvspan(2017.5, 2026.5, color=ACCENT, alpha=.06)
ax.plot(by["year"], by["차이"], color=INK, lw=2, marker="o", ms=5)
ax.scatter(by.loc[partial, "year"], by.loc[partial, "차이"], s=40, facecolor="white", edgecolor=INK, zorder=3)
ax.set_xlabel("연도")
ax.set_xticks(range(2007, 2027, 2))
ax.set_ylabel("단승 − 복승 로그 손실 (위로 갈수록 단승이 부정확)")
ax.text(2018, ax.get_ylim()[1] * .9, "2018년 이후", color=ACCENT, fontsize=10)
ax.set_title("2018년부터 단승 가격이 복승 가격보다 우승마를 덜 정확히 맞힌다", loc="left", fontsize=12)
fig.text(.01, .01, "출처: 한국마사회 경주성적 텍스트 자료실 2007~2026, 우승마 기준. 빈 점은 무관중 기간을 뺀 일부 경주만 남은 해", fontsize=7, color=GREY)
fig.tight_layout(rect=(0, .03, 1, 1))
fig.savefig(OUT / "차트1_연도별_정확도차.png")

# 2. 막대 + 오차 막대: 테스트 기간 기준선 대비 (02_앙상블4_평가.py 실행 후)
h2 = pd.read_csv(OUT / "h2_테스트_성능.csv")
e4 = pd.read_csv(OUT / "e4_정확도.csv")
bars = pd.concat([h2[h2["모델"].eq("B1 복승 유래")].assign(모델="복승 가격만"),
                  e4[e4["모델"].str.startswith("그라운드")].assign(모델="단순 모델(하한)"),
                  e4[e4["모델"].str.startswith("앙상블")].assign(모델="앙상블 4(본 모델)")]).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 3.2))
colors = [ACCENT if m.startswith("앙상블") else GREY for m in bars["모델"]]
ax.barh(bars["모델"], -bars["기준선 대비"], color=colors,
        xerr=[-bars["기준선 대비"] + bars["차이 95% 상한"], bars["기준선 대비"] - bars["차이 95% 하한"]],
        error_kw={"ecolor": INK, "capsize": 3, "lw": 1})
for y, (v, hi) in enumerate(zip(-bars["기준선 대비"], -bars["차이 95% 하한"])):
    ax.text(hi + .0008, y, f"{v:.3f}", va="center", fontsize=9, color=INK)
ax.axvline(0, color=INK, lw=1)
ax.set_xlabel("단승 시장(기준선)보다 줄어든 로그 손실 (클수록 정확, 막대는 95% 구간)")
ax.set_title("테스트 2023~2026: 공개 정보 모델이 단승 시장보다 정확하다", loc="left", fontsize=12)
fig.text(.01, .01, "테스트 9,350경주, 경주일 단위 재표집 2,000회. 출처: 한국마사회 경주성적 텍스트 자료실", fontsize=7, color=GREY)
fig.tight_layout(rect=(0, .04, 1, 1))
fig.savefig(OUT / "차트2_기준선_대비.png")

# 3. 산점도(교차): 매출비 × 정확도 차
fig, ax = plt.subplots(figsize=(6.4, 4.6))
post = by["year"] >= 2018
ax.axhline(0, color=GREY, lw=1)
ax.scatter(by.loc[~post, "복승_단승_매출비"], by.loc[~post, "차이"], s=50, color=GREY, label="2007~2017")
ax.scatter(by.loc[post, "복승_단승_매출비"], by.loc[post, "차이"], s=50, color=ACCENT, label="2018~2026")
for _, r in by.iterrows():
    ax.annotate(str(int(r["year"]))[2:], (r["복승_단승_매출비"], r["차이"]), xytext=(4, 3),
                textcoords="offset points", fontsize=7, color=INK)
r = by["복승_단승_매출비"].corr(by["차이"])
ax.set_xlabel("복승 매출 ÷ 단승 매출 (경주 중앙값, 배)")
ax.set_ylabel("단승 − 복승 로그 손실")
ax.legend(frameon=False, fontsize=9)
ax.set_title(f"매출비만으로는 설명이 약하다 (r = {r:.2f}). 2018년 이후 점이 위로 몰린다", loc="left", fontsize=11)
fig.text(.01, .01, "점 하나 = 1년. 상관이며 인과는 아니다. 출처: 한국마사회 경주성적 텍스트 자료실", fontsize=7, color=GREY)
fig.tight_layout(rect=(0, .03, 1, 1))
fig.savefig(OUT / "차트3_매출비_산점도.png")
print("차트 3종 저장")
