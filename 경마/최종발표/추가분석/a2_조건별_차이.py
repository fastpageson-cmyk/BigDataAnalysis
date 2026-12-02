import sys, numpy as np, pandas as pd
w = pd.read_csv(sys.argv[1] + "/race_gap.csv.gz")
w["post"] = w.year.ge(2018)
# 벌어진 경주: 복승이 우승마에 단승보다 확률을 10% 이상 더 준 경주 / 반대
for th in (1.05, 1.10, 1.20):
    w[f"up{th}"] = w.ratio.ge(th); w[f"dn{th}"] = w.ratio.le(1/th)
y = w.groupby("year").agg(n=("race","size"), up=("up1.1","sum"), dn=("dn1.1","sum"), up_s=("up1.1","mean"), dn_s=("dn1.1","mean"), gap=("gap","mean"))
y["net_s"] = y.up_s - y.dn_s
print(y.round(3).to_string())
for th in (1.05,1.1,1.2):
    a = w.groupby("post")[[f"up{th}", f"dn{th}"]].mean(); print(th, a.round(3).to_dict())
m = w.groupby("ym").agg(n=("race","size"), up=("up1.1","mean"), dn=("dn1.1","mean"), gap=("gap","mean"))
m["net"] = m.up - m.dn
m.round(4).to_csv(sys.argv[1] + "/monthly.csv"); y.round(4).to_csv(sys.argv[1] + "/yearly.csv")
print("monthly net corr with time", np.corrcoef(np.arange(len(m)), m.net)[0,1].round(3), "months", len(m))

def tab(col, df=w):
    g = df.groupby(col).gap.agg(["size","mean","std"]); g["se"] = g["std"]/np.sqrt(g["size"])
    g["pct"] = (np.exp(g["mean"])-1)*100; g["lo"]=(np.exp(g["mean"]-1.96*g.se)-1)*100; g["hi"]=(np.exp(g["mean"]+1.96*g.se)-1)*100
    return g[["size","pct","lo","hi"]].round(2)
p = w[w.post].copy()
p["요일"] = p.wd.map({0:"월",1:"화",2:"수",3:"목",4:"금",5:"토",6:"일"})
p["경주순서"] = pd.cut(p.race_no, [0,3,6,9,20], labels=["1-3","4-6","7-9","10+"])
p["풀크기"] = pd.qcut(p.pool_win, 4, labels=["하위25","2","3","상위25"])
p["매출비"] = pd.qcut(p.qratio, 4, labels=["복승비중 낮음","2","3","높음"])
p["우승배당"] = pd.cut(p.win_odds, [0,3,6,12,25,1e9], labels=["~3","3-6","6-12","12-25","25~"])
p["두수"] = pd.cut(p.field, [0,8,10,12,20], labels=["~8","9-10","11-12","13+"])
p["공휴일(월~목)"] = p.holiday_proxy
for c in ["track","요일","공휴일(월~목)","month","경주순서","풀크기","매출비","우승배당","두수","grade"]:
    print("\n==", c); print(tab(c, p).to_string())
print("\n== pre vs post by track"); print(w.groupby(["track","post"]).gap.mean().unstack().pipe(lambda x:(np.exp(x)-1)*100).round(2))
