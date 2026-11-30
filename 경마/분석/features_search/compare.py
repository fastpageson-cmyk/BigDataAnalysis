"""Compare walkforward variants: probability gain and flat ROI in discovery (2006-16) and confirmation (2017-26) years."""
import sys
import pandas as pd
for n in sys.argv[1:]:
    q = pd.read_csv(f"{n}/quality.csv"); l = pd.read_csv(f"{n}/ledger.csv.gz")
    out = [n.split("/")[-1].ljust(10)]
    for lo, hi in ((2006, 2016), (2017, 2026)):
        qq, ll = q[q.year.between(lo, hi)], l[l.year.between(lo, hi)]
        out.append(f"{lo}-{hi % 100:02d}: gain {(qq.gain_mean * qq.races).sum() / qq.races.sum():.4f}, "
                   f"{len(ll)} bets ROI {ll.net.sum() / (1000 * len(ll)):+.3f}")
    print(" | ".join(out))
