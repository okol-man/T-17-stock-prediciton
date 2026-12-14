import math, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
d = pd.read_parquet("arch5_finnhub_2026/results/predictions.parquet")
def wd(s, y, p, min_n=10):
    a = [roc_auc_score(g[y], g[p]) for _, g in s.groupby("date") if len(g) >= min_n and g[y].nunique() == 2]
    return (np.mean(a), np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 5 else (np.nan, np.nan)
def ls(s, p, q=0.2, min_n=10):
    o = []
    for _, g in s.groupby("date"):
        if len(g) < min_n: continue
        k = max(1, int(len(g) * q)); g = g.sort_values(p); o.append(g.r_o2c.tail(k).mean() - g.r_o2c.head(k).mean())
    o = np.array(o); return (o.mean() * 1e4, o.std(ddof=1) / math.sqrt(len(o)) * 1e4, len(o)) if len(o) > 5 else (np.nan, np.nan, len(o))
def table(s, cols, title):
    rows = []
    for name, c in cols.items():
        a, e = wd(s, "label_o2c", c); gg, _ = wd(s, "label_gap", c); l = ls(s, c)
        rows.append({"inputs": name, "open-to-close AUC": a, "+-": e, "pooled AUC": roc_auc_score(s.label_o2c, s[c]), "gap AUC": gg, "long-short bp/day": l[0], "+- bp": l[1], "days": l[2]})
    out = pd.DataFrame(rows); out.insert(0, "rows", title); print(f"\n{title}: {len(s):,} stock-days, {s.date.nunique()} days"); print(out.drop(columns='rows').round(4).to_string(index=False)); return out
A = {"Qwen, open-to-close output": "z_o2c", "Qwen, gap output": "z_gap", "Qwen, both outputs added": "z_both", "word-count model taught on the gap": "p_words_gap",
     "word-count model taught on open-to-close": "p_words_o2c", "no news: bet against the gap": "fade_gap"}
t1 = table(d, A, "all publishers")
b = d[d.z_both_bz.notna()]
B = {"Qwen, open-to-close output": "z_o2c_bz", "Qwen, gap output": "z_gap_bz", "Qwen, both outputs added": "z_both_bz", "no news: bet against the gap": "fade_gap"}
t2 = table(b, B, "Benzinga headlines only")
t3 = table(d[d.n_headlines >= 2], A, "all publishers, 2+ headlines")
pd.concat([t1, t2, t3]).to_csv("arch5_finnhub_2026/results/metrics.csv", index=False)
print("\nper day:", d.groupby("date").size().describe()[["min", "50%", "max"]].to_dict(), "| companies:", d.ticker.nunique(), "| top:", d.ticker.value_counts().head(8).to_dict())
h = d.assign(half=np.where(d.date < "2026-06-01", "Nov25-May26", "Jun26-Nov26"))
for k, s in h.groupby("half"): print(k, "Qwen both: AUC %.4f +- %.4f | LS %+.1f +- %.1f" % (*wd(s, "label_o2c", "z_both"), *ls(s, "z_both")[:2]), "| words-gap LS %+.1f +- %.1f" % ls(s, "p_words_gap")[:2])
