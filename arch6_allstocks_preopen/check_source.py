"""Where does Qwen's all-stocks edge come from: news, or company identity / recent volatility?"""
import math, re, numpy as np, pandas as pd
D = "arch6_allstocks_preopen"
d = pd.read_parquet(f"{D}/results/predictions.parquet")
e = pd.read_parquet(f"{D}/data/examples_d12_h5_n48000_all_all_c110.parquet")[["ticker", "date", "price_text", "liq"]]
w = pd.read_parquet(f"{D}/data/wordcount_predictions.parquet")
d = d.merge(e, on=["ticker", "date"]).merge(w[["ticker", "date", "w_size", "in_old"]], on=["ticker", "date"])
rows = d.price_text.str.findall(r"(-?\d+),(-?\d+),(-?\d+)")
d["vol5"] = [np.mean([abs(int(a) - int(b)) for a, b, _ in r[:5]]) for r in rows]           # mean absolute market-relative move, last 5 days
d["mom5"] = [np.sum([int(a) - int(b) for a, b, _ in r[:5]]) for r in rows]
tr = w[w.split == "train"]; m = tr.groupby("ticker").r_o2c.agg(["mean", "size"])
d["tick_mean"] = d.ticker.map((m["mean"] * m["size"] / (m["size"] + 20))).fillna(0)       # company's own average open-to-close in training years (shrunk)
d["neg_vol"] = -d.vol5; d["neg_mom"] = -d.mom5; d["fade"] = -d.r_gap
def ls(s, p, q=0.2, min_n=15):
    L, S = [], []
    for _, x in s.groupby("date"):
        if len(x) < min_n: continue
        k = max(1, int(len(x) * q)); x = x.sort_values(p); L.append(x.r_o2c.tail(k).mean()); S.append(-x.r_o2c.head(k).mean())
    L, S = np.array(L), np.array(S); o = L + S
    return f"{o.mean()*1e4:+6.1f} +- {o.std(ddof=1)/math.sqrt(len(o))*1e4:4.1f} (bought {L.mean()*1e4:+5.1f}, sold {S.mean()*1e4:+5.1f})"
t = d[d.split == "test"]
print("test, all stocks, long-short bp/day:")
for name, c in [("Qwen both outputs", "z_both"), ("word-count (size)", "w_size"), ("no news: low recent volatility", "neg_vol"), ("no news: company's past average", "tick_mean"),
                ("no news: against 5-day move", "neg_mom"), ("no news: against the gap", "fade")]:
    print(f"  {name:34} {ls(t, c)}")
r = lambda c: t.groupby("date")[c].rank(pct=True)
print("rank correlation of Qwen score with: low volatility %.3f | company past average %.3f | against 5-day move %.3f | word-count %.3f | liquidity %.3f"
      % tuple(r("z_both").corr(r(c)) for c in ["neg_vol", "tick_mean", "neg_mom", "w_size", "liq"]))
# Qwen's edge after removing what volatility and identity explain: rank within day inside volatility buckets
t = t.copy(); t["vb"] = t.groupby("date")["vol5"].transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False))
def ls_within(s, p, by):
    o = []
    for _, x in s.groupby("date"):
        parts = []
        for _, y in x.groupby(by):
            if len(y) < 5: continue
            k = max(1, int(len(y) * 0.2)); y = y.sort_values(p); parts.append(y.r_o2c.tail(k).mean() - y.r_o2c.head(k).mean())
        if parts: o.append(np.mean(parts))
    o = np.array(o); return f"{o.mean()*1e4:+6.1f} +- {o.std(ddof=1)/math.sqrt(len(o))*1e4:4.1f}"
print("long-short inside groups of equal recent volatility (volatility cannot explain this part):")
print("  Qwen", ls_within(t, "z_both", "vb"), "| word-count", ls_within(t, "w_size", "vb"))
print("by volatility group (0 = calmest), Qwen / word-count:")
for b, x in t.groupby("vb"): print(f"  group {b}: Qwen {ls(x, 'z_both', min_n=5)[:15]} | words {ls(x, 'w_size', min_n=5)[:15]} | mean o2c vs market {x.r_o2c.mean()*1e4:+.1f} bp")
