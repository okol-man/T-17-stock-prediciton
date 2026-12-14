import math, numpy as np, pandas as pd
d = pd.read_parquet("arch6_allstocks_preopen/results/predictions.parquet")
w = pd.read_parquet("arch6_allstocks_preopen/data/wordcount_predictions.parquet")[["ticker", "date", "liq", "in_old", "w_gap", "w_size", "min_tagged"]]
d = d.merge(w, on=["ticker", "date"], how="inner"); d["fade"] = -d.r_gap
r = lambda c: d.groupby("date")[c].rank(pct=True)
d["qwen+words"] = r("z_both") + r("w_size"); d["qwen+words+fade"] = d["qwen+words"] + r("fade"); d["words+fade"] = r("w_size") + r("fade")
def ls(s, p, q=0.2, min_n=15):
    L, S = [], []
    for _, x in s.groupby("date"):
        if len(x) < min_n: continue
        k = max(1, int(len(x) * q)); x = x.sort_values(p); L.append(x.r_o2c.tail(k).mean()); S.append(-x.r_o2c.head(k).mean())
    L, S = np.array(L), np.array(S); o = L + S
    return f"{o.mean()*1e4:+6.1f} +- {o.std(ddof=1)/math.sqrt(len(o))*1e4:4.1f}" if len(o) > 5 else "   n/a"
G = {"all stocks": lambda s: s, "418 large (old universe)": lambda s: s[s.in_old], "added companies": lambda s: s[~s.in_old], "least traded half": lambda s: s[s.liq < .5],
     "50-80%": lambda s: s[(s.liq >= .5) & (s.liq < .8)], "most traded 20%": lambda s: s[s.liq >= .8]}
M = ["z_both", "z_o2c", "z_gap", "w_size", "w_gap", "fade", "qwen+words", "words+fade", "qwen+words+fade"]
for part in ["val", "test"]:
    s = d[d.split == part]; print(f"\n{part}: long-short bp/day, top/bottom 20% ({len(s):,} stock-days)")
    print(pd.DataFrame({g: {m: ls(f(s), m) for m in M} for g, f in G.items()}).to_string())
t = d[d.split == "test"]; print("\ntest, all stocks, top/bottom 10%:", {m: ls(t, m, 0.1) for m in ["z_both", "w_size", "qwen+words+fade"]})
print("rank correlation Qwen vs words:", round(r("z_both").corr(r("w_size")), 3), "| Qwen vs fade:", round(r("z_both").corr(r("fade")), 3), "| words vs fade:", round(r("w_size").corr(r("fade")), 3))
