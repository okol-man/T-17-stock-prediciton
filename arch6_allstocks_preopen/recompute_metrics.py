"""Recomputes the headline numbers of the README from the saved test predictions. No GPU, no downloads.
Run from the repository root:  python arch6_allstocks_preopen/recompute_metrics.py"""
import math, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = "arch6_allstocks_preopen/results"
p = pd.read_parquet(f"{R}/predictions.parquet"); p = p[p.split == "test"]
a = pd.read_parquet(f"{R}/ablation_full.parquet")
d = p.merge(a[["ticker", "date", "liq", "o_prices_hidden", "o_headlines_hidden", "o_headlines_only"]], on=["ticker", "date"])

def stats(s, col, q=0.2, min_n=15):
    """Mean over days of (top fifth minus bottom fifth) in bp, and of the within-day AUC, each with its standard error."""
    L, S, A = [], [], []
    for _, x in s.groupby("date"):
        if len(x) < min_n: continue
        k = max(1, int(len(x) * q)); y = x.sort_values(col)
        L.append(y.r_o2c.tail(k).mean()); S.append(-y.r_o2c.head(k).mean())
        if x.label_o2c.nunique() == 2: A.append(roc_auc_score(x.label_o2c, x[col]))
    L, S, A = np.array(L), np.array(S), np.array(A); o = L + S
    return (f"{o.mean() * 1e4:+7.1f} +- {o.std(ddof=1) / math.sqrt(len(o)) * 1e4:4.1f} bp/day (bought {L.mean() * 1e4:+5.1f}, sold {S.mean() * 1e4:+5.1f})"
            f" | AUC {A.mean():.4f} +- {A.std(ddof=1) / math.sqrt(len(A)):.4f} | {len(o)} days")

print(f"test: {len(d):,} stock-days, {d.date.nunique()} days, {d.ticker.nunique()} companies\n")
rows = [("Qwen, open-to-close output, all stocks", d, "z_o2c"), ("Qwen, both outputs added, all stocks", d, "z_both"),
        ("Qwen, open-to-close output, least-traded half", d[d.liq < 0.5], "z_o2c"), ("Qwen, open-to-close output, most-traded fifth", d[d.liq >= 0.8], "z_o2c"),
        ("prices hidden (ticker + headlines)", d, "o_prices_hidden"), ("headlines only (ticker and prices hidden)", d, "o_headlines_only"),
        ("headlines hidden (ticker + prices)", d, "o_headlines_hidden"), ("no news: bet against the opening gap", d.assign(fade=-d.r_gap), "fade")]
for name, s, col in rows: print(f"{name:46} {stats(s, col)}")
