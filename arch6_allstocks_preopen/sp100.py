import math, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
SP100 = set("""AAPL ABBV ABT ACN ADBE AIG AMD AMGN AMT AMZN AVGO AXP BA BAC BK BKNG BLK BMY BRK.B C CAT CHTR CL CMCSA COF COP COST CRM CSCO CVS CVX DE DHR DIS DUK EMR FDX GD GE GILD GM GOOG GOOGL GS HD HON IBM INTC INTU ISRG JNJ JPM KO LIN LLY LMT LOW MA MCD MDLZ MDT MET META FB MMM MO MRK MS MSFT NEE NFLX NKE NOW NVDA ORCL PEP PFE PG PLTR PM PYPL QCOM RTX UTX SBUX SCHW SO SPG T TGT TMO TMUS TSLA TXN UNH UNP UPS USB V VZ WFC WMT XOM""".split())
def stats(s, p, r="r_o2c", min_n=5):
    L, S, A = [], [], []
    for _, x in s.groupby("date"):
        if len(x) < min_n: continue
        k = max(1, int(len(x) * 0.2)); y = x.sort_values(p); L.append(y[r].tail(k).mean()); S.append(-y[r].head(k).mean())
        lab = x[r] > 0
        if lab.nunique() == 2: A.append(roc_auc_score(lab, x[p]))
    L, S = np.array(L), np.array(S); o = L + S
    return f"{o.mean()*1e4:+6.1f} +- {o.std(ddof=1)/math.sqrt(len(o))*1e4:4.1f} bp/day (bought {L.mean()*1e4:+5.1f}, sold {S.mean()*1e4:+5.1f}) | AUC {np.mean(A):.4f} +- {np.std(A, ddof=1)/math.sqrt(len(A)):.4f} | {len(o)} days"
D = "arch6_allstocks_preopen"
a = pd.read_parquet(f"{D}/results/predictions.parquet").merge(pd.read_parquet(f"{D}/data/wordcount_predictions.parquet")[["ticker", "date", "w_size", "w_gap"]], on=["ticker", "date"])
print("S&P 100 tickers found in the data:", a[a.ticker.isin(SP100)].ticker.nunique(), "of", len(SP100) - 2)
for part in ["val", "test"]:
    s = a[(a.split == part) & a.ticker.isin(SP100)]
    print(f"\n{part}: pre-open news, S&P 100 only: {len(s):,} stock-days, median {s.groupby('date').size().median():.0f} per day (days with 5+ used)")
    print("  Qwen trained on all stocks   ", stats(s, "z_both")); print("  word-count, taught on size   ", stats(s, "w_size")); print("  word-count, taught on the gap", stats(s, "w_gap"))
b = pd.read_parquet("arch5_qwen_preopen/results/predictions.parquet"); s = b[(b.split == "test") & b.ticker.isin(SP100)]
print(f"\ntest: Qwen trained on the 418 large companies (arch5), S&P 100 only: {len(s):,} stock-days"); print("  Qwen", stats(s, "z_both")); print("  word-count (gap)", stats(s, "p_words_gap"))
c = pd.read_parquet(f"{D}/data/prevday_dateonly.parquet"); s = c[(c.split == "test") & c.ticker.isin(SP100)]
print(f"\ntest: date-only simulation (yesterday's news), S&P 100 only: {len(s):,} stock-days, median {s.groupby('date').size().median():.0f} per day"); print("  word-count", stats(s, "w_r_o2c"))
t = a[(a.split == "test") & a.ticker.isin(SP100)]; print("\ntest by year, Qwen trained on all stocks, S&P 100:")
for y, x in t.groupby(t.date.dt.year): print(f"  {y}: {stats(x, 'z_both')}")
