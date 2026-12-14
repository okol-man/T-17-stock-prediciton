"""Finnhub export (Nov 2025 - Nov 2026) -> pre-open examples in the arch5 format, plus a timestamp check per publisher.
Run from ~/Desktop/ml_project. Writes arch5_finnhub_2026/data/examples.parquet (with word-count scores)."""
import os, math, sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
FINNHUB = sys.argv[1]
OUT = "arch5_finnhub_2026/data"; os.makedirs(OUT, exist_ok=True)
DAY_HEADLINES, HISTORY_DAYS, COMPACT_CHARS, MARGIN = 12, 5, 110, 5

meta = pd.read_parquet("dataset/metadata.parquet")
meta = meta[(meta.quote_type == "EQUITY") & meta.sector.notna() & (meta.sector.astype(str).str.strip() != "")].set_index("ticker")
companies = set(meta.index)
px = pd.read_parquet("dataset/prices.parquet", columns=["ticker", "date", "Open", "Close", "Volume"])
SESSIONS = pd.DatetimeIndex(sorted(px.loc[px.ticker == "SPY", "date"].unique()))
to_utc = lambda idx: idx.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
opens_utc, closes_utc = to_utc(SESSIONS + pd.Timedelta(hours=9, minutes=30)), to_utc(SESSIONS + pd.Timedelta(hours=16))

n = pd.read_parquet(FINNHUB); n = n[n.source_dataset == "finnhub"]
n["pub"] = pd.to_datetime(n.published_at_utc, utc=True).dt.tz_localize(None)
n = n.explode("related_tickers").rename(columns={"related_tickers": "ticker"})
print(f"finnhub rows per ticker tag: {len(n):,} | tags in the company universe: {n.ticker.isin(companies).mean():.1%}")
n = n[n.ticker.isin(companies)]
i = closes_utc.searchsorted(pd.DatetimeIndex(n.pub), side="right"); ok = i < len(SESSIONS); n, i = n[ok], i[ok]
n["date"] = SESSIONS[i]
n["pre"] = n.pub.values < (opens_utc[i] - pd.Timedelta(minutes=MARGIN)).values
n["et_hour"] = n.pub.dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.hour
print("\nheadlines by publisher: all, and stamped after the previous close and 5+ min before the open")
print(n.groupby("news_source").agg(all=("pre", "size"), pre_open=("pre", "sum")).sort_values("all", ascending=False).to_string())
n["headline"] = n.headline.str[:COMPACT_CHARS]

# prices: same construction as arch5
px = px[px.ticker.isin(companies | {"SPY"})].sort_values(["ticker", "date"])
g = px.groupby("ticker"); prev = g["Close"].shift(1)
px["c2c"] = px.Close / prev - 1; px["gap"] = px.Open / prev - 1; px["o2c"] = px.Close / px.Open - 1
px["r20"] = g["Close"].pct_change(20); px["volx"] = px.Volume / g["Volume"].transform(lambda v: v.rolling(20).mean())
spy = px[px.ticker == "SPY"].set_index("date")[["c2c", "gap", "o2c", "r20"]].add_prefix("m_")
f = px[px.ticker != "SPY"].join(spy, on="date")
f["row"] = [f"{round(a * 1000)},{round(b * 1000)},{round(v * 10)}" if a == a and b == b and v == v else None for a, b, v in zip(f.c2c, f.m_c2c, f.volx)]
g = f.groupby("ticker")
for k in range(HISTORY_DAYS): f[f"row_{k}"] = g["row"].shift(k + 1)
f["p20"], f["m_p20"] = g["r20"].shift(1), g["m_r20"].shift(1)
f["r_gap"], f["r_o2c"], f["r_c2c"] = f.gap - f.m_gap, f.o2c - f.m_o2c, f.c2c - f.m_c2c
f["r_c2c_prev"] = f.groupby("ticker")["r_c2c"].shift(1); f["r_gap_next"] = f.groupby("ticker")["r_gap"].shift(-1)
f = f[f.date >= "2025-11-01"].dropna(subset=[f"row_{k}" for k in range(HISTORY_DAYS)] + ["p20", "m_p20", "r_gap", "r_o2c", "r_c2c"])

def docs_of(nx):
    nx = nx.drop_duplicates(["ticker", "date", "headline"]).sort_values("pub")
    count = nx.groupby(["ticker", "date"]).size().rename("n_headlines")
    d = nx.groupby(["ticker", "date"]).tail(DAY_HEADLINES).groupby(["ticker", "date"])["headline"].agg(lambda h: "\n".join("H: " + x for x in h)).rename("news")
    return pd.concat([d, count], axis=1).reset_index().merge(f, on=["ticker", "date"])

# word-count models exactly as in arch5: trained on the 2010-2014 Benzinga examples
old = pd.read_parquet("arch5_qwen_preopen/data/examples_d12_h5_nall_all_all_c110.parquet"); tr = old[old.split == "train"]
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=300_000, sublinear_tf=True, dtype=np.float32)
Xtr = vec.fit_transform(tr.news)
m_gap = LogisticRegression(C=0.2, max_iter=300).fit(Xtr, tr.label_gap); m_o2c = LogisticRegression(C=0.2, max_iter=300).fit(Xtr, tr.label_o2c)

def wd(s, r, p, min_n=10):
    a = [roc_auc_score(x[r] > 0, x[p]) for _, x in s.groupby("date") if len(x) >= min_n and (x[r] > 0).nunique() == 2]
    return (np.mean(a), np.std(a, ddof=1) / math.sqrt(len(a)), len(a)) if len(a) > 5 else (np.nan, np.nan, len(a))

print("\nTimestamp check: word-count reader (taught on 2010-2014 gaps) scores each publisher's pre-open headlines.")
print("Real times -> clearly above 0.50 for 'gap this morning', about 0.50 for 'gap next morning'.")
rows = []
for name, sel in [("ALL publishers", n.pre)] + [(s, n.pre & (n.news_source == s)) for s in n.news_source.value_counts().index[:8]]:
    d = docs_of(n[sel])
    if len(d) < 300: continue
    d["s"] = m_gap.predict_proba(vec.transform(d.news))[:, 1]
    a, b, c = wd(d, "r_gap", "s"), wd(d.dropna(subset=["r_c2c_prev"]), "r_c2c_prev", "s"), wd(d.dropna(subset=["r_gap_next"]), "r_gap_next", "s")
    pooled = roc_auc_score(d.r_gap > 0, d.s)
    rows.append({"publisher": name, "stock-days": len(d), "days used": a[2], "gap this morning": a[0], "+-": a[1], "pooled": pooled, "previous day's move": b[0], "gap next morning": c[0]})
print(pd.DataFrame(rows).round(4).to_string(index=False))
pre = n[n.pre]
print("\npre-open headlines by New York hour:", pre.et_hour.value_counts().sort_index().to_dict())

ex = docs_of(pre)
ex["label_gap"] = (ex.r_gap > 0).astype(int); ex["label_o2c"] = (ex.r_o2c > 0).astype(int); ex["split"] = "finnhub_2026"
ex["sector"] = ex.ticker.map(meta.sector)
ex["meta_text"] = ex.ticker.map({t: f"{t}|{meta.at[t, 'name']}|{meta.at[t, 'sector']}|{meta.at[t, 'industry']}" for t in ex.ticker.unique()})
ex["price_text"] = ["P " + "; ".join(r[f"row_{k}"] for k in range(HISTORY_DAYS - 1, -1, -1)) + f" | 20d {round(r['p20'] * 1000)},{round(r['m_p20'] * 1000)}" for r in ex.to_dict("records")]
X = vec.transform(ex.news); ex["p_words_gap"] = m_gap.predict_proba(X)[:, 1]; ex["p_words_o2c"] = m_o2c.predict_proba(X)[:, 1]
# the same, Benzinga-published headlines only (the publisher the models were trained on)
bz = docs_of(pre[pre.news_source == "Benzinga"])[["ticker", "date", "news", "n_headlines"]].rename(columns={"news": "news_bz", "n_headlines": "n_bz"})
ex = ex.merge(bz, on=["ticker", "date"], how="left")
ex = ex[["ticker", "date", "split", "sector", "r_gap", "r_o2c", "r_c2c", "label_gap", "label_o2c", "n_headlines", "meta_text", "price_text", "news", "news_bz", "n_bz", "p_words_gap", "p_words_o2c"]]
ex.to_parquet(f"{OUT}/examples.parquet", index=False)
print(f"\nexamples: {len(ex):,} stock-days, {ex.date.nunique()} days, {ex.date.min().date()} to {ex.date.max().date()}, {ex.ticker.nunique()} companies, "
      f"median {ex.groupby('date').size().median():.0f} per day | headlines per example: median {ex.n_headlines.median():.0f} | with Benzinga headlines: {ex.n_bz.notna().sum():,}")
print("\n" + ex.meta_text.iloc[5] + "\n" + ex.price_text.iloc[5] + "\n" + ex.news.iloc[5])
