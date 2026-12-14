"""Does a longer news history help? Word-count model with separate word blocks:
  A = this morning (after the close of X-1, 5+ min before the open of X)
  B = previous session (after the close of X-2 up to the close of X-1)
  C = sessions X-2 .. X-5
Target: open-to-close of X vs the market (size). All stocks."""
import math, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
D = "arch6_allstocks_preopen/data"; CHARS, CLIP = 110, 0.30
px = pd.read_parquet(f"{D}/prices_all.parquet").sort_values(["ticker", "date"]); px = px[(px.Open > 0) & (px.Close > 0)]
SESSIONS = pd.DatetimeIndex(sorted(px.loc[px.ticker == "SPY", "date"].unique()))
to_utc = lambda idx: idx.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
opens_utc, closes_utc = to_utc(SESSIONS + pd.Timedelta(hours=9, minutes=30)), to_utc(SESSIONS + pd.Timedelta(hours=16))
g = px.groupby("ticker"); prev = g["Close"].shift(1)
px["gap"] = px.Open / prev - 1; px["o2c"] = px.Close / px.Open - 1; px["prev_close"] = prev
px["dv60"] = (px.Close * px.Volume).groupby(px.ticker).transform(lambda v: v.rolling(60, min_periods=20).median().shift(1))
spy = px[px.ticker == "SPY"].set_index("date")[["gap", "o2c"]].add_prefix("m_")
f = px[px.ticker != "SPY"].join(spy, on="date").dropna(subset=["gap", "o2c", "dv60", "m_gap"]); f = f[(f.prev_close >= 1) & (f.dv60 > 0)]
f["liq"] = f.groupby("date")["dv60"].rank(pct=True); f["r_o2c"] = (f.o2c - f.m_o2c).clip(-CLIP, CLIP)
f["sess"] = SESSIONS.get_indexer(f.date); f = f[["ticker", "sess", "date", "r_o2c", "liq"]]
old = set(pd.read_parquet("dataset/metadata.parquet").query("quote_type == 'EQUITY' and sector == sector").ticker)

n = pd.read_parquet(f"{D}/benzinga_all_tickers.parquet"); pub = pd.DatetimeIndex(n.published_utc)
i = closes_utc.searchsorted(pub, side="right"); ok = i < len(SESSIONS); n, pub, i = n[ok], pub[ok], i[ok]
n = n.assign(i=i, pre=pub < opens_utc[i] - pd.Timedelta(minutes=5), late=(pub >= opens_utc[i] - pd.Timedelta(minutes=5)) & (pub < opens_utc[i]))
nx = n.explode("tickers").rename(columns={"tickers": "ticker"}); nx["headline"] = nx.headline.str[:CHARS]
nx = nx[nx.ticker.isin(set(f.ticker))].drop_duplicates(["ticker", "i", "headline"]).sort_values("published_utc")
def block(df, shift, cap):
    d = df.assign(sess=df.i + shift)
    return d.groupby(["ticker", "sess"]).tail(cap).groupby(["ticker", "sess"])["headline"].agg("\n".join)
A = block(nx[nx.pre], 0, 12).rename("A")
B = block(nx, 1, 12).rename("B")                                                     # everything assigned to session X-1
C = pd.concat([nx.assign(i=nx.i + k) for k in (2, 3, 4, 5)]); C = block(C, 0, 24).rename("C")
ex = pd.concat([A, B, C], axis=1).reset_index().merge(f, on=["ticker", "sess"])
for c in "ABC": ex[c] = ex[c].fillna("")
ex["hasA"] = ex.A != ""; ex["hasB"] = ex.B != ""; ex["in_old"] = ex.ticker.isin(old)
ex["split"] = np.select([ex.date <= "2014-12-31", ex.date <= "2015-12-31"], ["train", "val"], "test")
print(f"stock-days with any news in the last 5 sessions: {len(ex):,} | with news this morning: {ex.hasA.sum():,} | per test day: {ex[ex.split=='test'].groupby('date').size().median():.0f} "
      f"(this morning: {ex[(ex.split=='test') & ex.hasA].groupby('date').size().median():.0f})", flush=True)

tr = ex.split == "train"; y = (ex.r_o2c / ex.r_o2c[tr].std()).clip(-3, 3)
X = {}
for c in "ABC":
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=300_000, sublinear_tf=True, dtype=np.float32).fit(ex.loc[tr & (ex[c] != ""), c]); X[c] = v.transform(ex[c]).tocsr()
def fit(blocks, rows):
    M = sp.hstack([X[b] for b in blocks]).tocsr(); m = Ridge(alpha=30.0).fit(M[(tr & rows).to_numpy()], y[tr & rows]); return m.predict(M)
def ls(s, p, q=0.2, min_n=15):
    L, S = [], []
    for _, x in s.groupby("date"):
        if len(x) < min_n: continue
        k = max(1, int(len(x) * q)); x = x.sort_values(p); L.append(x.r_o2c.tail(k).mean()); S.append(-x.r_o2c.head(k).mean())
    L, S = np.array(L), np.array(S); o = L + S
    return f"{o.mean()*1e4:+6.1f} +- {o.std(ddof=1)/math.sqrt(len(o))*1e4:4.1f}" if len(o) > 5 else "    n/a"
allrows = pd.Series(True, index=ex.index)
ex["s_A"] = fit("A", ex.hasA); ex["s_AB"] = fit("AB", ex.hasA); ex["s_ABC"] = fit("ABC", ex.hasA)
ex["s_B"] = fit("B", ex.hasB); ex["s_BC"] = fit("BC", allrows); ex["s_all"] = fit("ABC", allrows)
G = {"all stocks": lambda s: s, "418 large": lambda s: s[s.in_old], "added companies": lambda s: s[~s.in_old], "least traded half": lambda s: s[s.liq < .5], "most traded 20%": lambda s: s[s.liq >= .8]}
for part in ["val", "test"]:
    s = ex[ex.split == part]; a = s[s.hasA]
    print(f"\n=== {part} ===\n1) Stock-days WITH news this morning ({len(a):,}): does adding older news help?  long-short bp/day")
    print(pd.DataFrame({g: {"this morning only": ls(fn(a), "s_A"), "+ previous session": ls(fn(a), "s_AB"), "+ previous session + days 2-5": ls(fn(a), "s_ABC")} for g, fn in G.items()}).to_string())
    b = s[~s.hasA]
    print(f"2) Stock-days WITHOUT news this morning ({len(b):,}, {b.groupby('date').size().median():.0f} per day): can older news rank them?")
    print(pd.DataFrame({g: {"previous session + days 2-5": ls(fn(b), "s_BC"), "previous session only (rows that have it)": ls(fn(b[b.hasB]), "s_B")} for g, fn in G.items()}).to_string())
    print(f"3) ALL stock-days with any news in 5 sessions ({len(s):,}, {s.groupby('date').size().median():.0f} per day), one model on all three blocks:")
    print(pd.DataFrame({g: {"top/bottom 20%": ls(fn(s), "s_all"), "top/bottom 5%": ls(fn(s), "s_all", 0.05)} for g, fn in G.items()}).to_string(), flush=True)
ex.drop(columns=["A", "B", "C"]).to_parquet(f"{D}/history_wordcount_predictions.parquet", index=False)
