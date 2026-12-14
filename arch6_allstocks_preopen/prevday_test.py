"""Does day X-1 news predict day X on all stocks? Three news windows, all predicting session X:
  preopen  : after the close of X-1 and 5+ min before the open of X (what arch6 uses)
  session  : during trading hours of X-1 (09:30-16:00 New York)
  dateonly : pretend Benzinga has dates only - every headline counts from the end of its (UTC) date, as in the old dataset
Word-count models here; saves examples for scoring with the trained Qwen."""
import math, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
D = "arch6_allstocks_preopen/data"; DAY_HEADLINES, CHARS, CLIP, H = 12, 110, 0.30, 5
px = pd.read_parquet(f"{D}/prices_all.parquet").sort_values(["ticker", "date"]); px = px[(px.Open > 0) & (px.Close > 0)]
SESSIONS = pd.DatetimeIndex(sorted(px.loc[px.ticker == "SPY", "date"].unique()))
to_utc = lambda idx: idx.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
opens_utc, closes_utc = to_utc(SESSIONS + pd.Timedelta(hours=9, minutes=30)), to_utc(SESSIONS + pd.Timedelta(hours=16))
g = px.groupby("ticker"); prev = g["Close"].shift(1)
px["c2c"] = px.Close / prev - 1; px["gap"] = px.Open / prev - 1; px["o2c"] = px.Close / px.Open - 1; px["prev_close"] = prev
px["r20"] = g["Close"].pct_change(20); px["volx"] = px.Volume / g["Volume"].transform(lambda v: v.rolling(20).mean())
px["dv60"] = (px.Close * px.Volume).groupby(px.ticker).transform(lambda v: v.rolling(60, min_periods=20).median().shift(1))
spy = px[px.ticker == "SPY"].set_index("date")[["c2c", "gap", "o2c", "r20"]].add_prefix("m_")
f = px[px.ticker != "SPY"].join(spy, on="date")
f["row"] = [f"{round(a * 1000)},{round(b * 1000)},{round(v * 10)}" if a == a and b == b and v == v and abs(a) < 5 and v < 1e4 else None for a, b, v in zip(f.c2c, f.m_c2c, f.volx)]
g = f.groupby("ticker")
for k in range(H): f[f"row_{k}"] = g["row"].shift(k + 1)
f["p20"], f["m_p20"] = g["r20"].shift(1), g["m_r20"].shift(1)
f = f.dropna(subset=[f"row_{k}" for k in range(H)] + ["p20", "m_p20", "gap", "o2c", "m_gap", "dv60"]); f = f[(f.prev_close >= 1) & (f.dv60 > 0) & (f.p20.abs() < 20)]
f["liq"] = f.groupby("date")["dv60"].rank(pct=True)
f["r_gap"] = (f.gap - f.m_gap).clip(-CLIP, CLIP); f["r_o2c"] = (f.o2c - f.m_o2c).clip(-CLIP, CLIP); f["r_c2c"] = (f.c2c - f.m_c2c).clip(-CLIP, CLIP)
f["price_text"] = ["P " + "; ".join(r[f"row_{k}"] for k in range(H - 1, -1, -1)) + f" | 20d {round(r['p20'] * 1000)},{round(r['m_p20'] * 1000)}" for r in f[[f"row_{k}" for k in range(H)] + ["p20", "m_p20"]].to_dict("records")]
f = f[["ticker", "date", "r_gap", "r_o2c", "r_c2c", "liq", "price_text"]]
old = set(pd.read_parquet("dataset/metadata.parquet").query("quote_type == 'EQUITY' and sector == sector").ticker)

n = pd.read_parquet(f"{D}/benzinga_all_tickers.parquet"); pub = pd.DatetimeIndex(n.published_utc)
i = closes_utc.searchsorted(pub, side="right"); ok = i < len(SESSIONS) - 1; n, pub, i = n[ok], pub[ok], i[ok]     # i = first session whose close is after publication
W = {}
W["preopen"] = n.assign(date=SESSIONS[i])[pub < opens_utc[i] - pd.Timedelta(minutes=5)]
W["session"] = n.assign(date=SESSIONS[i + 1])[pub >= opens_utc[i]]                                                 # published in session i -> predict session i+1
day_end = pub.normalize() + pd.Timedelta(days=1)                                                                    # end of the headline's UTC date
j = np.minimum(SESSIONS.searchsorted(pub.normalize(), side="right"), len(SESSIONS) - 1)                             # first session after that date (the dataset's session_date rule)
W["dateonly"] = n.assign(date=SESSIONS[j])

def ls(s, p, r, q=0.2, min_n=15):
    o = []
    for _, x in s.groupby("date"):
        if len(x) < min_n: continue
        k = max(1, int(len(x) * q)); x = x.sort_values(p); o.append(x[r].tail(k).mean() - x[r].head(k).mean())
    o = np.array(o); return f"{o.mean()*1e4:+6.1f} +- {o.std(ddof=1)/math.sqrt(len(o))*1e4:4.1f}" if len(o) > 5 else "    n/a"
G = {"all stocks": lambda s: s, "418 large": lambda s: s[s.in_old], "added companies": lambda s: s[~s.in_old], "least traded half": lambda s: s[s.liq < .5], "most traded 20%": lambda s: s[s.liq >= .8]}
for name, w in W.items():
    nx = w.explode("tickers").rename(columns={"tickers": "ticker"}); nx["headline"] = nx.headline.str[:CHARS]
    nx = nx.drop_duplicates(["ticker", "date", "headline"]).sort_values("published_utc")
    cnt = nx.groupby(["ticker", "date"]).size().rename("n_headlines")
    docs = nx.groupby(["ticker", "date"]).tail(DAY_HEADLINES).groupby(["ticker", "date"])["headline"].agg(lambda h: "\n".join("H: " + x for x in h)).rename("news")
    ex = pd.concat([docs, cnt], axis=1).reset_index().merge(f, on=["ticker", "date"])
    ex["split"] = np.select([ex.date <= "2014-12-31", ex.date <= "2015-12-31"], ["train", "val"], "test"); ex["in_old"] = ex.ticker.isin(old)
    tr = ex[ex.split == "train"]; vec = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=400_000, sublinear_tf=True, dtype=np.float32)
    Xtr, X = vec.fit_transform(tr.news), vec.transform(ex.news)
    for tgt in ["r_o2c", "r_c2c"]: ex["w_" + tgt] = Ridge(alpha=30.0).fit(Xtr, (tr[tgt] / tr[tgt].std()).clip(-3, 3)).predict(X)
    ex.to_parquet(f"{D}/prevday_{name}.parquet", index=False)
    print(f"\n=== news window: {name} | train {len(tr):,}, test {(ex.split == 'test').sum():,} stock-days, {ex[ex.split == 'test'].groupby('date').size().median():.0f} per day ===")
    for part in ["val", "test"]:
        s = ex[ex.split == part]
        print(f" {part}: word-count long-short bp/day")
        print(pd.DataFrame({gname: {"open-to-close of X (taught on it)": ls(fn(s), "w_r_o2c", "r_o2c"), "close X-1 to close X (taught on it)": ls(fn(s), "w_r_c2c", "r_c2c"),
                                    "gap of X (score taught on close-to-close)": ls(fn(s), "w_r_c2c", "r_gap")} for gname, fn in G.items()}).to_string())
