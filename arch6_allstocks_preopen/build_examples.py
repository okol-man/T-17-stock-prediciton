"""Examples in the arch5 prompt format for ALL stocks with Benzinga news and Yahoo prices (48,000 sampled for training)."""
import numpy as np, pandas as pd
D = "arch6_allstocks_preopen/data"; MARGIN, DAY_HEADLINES, CHARS, CLIP, H, N_TRAIN = 5, 12, 110, 0.30, 5, 48000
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
n = pd.read_parquet(f"{D}/benzinga_all_tickers.parquet")
pub = pd.DatetimeIndex(n.published_utc); i = closes_utc.searchsorted(pub, side="right"); ok = i < len(SESSIONS); n, pub, i = n[ok], pub[ok], i[ok]
n = n.assign(date=SESSIONS[i])[pub < opens_utc[i] - pd.Timedelta(minutes=MARGIN)]
nx = n.explode("tickers").rename(columns={"tickers": "ticker"}); nx["headline"] = nx.headline.str[:CHARS]
nx = nx.drop_duplicates(["ticker", "date", "headline"]).sort_values("published_utc")
count = nx.groupby(["ticker", "date"]).size().rename("n_headlines")
docs = nx.groupby(["ticker", "date"]).tail(DAY_HEADLINES).groupby(["ticker", "date"])["headline"].agg(lambda h: "\n".join("H: " + x for x in h)).rename("news")
ex = pd.concat([docs, count], axis=1).reset_index().merge(f, on=["ticker", "date"])
ex["label_gap"] = (ex.r_gap > 0).astype(int); ex["label_o2c"] = (ex.r_o2c > 0).astype(int)
ex["split"] = np.select([ex.date <= "2014-12-31", ex.date <= "2015-12-31"], ["train", "val"], "test")
ex["sector"] = ""; ex["meta_text"] = ex.ticker                       # no name or sector: not available for the new companies
ex["price_text"] = ["P " + "; ".join(r[f"row_{k}"] for k in range(H - 1, -1, -1)) + f" | 20d {round(r['p20'] * 1000)},{round(r['m_p20'] * 1000)}" for r in ex.to_dict("records")]
tr = ex[ex.split == "train"]; ex = pd.concat([tr.sample(min(N_TRAIN, len(tr)), random_state=42), ex[ex.split != "train"]], ignore_index=True)
ex = ex[["ticker", "date", "split", "sector", "r_gap", "r_o2c", "r_c2c", "gap", "o2c", "label_gap", "label_o2c", "n_headlines", "meta_text", "price_text", "news", "liq"]]
ex.to_parquet(f"{D}/examples_d12_h5_n48000_all_all_c110.parquet", index=False)
print(ex.groupby("split").size().to_dict()); print(ex.meta_text.iloc[0] + "\n" + ex.price_text.iloc[0] + "\n" + ex.news.iloc[0])
