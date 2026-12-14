"""Yahoo daily prices (adjusted) for every ticker with 30+ timed Benzinga headlines. Resumable in chunks."""
import os, time, glob, pandas as pd, yfinance as yf
D = "arch6_allstocks_preopen/data"; P = f"{D}/price_parts"; os.makedirs(P, exist_ok=True)
c = pd.read_parquet(f"{D}/benzinga_all_tickers.parquet").explode("tickers").tickers.value_counts()
syms = ["SPY"] + sorted(c[c >= 30].index); print(len(syms), "symbols", flush=True)
for i in range(0, len(syms), 100):
    path = f"{P}/part_{i:05d}.parquet"
    if os.path.exists(path): continue
    chunk = syms[i:i + 100]; frames = []
    for attempt in range(3):
        try:
            raw = yf.download([s.replace(".", "-") for s in chunk], start="2009-09-01", end="2020-07-01", auto_adjust=True, group_by="ticker", threads=True, progress=False); break
        except Exception as e: print("retry:", str(e)[:100], flush=True); time.sleep(15)
    else: continue
    for s in chunk:
        try: d = raw[s.replace(".", "-")].dropna(subset=["Close"]).copy()
        except KeyError: continue
        if len(d):
            d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
            d = d[["Open", "High", "Low", "Close", "Volume"]].rename_axis("date").reset_index(); d.insert(0, "ticker", s); frames.append(d)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["ticker", "date", "Open", "High", "Low", "Close", "Volume"])
    out.to_parquet(path, index=False); print(f"{min(i + 100, len(syms))}/{len(syms)} requested | {out.ticker.nunique()} of {len(chunk)} found", flush=True); time.sleep(2)
px = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{P}/*.parquet"))], ignore_index=True)
px.to_parquet(f"{D}/prices_all.parquet", index=False)
print(f"done: {px.ticker.nunique()} of {len(syms)} symbols have prices | {len(px):,} rows")
