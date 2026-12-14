"""Second pass: re-request tickers that came back empty (Yahoo rate limit), in small chunks with pauses."""
import os, time, glob, pandas as pd, yfinance as yf
D = "arch6_allstocks_preopen/data"; P = f"{D}/price_parts"
c = pd.read_parquet(f"{D}/benzinga_all_tickers.parquet").explode("tickers").tickers.value_counts()
syms = ["SPY"] + sorted(c[c >= 30].index)
have = set(pd.concat([pd.read_parquet(f, columns=["ticker"]) for f in glob.glob(f"{P}/*.parquet")]).ticker)
first_bad = next(i for i in range(0, len(syms), 100) if len(have & set(syms[i:i + 100])) < 20)     # everything from the first starved chunk on
todo = [s for s in syms[first_bad:] if s not in have]; print(f"retrying {len(todo)} symbols from {todo[0]}", flush=True)
for i in range(0, len(todo), 40):
    path = f"{P}/retry_{i:05d}.parquet"
    if os.path.exists(path): continue
    chunk = todo[i:i + 40]; frames = []
    for attempt in range(4):
        frames = []
        try: raw = yf.download([s.replace(".", "-") for s in chunk], start="2009-09-01", end="2020-07-01", auto_adjust=True, group_by="ticker", threads=4, progress=False)
        except Exception as e: raw = None
        if raw is not None:
            for s in chunk:
                try: d = raw[s.replace(".", "-")].dropna(subset=["Close"]).copy()
                except KeyError: continue
                if len(d):
                    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
                    d = d[["Open", "High", "Low", "Close", "Volume"]].rename_axis("date").reset_index(); d.insert(0, "ticker", s); frames.append(d)
        if len(frames) >= 4: break
        print(f"  only {len(frames)} of {len(chunk)} found, waiting {60 * (attempt + 1)} s", flush=True); time.sleep(60 * (attempt + 1))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["ticker", "date", "Open", "High", "Low", "Close", "Volume"])
    if len(frames) >= 4: out.to_parquet(path, index=False)
    print(f"{min(i + 40, len(todo))}/{len(todo)} | {len(frames)} of {len(chunk)} found", flush=True); time.sleep(5)
px = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{P}/*.parquet"))], ignore_index=True).drop_duplicates(["ticker", "date"])
px.to_parquet(f"{D}/prices_all.parquet", index=False); print(f"done: {px.ticker.nunique()} of {len(syms)} symbols have prices")
