"""Step 1. Benzinga headlines with real clock times, for ALL tickers, from the Hugging Face collection
`Brianferrell787/financial-news-multisource` (subset `benzinga_6000stocks`, access must be requested on Hugging Face).

Needs a token in the environment:   HF_TOKEN=... python arch6_allstocks_preopen/get_headlines.py
Writes arch6_allstocks_preopen/data/benzinga_all_tickers.parquet  (published_utc, tickers, headline).

Note: in the original session this step was run as inline code; this file is that code saved as a script."""
import os, json, re, numpy as np, pandas as pd, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
REPO, RAW, OUT = "Brianferrell787/financial-news-multisource", "arch6_allstocks_preopen/data/benzinga_raw", "arch6_allstocks_preopen/data"
os.makedirs(RAW, exist_ok=True)
TICKER_RE = re.compile(r"^[A-Z]{1,5}([.\-][A-Z])?$"); KEYS = ("stocks", "tickers", "ticker", "symbols", "symbol", "mentioned_companies")
def parse_tickers(e):
    for k in KEYS:
        v = e.get(k)
        if v:
            if isinstance(v, str):
                try: v = json.loads(v) if v.lstrip().startswith("[") else re.split(r"[,;\s]+", v)
                except ValueError: v = re.split(r"[,;\s]+", v)
            if not isinstance(v, (list, tuple)): v = [v]
            return sorted(t for t in {str(x).strip().lstrip("$").upper() for x in v} if TICKER_RE.match(t))
    return []
out = []
for i in range(4):
    f = hf_hub_download(REPO, f"data/benzinga_6000stocks/benzinga_6000stocks.{i:03d}.parquet", repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir=RAW)
    for b in pq.ParquetFile(f).iter_batches(batch_size=100_000, columns=["date", "text", "extra_fields"]):
        df = b.to_pandas(); ts = pd.to_datetime(df["date"], utc=True, errors="coerce", format="ISO8601")
        keep = ts.notna() & (ts >= "2010-01-01") & df["text"].notna(); df, ts = df[keep], ts[keep]
        ex = []
        for x in df["extra_fields"]:
            try: e = json.loads(x) if x else {}
            except ValueError: e = {}
            ex.append(e if isinstance(e, dict) else {})
        head = (df["text"].astype(str).str.split("\n\n", n=1).str[0].str.replace(r"^b['\"](.*)['\"]$", r"\1", regex=True)
                .str.replace(r"\s+", " ", regex=True).str.strip().str[:250])
        midnight = (ts.dt.hour == 0) & (ts.dt.minute == 0) & (ts.dt.second == 0)          # stamped midnight = time of day unknown
        o = pd.DataFrame({"published_utc": ts.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(), "midnight": midnight.to_numpy(),
                          "tickers": [parse_tickers(e) for e in ex], "headline": head.to_numpy()})
        out.append(o[(o.headline.str.len() >= 15) & ~o.midnight & (o.tickers.map(len) > 0)])
n = pd.concat(out, ignore_index=True).drop_duplicates(["published_utc", "headline"])
n.drop(columns="midnight").to_parquet(f"{OUT}/benzinga_all_tickers.parquet", index=False)
c = n.explode("tickers").tickers.value_counts()
print(f"{len(n):,} timed headlines, {n.published_utc.min()} to {n.published_utc.max()} | {len(c):,} tickers | with 30+ headlines: {(c >= 30).sum():,}")
