"""arch5's pre-open task on ALL stocks with Benzinga news and Yahoo prices (not only the 418 large companies).
Word-count model only. Run from ~/Desktop/ml_project after get_prices.py."""
import math, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
D = "arch6_allstocks_preopen/data"; MARGIN, DAY_HEADLINES, CHARS, CLIP = 5, 12, 110, 0.30
px = pd.read_parquet(f"{D}/prices_all.parquet").sort_values(["ticker", "date"])
px = px[(px.Open > 0) & (px.Close > 0)]
SESSIONS = pd.DatetimeIndex(sorted(px.loc[px.ticker == "SPY", "date"].unique()))
to_utc = lambda idx: idx.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
opens_utc, closes_utc = to_utc(SESSIONS + pd.Timedelta(hours=9, minutes=30)), to_utc(SESSIONS + pd.Timedelta(hours=16))
g = px.groupby("ticker"); prev = g["Close"].shift(1)
px["gap"] = px.Open / prev - 1; px["o2c"] = px.Close / px.Open - 1; px["prev_close"] = prev
px["dv"] = (px.Close * px.Volume); px["dv60"] = g["dv"].transform(lambda v: v.rolling(60, min_periods=20).median().shift(1))
spy = px[px.ticker == "SPY"].set_index("date")[["gap", "o2c"]].add_prefix("m_")
f = px[px.ticker != "SPY"].join(spy, on="date").dropna(subset=["gap", "o2c", "dv60", "m_gap"])
f = f[(f.prev_close >= 1) & (f.dv60 > 0)]                                    # no penny stocks, must have traded
f["liq"] = f.groupby("date")["dv60"].rank(pct=True)                           # 0 = least traded that day, 1 = most traded
f["r_gap"] = (f.gap - f.m_gap).clip(-CLIP, CLIP); f["r_o2c"] = (f.o2c - f.m_o2c).clip(-CLIP, CLIP)
print(f"prices: {f.ticker.nunique():,} companies, {len(f):,} stock-days, median {f.groupby('date').size().median():.0f} companies per day")

n = pd.read_parquet(f"{D}/benzinga_all_tickers.parquet")
pub = pd.DatetimeIndex(n.published_utc); i = closes_utc.searchsorted(pub, side="right"); ok = i < len(SESSIONS); n, pub, i = n[ok], pub[ok], i[ok]
n = n.assign(date=SESSIONS[i])[pub < opens_utc[i] - pd.Timedelta(minutes=MARGIN)]
n["n_tagged"] = n.tickers.map(len)
nx = n.explode("tickers").rename(columns={"tickers": "ticker"}); nx["headline"] = nx.headline.str[:CHARS]
nx = nx.drop_duplicates(["ticker", "date", "headline"]).sort_values("published_utc")
docs = nx.groupby(["ticker", "date"]).tail(DAY_HEADLINES).groupby(["ticker", "date"]).agg(news=("headline", "\n".join), n_headlines=("headline", "size"), min_tagged=("n_tagged", "min")).reset_index()
ex = docs.merge(f[["ticker", "date", "r_gap", "r_o2c", "liq", "dv60", "prev_close"]], on=["ticker", "date"])
ex["label_gap"] = (ex.r_gap > 0).astype(int); ex["label_o2c"] = (ex.r_o2c > 0).astype(int)
ex["split"] = np.select([ex.date <= "2014-12-31", ex.date <= "2015-12-31"], ["train", "val"], "test")
old = set(pd.read_parquet("dataset/metadata.parquet").query("quote_type == 'EQUITY' and sector == sector").ticker); ex["in_old"] = ex.ticker.isin(old)
print(ex.groupby("split").agg(examples=("date", "size"), days=("date", "nunique"), companies=("ticker", "nunique"), per_day=("date", lambda d: d.value_counts().median()),
                              from_old_universe=("in_old", "mean"), median_dollar_volume_musd=("dv60", lambda v: v.median() / 1e6)).round(2).to_string())

tr = ex[ex.split == "train"]
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=400_000, sublinear_tf=True, dtype=np.float32)
Xtr, X = vec.fit_transform(tr.news), vec.transform(ex.news)
ex["w_gap"] = LogisticRegression(C=0.2, max_iter=300).fit(Xtr, tr.label_gap).predict_proba(X)[:, 1]
ex["w_o2c"] = LogisticRegression(C=0.2, max_iter=300).fit(Xtr, tr.label_o2c).predict_proba(X)[:, 1]
ex["w_size"] = Ridge(alpha=30.0).fit(Xtr, (tr.r_o2c / tr.r_o2c.std()).clip(-3, 3)).predict(X)
ex["fade"] = -ex.r_gap
ex.drop(columns=["news"]).to_parquet(f"{D}/wordcount_predictions.parquet", index=False)

def wd(s, y, p, min_n=15):
    a = [roc_auc_score(x[y], x[p]) for _, x in s.groupby("date") if len(x) >= min_n and x[y].nunique() == 2]
    return (np.mean(a), np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 5 else (np.nan, np.nan)
def ls(s, p, q=0.2, min_n=15):
    L, S = [], []
    for _, x in s.groupby("date"):
        if len(x) < min_n: continue
        k = max(1, int(len(x) * q)); x = x.sort_values(p); L.append(x.r_o2c.tail(k).mean()); S.append(-x.r_o2c.head(k).mean())
    L, S = np.array(L), np.array(S); o = L + S
    return (o.mean() * 1e4, o.std(ddof=1) / math.sqrt(len(o)) * 1e4, L.mean() * 1e4, S.mean() * 1e4, len(o)) if len(o) > 5 else (np.nan,) * 4 + (len(o),)
def line(name, s, p, q=0.2):
    a, e = wd(s, "label_o2c", p); gg, _ = wd(s, "label_gap", p); l = ls(s, p, q)
    return {"rows": name, "stock-days": len(s), "o2c AUC": a, "+-": e, "gap AUC": gg, "long-short bp/day": l[0], "+- bp": l[1], "bought side": l[2], "sold side": l[3], "days": l[4]}
MODELS = {"word-count taught on gap": "w_gap", "word-count taught on open-to-close": "w_o2c", "word-count taught on move size": "w_size", "no news: bet against the gap": "fade"}
for part in ["val", "test"]:
    s = ex[ex.split == part]
    print(f"\n=== {part}: all stocks, top and bottom 20% per day ==="); print(pd.DataFrame([line(k, s, v) for k, v in MODELS.items()]).round(4).to_string(index=False))
    for col in ["w_gap", "w_size"]:
        rows = [line("all stocks", s, col), line("all stocks, top/bottom 10%", s, col, 0.1), line("old universe (418 large companies)", s[s.in_old], col), line("not in old universe", s[~s.in_old], col),
                line("least traded half", s[s.liq < 0.5], col), line("50-80%", s[(s.liq >= 0.5) & (s.liq < 0.8)], col), line("most traded 20%", s[s.liq >= 0.8], col),
                line("least traded half, top/bottom 10%", s[s.liq < 0.5], col, 0.1), line("headline names only this company", s[s.min_tagged == 1], col), line("2+ headlines", s[s.n_headlines >= 2], col)]
        print(f"\n--- {part}, model: {col} ---"); print(pd.DataFrame(rows).round(4).to_string(index=False))
t = ex[ex.split == "test"]
print("\ntest by year, w_gap, all stocks:"); 
for y, s in t.groupby(t.date.dt.year): print(f"  {y}: %+.1f +- %.1f bp/day | AUC %.4f | {len(s):,} stock-days" % (*ls(s, "w_gap")[:2], wd(s, "label_o2c", "w_gap")[0]))
