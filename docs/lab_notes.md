# ML project: next-day stock direction from news with Qwen

Handoff notes written on 2026-12-12 from the planning chat. Put this file in the project folder
(`~/Desktop/ml_project/CLAUDE.md`) so a new Claude Code session starts with the full context.

## Goal

Predict whether a stock closes up or down, using a Qwen model of at most 7B parameters, from three
separate inputs: company metadata, recent prices, and news headlines. Study project, not for trading.

## Machine

- Linux, NVIDIA RTX 3060 Laptop GPU with **6 GB** VRAM (checked 2026-12-12; earlier notes said 8 GB).
- Project folder is `~/Desktop/ml_project`. The system drive is nearly full (about 3.8 GB free), so
  keep large files (venvs, model downloads) on the `G` drive, `/run/media/lvm/G` (NTFS, must be mounted).
- Python venv: `/run/media/lvm/G/venvs/mjlab-py312` (Python 3.12, **shared with the mjlab project**).
  It has torch 2.15 (CUDA), transformers, peft, accelerate, pandas, pyarrow, scikit-learn, lightgbm,
  jupyterlab. It has no pip of its own: install with
  `pip3 --python /run/media/lvm/G/venvs/mjlab-py312/bin/python install --no-cache-dir <pkg>` and keep
  torch, numpy and mjlab's other packages at their current versions.
- 6 GB fits Qwen3-0.6B-Base. Qwen3-1.7B-Base is untested here and will probably need a smaller batch
  (`BATCH_SIZE = 2` or less with higher `GRAD_ACCUM`). Qwen3-4B does not fit.
- The notebooks were written for Google Colab. Outside Colab they skip the Drive mount and use the
  current folder as the project root, so run them from `~/Desktop/ml_project`. The `DRIVE_DIR` setting is ignored.
- To run a notebook without the browser:
  `/run/media/lvm/G/venvs/mjlab-py312/bin/jupyter nbconvert --to notebook --execute --inplace <name>.ipynb`
  (add `--ExecutePreprocessor.timeout=-1` for long runs).

## Folder layout

```
~/Desktop/ml_project/
  dataset/                      shared by all architectures, read only
    news.parquet                13.4M unique headlines, 2010-01-04 to 2025-09-08
    prices.parquet              491 tickers + 12 market/sector ETFs, daily, 2009-09 to 2026-12-11
    metadata.parquet            name, quote_type, sector, industry, description per ticker
  <architecture>/data/          that architecture's own data (examples, checkpoints, adapters)
  <architecture>/results/       predictions.parquet, metrics.csv, config.json
  *.ipynb                       one notebook per architecture
```

### Shared dataset columns

- `news.parquet`: `published_utc` (naive UTC), `time_precision` (`minute` = real clock time,
  `day` = date only, stamped midnight), `subset`, `source`, `tickers` (list, universe tickers only),
  `headline`, `session_date` (first trading day whose 16:00 New York close is after publication).
- `prices.parquet`: `ticker`, `date`, `Open`, `High`, `Low`, `Close`, `Volume` (adjusted), `ret`,
  `next_ret`, `mkt_ret`, `mkt_next_ret`, `label_up`, `label_beat_market`, `is_market_symbol`.
- `metadata.parquet`: 72 of 491 tickers have no sector (ETFs, notes, preferred shares). Modelling uses
  only `quote_type == "EQUITY"` with a sector, about 418 companies.

### Known data limits

- 2024 has almost no news; 2025 has day-level news only, to 2025-09-08. Nothing later, because the
  user's own Finnhub export (Nov 2025 to Nov 2026) was not included in the dataset build.
- About 160 of the 650 most-covered tickers had no Yahoo prices (delisted), so the universe leans
  towards companies that survived.
- 63% of `fnspid_news` rows have no ticker tag; not yet checked whether that is the source or the parser.

## Rules shared by all architectures

- Chronological split: train to 2020-12-31, validation to 2022-12-31, test to 2023-12-31,
  later days with news reported as "recent". Keep these identical everywhere.
- Results layout: `predictions.parquet` with `architecture, ticker, date, split, sector, next_ret,
  mkt_next_ret, label_up, label_beat_market, p_up, p_beat_market` (plus extras), and `metrics.csv` with
  `architecture, target, period, inputs, trees, AUC, accuracy, log-loss`.
- No look-ahead: a headline may only be used from the moment it was published; headlines with only a
  date count from the end of that date.
- AUC 0.50 = no skill. Training loss 0.6931 = no skill. Treat an AUC far above 0.60 as a possible
  timestamp leak until checked.

## Architectures and status

| Notebook | What it is | Status |
|---|---|---|
| `build_dataset_colab.ipynb` | Builds `dataset/` from the Hugging Face dataset `Brianferrell787/financial-news-multisource` (gated, needs HF token) and Yahoo Finance | Done. Not needed again unless the dataset is rebuilt. |
| `arch1_qwen_zeroshot_lgbm.ipynb` | Qwen3-1.7B (chat model, no training) scores each headline; LightGBM combines scores with price features; also trains a prices-only reference | Prompt check passed (chat style, 23 of 24). Full scoring of 1.3M headlines not run: about 63 headlines/s on a T4, roughly 5.7 hours. Resumable. |
| `arch2_qwen_finetuned.ipynb` | LoRA fine-tune of Qwen3-1.7B (chat), verbose prompt, answer read from token scores, two targets (up/down, beats market). News up to the close of day T predicts close T to close T+1. | Run once with 8,000 training examples: **no signal**. Test AUC 0.5032 (up/down), 0.4917 (beats market). |
| `arch3_qwen_base_compact(4).ipynb` | LoRA fine-tune of a **base** Qwen (`Qwen3-0.6B-Base` or `Qwen3-1.7B-Base`), compact pipe-separated prompt, trainable MLP head with one output, **pre-open timing** | Run locally 2026-12-12 with `Qwen3-0.6B-Base`, 8,000 training examples (37 min training, 7 min evaluation): **no signal**. Training loss stayed at 0.693-0.695. The model outputs almost the same score for every example (test `score_up` 0.028 +- 0.001), i.e. it learned only the base rate. Test AUC 0.5073 (up/down), 0.5201 (close above open; val 0.5011, recent 0.4884, so noise). Results in `arch3_qwen_base_compact_0.6B/`. |
| `arch0_prices_lgbm.ipynb` | Prices-only LightGBM reference, no Qwen and no news; trained on all 1.08M training stock-days; reports results on all stock-days and on the rows arch1/2 and arch3 use; reports pooled AUC and AUC within day | Run 2026-12-12 (CPU, 1.5 min). Test, all stock-days: pooled AUC 0.5007 (up/down), 0.5020 (beats market); within-day AUC 0.5098 +- 0.0043 and 0.5069 +- 0.0045. On rows with own news: within-day 0.50-0.51, not distinguishable from 0.50. Early stopping after 10 / 54 / 3 trees. |
| `arch4_qwen_reading_week.ipynb` | **Reading task, not forecasting**: one company's headlines from a week -> did it beat SPY that same week. Same LoRA + MLP head as arch3, `Qwen3-0.6B-Base`, 16,000 training examples. Includes a TF-IDF word-count baseline on the same rows. | Run 2026-12-12 (27 min): **Qwen did not learn it.** Loss stayed at 0.693-0.696; test AUC 0.4994, output almost constant (score 0.010 +- 0.002). Word-count model on the same 16,000 examples: 0.557 test; on all 175k weeks: 0.608. So the arch3-style pipeline fails on a task with known signal: **its "no signal" results cannot be trusted until the pipeline is fixed.** **Cause confirmed 2026-12-12** on frozen Qwen states (no LoRA): the notebook's MLP head on the raw last-token state gives test AUC 0.505 with constant output (spread 0.001), even after ten passes. States of different prompts are 0.96 similar (shared part 5x the part that differs). With the input standardised the head learns (0.52-0.54, ten passes); mean of all tokens at layer 18 is best (0.546); logistic regression on frozen states gets 0.52-0.55. **Fixed and rerun 2026-12-12:** head input standardised per feature (mean/spread measured once on 512 training prompts; LayerNorm would not remove the shared part), mean over tokens, LR 1e-4, HEAD_LR 1e-3, validation AUC printed every 250 steps. Stopped by hand after 2 of 3 passes (step 2000; validation flat from step 1250). **Qwen now learns: test AUC 0.6067** (val 0.5909, recent 0.6097) vs word-count model 0.5573 on the same 16,000 examples and 0.6082 on all 175k weeks. Accuracy 75% on the 316 test examples where it is most confident. First run kept in `results_first_run_broken_head/`. |
| `arch3_qwen_base_compact_v2.ipynb` | arch3 with the arch4 head fix (standardised input, mean over tokens, LR 1e-4 / HEAD_LR 1e-3, validation every 125 steps), 16,000 training examples, 12,000 test examples, word-count baseline and within-day AUC in the results | Run 2026-12-12, stopped by hand at step 500 of 1000 (8,000 examples seen): validation stayed at 0.47-0.52, loss never below 0.693. **No reliable signal.** Test AUC 0.5146 +- 0.005 (within day 0.514 +- 0.007) but validation 0.498 and recent 0.486, so not confirmed; it is the size of the prices-only reference. Word-count model on the same rows: 0.493 test. Results in `arch3_qwen_base_compact_0.6B_v2/`. This replaces the void first arch3 result. |
| `arch5_qwen_preopen.ipynb` | Benzinga headlines stamped after the previous close and 5+ minutes before the open, plus prices to the previous close -> two outputs: gap vs SPY (teaching signal) and open-to-close vs SPY (tradeable). **Own split: train to 2014, val 2015, test 2016 to mid-2020.** Includes word-count and bet-against-the-gap references, long-short in bp/day, and a stacked "gap known" comparison. | Run 2026-12-12/13 with `Qwen3-0.6B-Base`, one pass over 45,299 training examples (80 min training, 15 min scoring all 58,339 val+test examples). **First forecasting result that is positive on both validation and test, but Qwen only matches the word-count model.** Test (48,853 stock-days, 2016 to mid-2020), open-to-close vs SPY: Qwen both outputs added within-day AUC 0.5081 +- 0.003, long-short +17.4 +- 4.1 bp/day before costs (val 0.514, +17 +- 8); word-count model 0.5105, +14.0 +- 3.5; bet against the gap 0.5164, +7.5 +- 5.2. Gap direction (not tradeable): Qwen 0.672 vs word-count 0.645. With the gap known at the open: gap + Qwen 0.5176, +17.4; gap + word-count 0.5238, +17.1. By year: +25 (2016), +16, +5 (2018), +17, +33 +- 18 (2020); positive every year. More headlines -> better (AUC 0.512 with 1, 0.521 with 4+). Results in `arch5_qwen_preopen/results/`. |

### What the reference run shows (2026-12-12)

- Prices alone give at most a within-day AUC of about 0.51 on the test year. That is the size of effect a news model
  has to beat, so it is the size of effect an evaluation must be able to see.
- The Qwen runs score 3,500-4,000 test examples, which gives the AUC a standard error of about 0.009-0.01. They cannot
  tell 0.50 from 0.51. Scoring all ~48,700 test stock-days with own news would bring that to about 0.003.
- Pooled AUC for up/down swings between periods (0.523 val, 0.501 test, 0.533 recent for prices only) because it is
  driven by market-wide inputs and stocks move together on a day. Prefer "beats market" or within-day AUC.
- The arch1 and arch2 notebooks are not in the project folder (only uploaded to a chat); arch2 results live on Colab Drive.

### Quick checks with a simple text model (2026-12-12, TF-IDF + logistic regression on all data, not saved as notebooks)

- Next-day direction from the headlines arch3 shows (508k training stock-days): within-day test AUC 0.504-0.505. More
  Qwen training on the same inputs cannot be expected to beat that by much.
- 75-85% of company headlines (2015-2023) are date-only, so they are a full session old when used. Only 10-20% are
  minute-stamped and published after the previous close; even those did not predict the overnight gap (unexplained).
- A week of own headlines -> beats the market NEXT week (177k training stock-weeks): 0.500 val, 0.502 test. Controls:
  same week 0.58, week before 0.57. Headlines describe moves that already happened; they do not forecast direction.
- A week of own headlines -> LARGE market-relative move next week (largest third, either direction), within-week AUC:
  past volatility only 0.652 test; plus headline text 0.668 test (+0.016 +- 0.003 test, +0.011 +- 0.002 val).
  Number of headlines adds nothing. But once the model knows which company it is (the company's training-period
  rate of large moves), text adds only +0.003 +- 0.001 test (+0.002 val): 72% of the 200 strongest terms are company
  names. The real content left is upcoming earnings ("earnings expected", "next week", "previews") and sector words.
- User feedback: when asked a question, answer first; ask before launching checks.

### Findings from the 8-hour autonomous session (started 2026-12-12 22:10)

- **Which headlines have real times.** `time_precision == "minute"` only means "not stamped midnight". Checked by
  scoring headlines with a word-count reader and comparing with the stock's market-relative move on nearby days:
  - `fnspid_news` date-only (1.43M company headlines, the bulk of the data): describes the move of its **own date**
    (within-day AUC 0.60 for that day, 0.52-0.54 the day before, 0.50 the day after). Useless for forecasting because
    the time of day is unknown, good for reading tasks.
  - `benzinga_6000stocks` minute-stamped (247k company headlines, 2010 to mid-2020): **times are real.** Headlines before
    the open give AUC 0.63-0.65 for that morning's gap; headlines during the session 0.635 for that day.
  - `yahoo_finance_felixdrinkall` minute-stamped (68k, 2017-2023): no relation to any nearby day (0.50). Do not use for timing.
  - `fnspid_news` minute-stamped: only 8k company headlines, 56% stamped exactly on the hour.
  So the earlier "fresh headlines do not predict the gap" was wrong: the shared validation/test years (2021-2023)
  contain only the felixdrinkall source for minute stamps, and Benzinga sits entirely in the training years.
- **`session_date` is safe:** date-only headlines get the first session *after* their date (checked on all 6.5M), so
  arch1/arch2 have no look-ahead.
- **First properly timed forecasting signal (word-count model, own split: train to 2015, test 2016-2020, 49k stock-days):**
  Benzinga headlines before the open -> beats the market **open-to-close**: within-day AUC 0.511 +- 0.003, long-short
  (top 20% minus bottom 20% per day) +14 to +19 bp/day +- 3.7, before costs. Morning headlines (04:00-09:30) carry it;
  previous-evening ones do not. Betting against the gap alone gives 0.516. This is what arch5 is built on.
- Reader score (arch4, 16k model) for week W vs week W+1: 0.515 val, 0.506 test, 0.507 recent - no usable carry-forward.

### Literature ideas tested with the word-count model on the arch5 rows (2026-12-12, test 2016-2020)

Sources: Lopez-Lira & Tang 2023 (arxiv 2304.07619: pre-open headlines -> open-to-close; drop price-move recaps and
duplicates; stronger for small stocks and bad news), Guo & Hauptmann 2024 (arxiv 2407.18103: LoRA, mean of token states,
regression on the forward return). Ke-Kelly-Xiu (NBER w26186) could not be fetched, not verified.

- Teaching on the size of the move instead of direction: long-short +18.3 +- 4.0 (open-to-close target) and
  +21.0 +- 3.6 (close-to-close target) vs +14.0 for gap direction. AUC unchanged (0.511).
- About 25% of pre-open headlines only report a price move ("shares up", "mid-day movers"). Alone they give
  -4.7 +- 13.7; without them +17.9 +- 4.0.
- Short side stronger (+9.7 vs +4.3 bp). Less-traded / more volatile companies slightly stronger, within noise.
- All these gains are about one standard error. In the notebook: `TARGET_MODE = "size"`, `DROP_RECAP = True`.

### arch5 follow-ups (2026-12-13)

- `arch5_qwen_preopen_size_norecap/` (`TARGET_MODE = "size"`, `DROP_RECAP = True`, 38,207 training / 39,700 test
  examples, 60 min training): **no improvement.** Test, Qwen both outputs: AUC 0.5058 +- 0.003, long-short
  +18.0 +- 4.6 (val 0.508, +11 +- 9); word-count on the same rows 0.5100, +18.6 +- 3.9. Gap AUC is lower than
  in direction mode (0.631 vs 0.662). Validation open-to-close AUC on 2,000 examples never left 0.49-0.51.
- Averaging Qwen and word-count ranks (rank correlation 0.56): test long-short +17.4 +- 3.9, no gain. Adding
  "against the gap" as a third rank: AUC 0.520 but long-short still +17.7. Top/bottom 10% instead of 20%: about +27 +- 5.5.
- Conclusion: on this task Qwen-0.6B and word counts find the same ~+15-18 bp/day before costs. The limit is the
  information in the headlines, not the reader.

- `arch5_qwen_preopen_1.7B/` (`Qwen3-1.7B-Base`, `BATCH_SIZE = 4`, `GRAD_ACCUM = 4`, 16,000 training / 20,000 test examples,
  56 min training at 3 s per step, 5.65 of 6 GB VRAM - it fits): **no better than 0.6B.** Test, both outputs: AUC
  0.507 +- 0.005, long-short +10 +- 7 (gap output alone +20 +- 7); word-count on the same 16,000: +22 +- 7; gap AUC
  0.631 vs word-count 0.629. Only 2020 is clearly positive. With 20,000 test rows the error is too large to separate models.
- **Reader on 64,000 weeks** (`arch4_qwen_reading_week_64k/`, one pass, 4,000 steps, about 100 min): test AUC **0.6235**
  (val 0.605, recent 0.602) vs word-count 0.595 on the same 64,000 and 0.6065 on all 175k weeks. So with more data Qwen
  reads better than word counts (16k run: 0.607). Accuracy 82% on the 852 most confident test examples; AUC 0.66-0.67 with
  6+ headlines (word-count 0.62-0.65). Validation was still noisy but flat from step 2250.
- `compare_architectures.ipynb` (run 2026-12-13) reads every `*/results*/metrics.csv` and writes `comparison.png`. Re-run it
  after any new architecture.

### Finnhub 2025-2026 out-of-sample check (2026-12-13, `arch5_finnhub_2026/`)

The user's Finnhub export (`news_events_all.parquet`, in the chat uploads, not in `dataset/`): 90,404 headlines,
2025-11-25 to 2026-11-17, second-level times. Scripts: `build_and_check.py <export>`, `score.py`, `report.py`.
The arch5 models trained on 2010-2014 were applied without retraining.

- The export covers only **100 tickers, alphabetically A to C** (plus a few megacaps); **48 of them are in the project's
  company universe**, so
  about 31 stock-days per day, 7,538 in total over 247 days. Error bars are wide.
- **Timestamps:** Benzinga-published headlines (3,007 stock-days) are real: old word-count gap reader gives 0.577 +- 0.015
  for this morning's gap, 0.516 for the next. Yahoo (69% of rows) 0.507, SeekingAlpha 0.49: not usable for timing.
- **Open-to-close vs SPY, all publishers:** Qwen both outputs AUC 0.502 +- 0.008, long-short +14.8 +- 8.7 bp/day; gap
  output alone +18.3 +- 8.7; word-count (o2c) +15.2 +- 6.9; bet against the gap -7 +- 11.
  Benzinga-only prompts: Qwen +38.6 +- 16.9 (158 days with 10+ names). First half (to May 2026) +31.5 +- 12.3, second half
  -2.8 +- 12.1.
- Reading: same sign and size as 2016-2020 (+17), but 1.7 standard errors from zero - consistent, not a confirmation.
  A fuller Finnhub download (all ~418 companies) would settle it.

### arch6: all stocks, not only the 418 large companies (2026-12-13, `arch6_allstocks_preopen/`)

User's idea: widen the universe as the papers do. Benzinga headlines re-extracted for all tickers from the Hugging Face
dataset (678,825 timed headlines, 4,606 tickers; raw files in `/run/media/lvm/G/ml_project_big/benzinga_raw/`), Yahoo prices
for the 3,362 tickers with 30+ headlines: **1,650 have prices** (the rest are delisted; Yahoo rate-limits after ~1,600
symbols, `get_prices_retry.py` fetches the rest). Same pre-open task and split as arch5; returns clipped at +-30%, previous
close >= $1. 100k train / 20.5k val / 109.6k test stock-days. `yfinance` was added to the shared venv (5 new packages).
Scripts: `get_prices.py`, `get_prices_retry.py`, `wordcount_test.py`, `build_examples.py`, `run_qwen.py`,
`report_by_size.py`, `check_source.py`, `ablate.py`. No name/sector for the new companies: prompt line 1 is the ticker only.

- **Word-count model, test long-short:** all stocks +34.5 +- 4.2 taught on size (+25.7 on direction; val +36 +- 8);
  418 large +13; added companies +48; least-traded half +75; most-traded fifth +10. Matches the papers (34 / 73 small / ~10 large).
- **Qwen-0.6B, size targets, 48,000 training examples (75 min):** test AUC 0.521 +- 0.002, long-short **+66.4 +- 5.2**
  (val +53.6 +- 8.8; every test year +51 to +76). 418 large **+25.8 +- 4.6** (words +13), least-traded half +143, most-traded
  fifth +17. Sold side +48 of the +66. Top/bottom 10%: +77.
- **It is the news, checked by removing prompt parts on 300 test days:** full prompt +80 +- 10; ticker hidden +65; prices
  flattened +57; news only +58; no news (ticker + prices) -9; prices only -10. So the headlines carry it, ticker and prices
  add about +20 together and nothing alone.
- Non-news rules on the same data, for scale: low 5-day volatility +50 (the most volatile fifth loses 46 bp vs market open
  to close), company's training-period average +33, against the gap +36. Qwen inside equal-volatility groups: +54 (words +27).
- First time Qwen clearly beats word counts on forecasting. Not yet explained why it does here and not in arch5
  (candidates: more varied training companies, size targets on small stocks, numbers in headlines such as EPS vs estimate).
- Cautions: survivors only; Yahoo opening prices for small stocks are less reliable; most of the return is short-selling small
  stocks, which is costly or impossible; before costs.

### Does day X-1 news predict day X? (2026-12-13, all stocks, `prevday_test.py`, `prevday_qwen.py`, `sp100.py`)

Test long-short on open-to-close of day X, bp/day. Word-count trained per window; Qwen = the arch6 model trained on
pre-open news, applied without retraining on 300 test days. "Date-only" = Benzinga with clock times thrown away, each
headline counted from the end of its date, as the old dataset's date-only headlines must be.

| News window | word-count, all | Qwen (o2c output), all | word-count, 418 large | Qwen, 418 large |
|---|---|---|---|---|
| pre-open of X | +35.0 +- 4.2 | +69 +- 5 | +12.6 | +17.5 |
| trading hours of X-1 | +20.4 +- 4.2 | +46.2 +- 8.8 | +5.2 | +18.6 +- 7.6 |
| date-only (X-1) | +23.7 +- 3.0 | +46.4 +- 6.1 | +11.8 +- 2.7 | +14.1 +- 5.6 |

- On the same 300 days the word-count date-only figure is +31.0 +- 5.5 (all) and +24.2 (large), so compare Qwen with that.
- Yesterday's news keeps about two thirds of the effect once small companies are included, so the old dataset's 1.4M
  date-only headlines are worth re-extracting for all tickers (needs the Hugging Face token and prices to 2023).
- **S&P 100 only** (59 of 101 companies have enough Benzinga news; today's membership; ~12 stock-days per day): pre-open
  +10 to +15 +- 5 (arch5 Qwen +15.5, arch6 Qwen +10.2, word-count +12.1), all from the bought side; date-only +0.6 +- 3.2.

### Longer news history, word-count check (2026-12-13, `arch6_allstocks_preopen/history_wordcount.py`)

Separate word blocks: A = this morning (pre-open of X), B = previous session, C = sessions X-2..X-5. Target open-to-close
of X vs market (size), all stocks, test long-short bp/day.

- Stock-days WITH news this morning (109,588): A only +33.6 +- 4.1; A+B +37.2 +- 4.3; A+B+C +36.3 +- 4.3 (val 32 / 31 / 38).
  Older news adds about +3, within noise.
- Stock-days WITHOUT news this morning (462,125; 385 per day): B+C ranks them at +10.5 +- 1.6 (added companies +14.7,
  least-traded half +22.4, 418 large +5.3). Real but small.
- One model on every stock-day with any news in 5 sessions (476 per day instead of 89): top/bottom 20% +16.0 +- 1.6,
  top/bottom 5% (about 24 stocks a side) +33.9 +- 3.6 - the same return as morning-only top/bottom 20%, on a 5x wider set.
- Not yet tried with Qwen, which read previous-day news about twice as well as word counts (+46 vs +20 to +31).

### arch6 on the Finnhub 2025-2026 export, and the recap-headline check (2026-12-13)

- **arch6 (all-stocks model) on Finnhub Nov 2025 - Nov 2026** (`arch5_finnhub_2026/score_arch6.py`, 48 large companies, 7,538
  stock-days, no retraining): **nothing.** AUC 0.499 +- 0.008, long-short +6.1 +- 8.0 (open-to-close output alone -5.7);
  Benzinga-only prompts -7.7 +- 17.2. On the same rows arch5 gives +14.8 +- 8.7 and word-count +15.2 +- 6.9. First half
  +18.4 +- 12.0, second half -6.9 +- 10.3. So the big arch6 number is a small-stock, 2016-2020 result; it is not confirmed on
  recent large companies. The export has no small companies, so the part where arch6 is strong could not be tested.
- **Price-move ("recap") headlines on all stocks** (`arch7_input_ablation/norecap_score.py`, arch6 model, 300 test days): 27% of
  headlines. Stock-days with no recap headline +66.2 +- 10.4; with recap headlines removed +55.5 (all shown: +66.9); shown ONLY
  the recap headlines +113 +- 23. On small stocks the model also learns that pre-market jumps reported in headlines fade after
  the open - legitimate timing, but closer to a price signal than to business news.
- Running two GPU jobs: a small scoring job (batch 8) beside a 0.6B training peaked at 4.4 of 6 GB. User asked to watch VRAM;
  keep to one job, or check free memory first and use a small batch.

### arch7: trained with and without prices / news (2026-12-13, `arch7_input_ablation/`)

Three Qwen-0.6B runs, identical except for the prompt: same 16,000 training rows (2010-2014), size targets, tested on the same
300 test days (29,188 stock-days) as the hide-parts test. Long-short on the open-to-close output, bp/day:

| Trained on | AUC | Long-short | bought / sold |
|---|---|---|---|
| ticker + news (no prices) | 0.513 +- 0.004 | +63.5 +- 9.0 | +8 / +55 |
| ticker + prices (no news) | 0.515 +- 0.004 | +48.6 +- 8.9 | 0 / +48 |
| ticker + prices + news (full) | 0.497 +- 0.004 | +11.1 +- 8.1 | -10 / +21 |
| arch6 (full prompt, 48,000 rows), same days | 0.518 +- 0.004 | +80.0 +- 10.3 | +12 / +68 |

- **Prices alone can be learned** when the model has nothing else (+49, all from the sold side of small stocks: least-traded
  half +93, most-traded fifth -0.5). It is the "jumpy small stocks lose from open to close" effect (simple rule: +50).
- **The best model is a news reader, not a price reader:** its ranking correlates 0.58 with the news-only model and 0.07 with
  the prices-only model. News-only and prices-only rankings are almost unrelated (0.05); adding their ranks gives +72.9 +- 8.8.
- **The full prompt trained badly at 16,000 rows** (+11; validation gap AUC rose more slowly). With 48,000 rows it was the best.
  One seed each, so training is not stable at this size: repeat with other seeds before trusting any single small run.
- For "no news" runs the gap output is useless (-34); use the open-to-close output, not both added.
- Practical reading: a news-only prompt (no price line) is as good or better at this data size, shorter, and avoids the price signal.

### Hide-parts test on the WHOLE test set (2026-12-14, `arch6_allstocks_preopen/ablate_full.py`, results in `results/ablation_full.parquet`)

arch6 model, all 109,577 test stock-days (1,118 days). This replaces the 300-day sample figures (that sample was a lucky
draw: full prompt +80.7 on it, +66.4 on all days; only 5% of random 300-day samples are that high).

| Prompt | both outputs added: AUC, long-short | open-to-close output alone |
|---|---|---|
| full | 0.521, +66.4 +- 5.2 | 0.524, +69.0 +- 5.1 |
| prices hidden (ticker + headlines) | 0.516, +49.0 +- 4.6 | 0.517, +49.4 +- 4.5 |
| headlines only (ticker and prices hidden) | 0.514, +44.8 +- 4.3 | 0.516, +48.4 +- 4.3 |
| headlines hidden (ticker + prices) | 0.500, -5.6 +- 5.3 | **0.511, +32.3 +- 5.1** |

- Headlines are the main source (about two thirds alone). **Correction to the earlier "nothing without news":** that holds only
  for the combined score. The open-to-close output still gives +32 from ticker and prices (sold side +37.5); the gap output
  is noise without news and cancels it in the sum. Consistent with arch7 (model trained on prices only: +49 on the sample).
- The ticker line adds little once headlines are there (prices hidden +49 vs headlines only +45 to +48).
- Slides: `results_slide.png` (`make_results_slide.py`), `architecture_slide_4x2.png` / `_2x4.png`, `architecture_pipeline.png`,
  `architecture_arch6.png`, `comparison_papers_vs_ours.png`, `project_description.txt`. User wants slide figures on the whole
  test set, not samples.

### Literature, verified by reading the papers (2026-12-13)

Read in full unless noted. All returns are long-short, before costs unless noted.

- **Lopez-Lira & Tang** (arXiv 2304.07619 v6): GPT-4 zero-shot, one headline + company name -> YES/NO/UNKNOWN. Web-scraped
  headlines timed via RavenPack, Oct 2021 - May 2024, 4,123 US stocks. News before 9am or after 4pm: buy at open, sell at close.
  34 bp/day (short side 26, long 8). By size: small 73, medium 28, **large 0**. 10 bp round-trip cost -> ~15 bp; 20 bp -> negative.
  Value-weighted 5 bp. Sharpe fell every year 2021 -> 2024. Drops "stock-gain/stock-loss" headlines and near-duplicates.
- **Glasserman & Lin** (arXiv 2309.17322): GPT-3.5, same prompt; company names replaced by a nonsense word. In the model's
  training period anonymised does better (31 vs 25 bp all stocks; 14 vs 11 S&P 500): the "distraction effect" outweighs look-ahead.
  Out-of-sample with names: 16 bp (all), 6 bp (S&P 500).
- **Guo & Hauptmann** (arXiv 2407.18103): DeBERTa / Mistral-7B / Llama3-8B, LoRA rank 4, lr 1e-5, 10 epochs; a stock's news over a
  look-back window concatenated; target = **one-month** forward return (MSE); deciles, **monthly** rebalancing; 2003-2019, test 2015-19.
  NA long-short 13-20%/yr. Mean of token states beats last token in EU/EM, mixed in NA. Not comparable with bp/day.
- **Ke, Kelly & Xiu** (Aug 2019 draft): word-count model (SESTM) on Dow Jones Newswires 1989-2017, trained on the sign of the 3-day
  return around the article; long 50 / short 50 stocks, open-to-open the day after. Equal-weighted 33 bp/day, value-weighted 10.
  Small stocks ~4x large. Here the long side is stronger than the short side. After 10 bp costs with turnover control: ~11-14 bp.
- **Chen, Kelly & Xiu** (authors' slides April 2025 only; SSRN blocked): frozen LLM embeddings (mean of all tokens) + ridge, Thomson
  Reuters 1996-2019, 16 countries. LLMs beat word models on full articles, but on headline-only alerts word models match them
  ("speed overshadows precision"); bigger models not monotonically better; masking company identity changes nothing.
- **Kirtac & Germano** (FRL 2024, arXiv 2412.19245): OPT/BERT/FinBERT; the 74% accuracy is on a random (not chronological) split with a
  label window that includes the publication day - not a forecasting accuracy.
- **Tetlock 2007**: WSJ column pessimism -> Dow next day -8 bp, reversed within the week; 4.4 bp/day strategy.
  **Tetlock et al. 2008** (2006 draft): negative-word share in DJ/WSJ stories, S&P 500, 1980-2004: ~10 bp/day, gone at 9 bp costs.
- **Ding et al. 2015**: Reuters/Bloomberg titles -> up/down, 64-65% accuracy on a 9-month test (index + 15 stocks), days not stated.
  **Xu & Cohen 2018**: tweets + prices, 88 stocks, 58.2% on a 3-month test after removing the 38.7% of days with small moves.

Our numbers for comparison (word-count, Benzinga pre-open, test 2016-2020): large companies +13 to +17, all 1,650 stocks +34,
least-traded half +75.

### Hardware limits (measured 2026-12-12)

Two GPU runs at once push the CPU to 95 C (critical 100). One run sits at 72-89 C with short peaks. Run one job at a
time. `hardware_log.csv` is the log of a watchdog script that paused training above 92 C CPU / 90 C GPU.

### Why arch3 uses different timing

In arch1 and arch2 the news is already priced in by the time the prediction is made. arch3 instead uses
headlines published before the 09:30 New York open of day T and prices up to the close of T-1, and
predicts whether close T is above close T-1. It also reports the same predictions against close T above
open T (the tradeable variant). Its numbers are not directly comparable with arch1 and arch2.

### arch3 prompt format

```
AAPL|Apple Inc.|Technology|Consumer Electronics|<short description>
P -3,-12,10; -1,40,10; -26,47,10; -23,-6,10; 23,14,10 | 20d -62,192
N0: <own headline since the previous open>
N1: <own headline one session earlier>
M: MSFT|Technology|<headline about another company>
Today:
```

`P` entries are previous days, oldest first: stock change, market change (tenths of a percent), volume
vs 20-day average (x10). The MLP head reads Qwen's last hidden state after `Today:`; its last layer is
zero-initialised so training starts at exactly 0.6931. Output `p_up`, and `score_up = 2 * p_up - 1`.

### arch3 defaults

8,000 training examples, 1,500 validation, 4,000 test, 1,500 recent; 5 history days, 8 own and 12 market
headlines; LoRA r=16, `LR = 5e-5`, `HEAD_LR = 5e-4`; checkpoint every 100 steps, progress every 10;
training and evaluation both resume. Files in `data/` are named after the settings and the model, so
different configurations do not overwrite each other. The `results/` folder is shared, so change `ARCH`
when running a second variant that should be kept.

## Next steps

State on 2026-12-13 after the autonomous session:

- **Forecasting:** the only setup with a signal confirmed on validation and test is arch5 (Benzinga pre-open headlines ->
  open-to-close vs SPY): about +15 to +18 bp/day long-short before costs, AUC 0.508-0.511. Qwen-0.6B, Qwen-1.7B and
  word counts all land there; size targets, recap filter and ensembling did not move it. Next-day and next-week
  direction from the other sources: no signal.
- **Reading:** Qwen beats word counts once it has enough data (0.624 vs 0.607).
- The working training setup is in `arch4_qwen_reading_week.ipynb` / `arch5_qwen_preopen.ipynb` (standardised head
  input, mean over tokens, LR 1e-4, HEAD_LR 1e-3). Use it for any new Qwen architecture.

Ideas not yet tried:

1. Subtract realistic trading costs from the arch5 long-short (open and close auctions, spread by company size).
2. Add the user's own Finnhub export (Nov 2025 to Nov 2026) - a second source with real clock times and a true
   out-of-sample period; Benzinga ends mid-2020.
3. arch5 restricted to stock-days with 2+ headlines or to earnings days. First look from the saved base predictions: test
   long-short on 2+ headline days +38 +- 8 (Qwen), +27 +- 7 (words) vs +14 / +9 on 1-headline days; validation
   +13 +- 17, so not confirmed. Worth a run trained and evaluated on those rows only.
4. Finish arch1 scoring locally (notebook only in the chat uploads), mainly for completeness.
5. Check why 63% of `fnspid_news` rows have no ticker tag.

## Working preferences of the user

- For small changes, give the replacement cell or line to paste, and say what must be re-run.
  Send or rewrite a whole notebook only for large changes or a new architecture.
- Prefers short runs and visible progress; asked for evaluation to take about 15 minutes.
- Wants each architecture in its own notebook and its own folder.
