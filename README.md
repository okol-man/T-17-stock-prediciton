# Pre-open news and same-day stock returns with a small fine-tuned language model

A study project: can a small open language model, reading the headlines published before the market opens,
tell which stocks will do better than the market from that day's open to its close?

**Short answer.** On past data (2016 to mid-2020) yes, slightly but measurably, and about twice as well as a
word-count baseline. The effect is concentrated in small, thinly traded stocks and on the side that would have to
be sold short, it is before trading costs, and it did not show up on a small sample from 2025–2026.
This is not a trading system.

![Results](figures/results_slide.png)

## The task

For one stock on one morning the model gets a short text prompt:

```
BKU
P -24,-11,11; 6,10,13; -6,-2,6; -7,4,6; 8,2,8 | 20d -47,20
H: BankUnited, Inc. Reports Q2 EPS of $0.46 vs $0.45 Est
Open:
```

| Line | Content |
|---|---|
| 1 | Ticker |
| 2 | Last five trading days, oldest first: stock change, market change (tenths of a percent), volume relative to its 20-day average (10 = normal). Then the 20-day change of stock and market. Ends at the previous close. |
| `H:` | Up to 12 Benzinga headlines about the company, published after the previous close and at least 5 minutes before the open |

It predicts how much the stock will beat or lag the market (SPY) between that day's open and close.
Each day the stocks are sorted by the prediction, and the top fifth is compared with the bottom fifth.

## The model

![Model](figures/architecture_slide_4x2.png)

Qwen3-0.6B-Base with LoRA adapters (rank 16). The final-layer token states are averaged, standardised, and passed
to a small network with two outputs: the opening gap (a teaching signal that cannot be traded) and the
open-to-close move (the prediction). Training takes 75 minutes on a laptop GPU with 6 GB.

One detail mattered more than any other: without the standardising step the model returns the same answer for every
stock, because Qwen's summaries of different prompts are about 96% identical. The first runs of this project failed
for that reason.

## Results

Test period January 2016 to June 2020: 1,119 trading days, 109,577 stock-days, 1,620 companies. Trained on
2010–2014, validated on 2015. Before trading costs. 1 bp = 0.01%. ± is the standard error across test days.
AUC is computed within each day and averaged; 0.50 is no skill.

| Stocks | Model | Long-short, bp/day | AUC |
|---|---|---|---|
| All 1,620 | Qwen-0.6B + LoRA | +69.0 ± 5.1 | 0.524 ± 0.002 |
| | Word-count baseline (TF-IDF + ridge) | +34.5 ± 4.2 | 0.511 ± 0.002 |
| 418 large companies | Qwen-0.6B + LoRA | +17.5 ± 4.5 | 0.509 ± 0.003 |
| | Word-count baseline | +13.1 ± 3.7 | 0.505 ± 0.003 |
| Least-traded half | Qwen-0.6B + LoRA | +160.6 ± 15.1 | 0.548 ± 0.004 |
| | Word-count baseline | +75.1 ± 12.7 | 0.524 ± 0.004 |

Stocks are ranked by the open-to-close output. Ranking by both outputs added gives +66.4 ± 5.2 (AUC 0.521) for
all stocks; some of the older figures and notes in `docs/` and `figures/` quote that version.

### What the model relies on

The trained model scored again on the whole test set with parts of the prompt hidden:

| Prompt | Long-short, bp/day | AUC |
|---|---|---|
| Full | +69.0 ± 5.1 | 0.524 ± 0.002 |
| Prices hidden (ticker and headlines) | +49.4 ± 4.5 | 0.517 ± 0.002 |
| Headlines hidden (ticker and prices) | +32.3 ± 5.1 | 0.511 ± 0.002 |

Headlines are the main source. The part that remains without them is a price pattern, not news reading: small,
recently volatile stocks tend to fall behind after the open (a simple rule that prefers calm stocks gives +50).

### What did not work

| Attempt | Result |
|---|---|
| Next-day direction from headlines that only have a date, large companies | No signal (AUC 0.50–0.51) |
| Plain "up or down" as the target | Accuracy equal to always guessing "up" |
| Next week's direction from a week of headlines | No signal |
| A larger model (Qwen3-1.7B) on large companies | No better than 0.6B |
| Applying the all-stocks model to 48 large companies, Nov 2025 – Nov 2026 | −6 ± 9 bp/day, AUC 0.493 ± 0.009 |

The full history, including the dead ends and the checks behind each claim, is in
[docs/lab_notes.md](docs/lab_notes.md).

### Next to the literature

| Paper | Model | Long-short, bp/day, before costs |
|---|---|---|
| Lopez-Lira & Tang 2023 (arXiv 2304.07619) | GPT-4, not trained | 34 (small stocks 73, large 0) |
| Ke, Kelly & Xiu 2019 (NBER w26186) | Trained word-count model | 33 equal-weighted, 10 size-weighted |
| Chen, Kelly & Xiu 2022 (from the authors' slides) | Frozen LLM embeddings + regression | about 22 |
| Glasserman & Lin 2023 (arXiv 2309.17322) | GPT-3.5, not trained | 16–31 (S&P 500: 6–14) |

Our word-count baseline lands on the published numbers. The fine-tuned model scores higher, but this is not
evidence that it beats those models: it also uses prices, it keeps headlines that report price moves, the years
differ, and our data is weaker (see below). None of the four fine-tunes a language model; ours does.

## Limitations

- **Before costs.** Both sides are replaced every day, so a 10 bp round-trip cost removes about 20 bp. For thinly
  traded stocks realistic costs are much higher.
- **Mostly the sold side of small stocks**, which is expensive or impossible to short.
- **Survivors only.** Yahoo Finance had prices for about half the tickers; delisted companies are missing.
- **Free price data.** Opening prices of small stocks are unreliable; daily moves are capped at ±30%.
- **One news source, ending in mid-2020.** Only Benzinga's timestamps passed the timing check.
- **Not confirmed on recent data**, and each configuration was trained once (one random seed).
- **Ticker matching by today's symbol**, and headlines that list many companies are given to all of them.

## Repository layout

```
model/                       the trained model: LoRA adapters, output network, loader script
arch6_allstocks_preopen/     the final pipeline (all stocks)
  get_headlines.py           1. Benzinga headlines for all tickers (Hugging Face, needs HF_TOKEN)
  get_prices.py              2. daily prices from Yahoo Finance
  get_prices_retry.py           second pass for tickers Yahoo refused (rate limit)
  wordcount_test.py          3. word-count baseline, by company size
  build_examples.py          4. prompts and targets for Qwen
  run_qwen.py                5. train (LoRA) and score; writes results/
  recompute_metrics.py          the README numbers from the saved predictions (no GPU)
  report_by_size.py             results by company size, Qwen and baseline together
  ablate_full.py                whole-test-set scoring with parts of the prompt hidden
  check_source.py               is it news, volatility or company identity?
  prevday_test.py, prevday_qwen.py   does the previous day's news predict the next day?
  history_wordcount.py          does a longer news history help? (word-count)
  sp100.py                      S&P 100 companies only
  results/                   metrics, config, test predictions, hidden-prompt scores
arch7_input_ablation/        separate models trained on headlines only / prices only
arch5_finnhub_2026/          out-of-sample check on a 2025–2026 Finnhub export
notebooks/                   earlier experiments (arch0–arch5), dataset builder, comparison of all runs
<arch>/results/              metrics.csv and config.json of every run
figures/                     slides and diagrams, each with the script that draws it
docs/lab_notes.md            running notes: every experiment, result and correction
docs/project_description.txt formal description with formulas
```

## Using the trained model

The repository contains everything that was trained (41 MB): the LoRA adapters and the output network with its
standardisation values. The base model, Qwen3-0.6B-Base (about 1.2 GB), is public and is downloaded from Hugging Face
on first use; no token is needed.

```bash
python model/load_model.py
```

builds the model and scores three example prompts. From Python:

```python
from model.load_model import PreopenModel, make_prompt

m = PreopenModel()                      # downloads Qwen, attaches the adapters, loads the output network
prompt = make_prompt("BKU",
                     days=[(-2.4, -1.1, 1.1), (0.6, 1.0, 1.3), (-0.6, -0.2, 0.6), (-0.7, 0.4, 0.6), (0.8, 0.2, 0.8)],
                     stock_20d=-4.7, market_20d=2.0,
                     headlines=["BankUnited, Inc. Reports Q2 EPS of $0.46 vs $0.45 Est"])
m.score([prompt])                       # [[opening gap, open-to-close]]
```

`days` are the last five trading days, oldest first: stock change in percent, market change in percent, volume divided
by its 20-day average. The outputs are in units of the target's training-period standard deviation (`model/model_info.json`
has the scale). The model was trained to rank one day's stocks against each other, so a single score means little by
itself. It runs on a GPU or, more slowly, on a CPU.

Rebuilt this way, the model reproduces the saved test predictions (correlation 0.9999 on 600 random test stock-days).

## Reproducing

Python 3.12 and a CUDA GPU with at least 6 GB. Run everything from the repository root.

```bash
pip install -r requirements.txt
```

```bash
HF_TOKEN=<your token> python arch6_allstocks_preopen/get_headlines.py
```

```bash
python arch6_allstocks_preopen/get_prices.py
```

```bash
python arch6_allstocks_preopen/get_prices_retry.py
```

```bash
python arch6_allstocks_preopen/wordcount_test.py
```

```bash
python arch6_allstocks_preopen/build_examples.py
```

```bash
python arch6_allstocks_preopen/run_qwen.py
```

Notes:

- The Hugging Face collection `Brianferrell787/financial-news-multisource` is access-restricted; request access
  there first.
- `wordcount_test.py`, `report_by_size.py`, `prevday_test.py` and `history_wordcount.py` flag the "418 large
  companies" using `dataset/metadata.parquet`, which `notebooks/build_dataset_colab.ipynb` builds.
- Yahoo limits the number of symbols per session; `get_prices_retry.py` fetches what the first pass missed.
- Training resumes from its last checkpoint if interrupted, and scoring is saved in parts.
- The notebooks were written for Google Colab. Outside Colab they use the current folder as the project root, so
  start Jupyter from the repository root.

The main numbers can be recomputed without a GPU or any download, from the saved test predictions:

```bash
python arch6_allstocks_preopen/recompute_metrics.py
```

It reads `arch6_allstocks_preopen/results/predictions.parquet` (one row per validation and test stock-day with the
model's outputs and the realised returns) and `ablation_full.parquet` (the hidden-prompt scores).

## What is not included

- The news and price data (third-party; download with the scripts above).
- The adapters of the other runs (arch4, arch5, arch7) and all training checkpoints; recreate with the scripts.
- The base model, which is downloaded from Hugging Face.
- The user's Finnhub export used in `arch5_finnhub_2026/`.

## Hardware

RTX 3060 Laptop GPU (6 GB), 14 GB RAM. One job at a time: two GPU jobs together push the CPU to 95 °C.
Qwen3-0.6B trains at batch 8 in about 3 GB; Qwen3-1.7B fits at batch 4 (5.7 GB).
