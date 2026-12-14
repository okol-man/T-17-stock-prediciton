"""Draws architecture_arch6.png: the best model (arch6) with its data, training settings and results."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
BG, FG, MUTED = "#16181d", "#e8eaed", "#9aa3b2"
GREEN, GREEN_E, PURPLE, PURPLE_E, GREY, GREY_E, AMBER, AMBER_E = "#0f4a3f", "#2fbf9a", "#3b2f87", "#8f7df0", "#3a3d45", "#8a8f9c", "#5a4310", "#e0a93a"
fig, ax = plt.subplots(figsize=(17, 12.5)); fig.patch.set_facecolor(BG); ax.set_facecolor(BG); ax.set_xlim(0, 170); ax.set_ylim(0, 125); ax.axis("off")
def box(x, y, w, h, title, sub="", face=GREY, edge=GREY_E, ts=13, ss=10.2, mono=False, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", facecolor=face, edgecolor=edge, linewidth=1.3))
    tx = x + w / 2 if align == "center" else x + 2.2
    lines = sub.count("\n") + 1 if sub else 0
    ty = y + h / 2 + (1.55 * lines if sub else 0)
    ax.text(tx, ty if sub else y + h / 2, title, ha=align, va="center", color=FG, fontsize=ts, weight="bold")
    if sub: ax.text(tx, ty - 2.6, sub, ha=align, va="top", color="#c9ced8", fontsize=ss, family="monospace" if mono else None, linespacing=1.45)
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, color=MUTED, linewidth=1.5, shrinkA=0, shrinkB=0))
ax.text(4, 120.5, "arch6: pre-open news → which stocks beat the market from open to close", color=FG, fontsize=18, weight="bold")
ax.text(4, 116.6, "Qwen3-0.6B-Base fine-tuned with LoRA, one prompt per stock per morning. Study project, not for trading.", color=MUTED, fontsize=11.5)

# ---- left column: the pipeline ----
X, Wd = 4, 92
box(X, 90, Wd, 23, "", "", face=GREEN, edge=GREEN_E)
ax.text(X + 2.2, 110.2, "Input prompt  (about 95 tokens, at most 512)", color=FG, fontsize=13, weight="bold", va="center")
ax.text(X + 2.2, 107.6, "BKU\nP -24,-11,11; 6,10,13; -6,-2,6; -7,4,6; 8,2,8 | 20d -47,20\nH: BankUnited, Inc. Reports Q2 EPS of \\$0.46 vs \\$0.45 Est\nOpen:",
        color="#eaf7f2", fontsize=10, family="monospace", va="top", linespacing=1.32)
for yy, t in [(96.6, "Line 1: ticker.  Line 2: last 5 days of stock and market change (0.1%), volume (10 = normal) | 20-day totals."),
              (94.1, "H lines: up to 12 Benzinga headlines, 110 characters each, published after yesterday's close"),
              (91.6, "and at least 5 minutes before today's open.   Prices end at yesterday's close.   No date.")]:
    ax.text(X + 2.2, yy, t, color="#9fd9c7", fontsize=8.9, va="center")
arrow(X + Wd / 2, 90, X + Wd / 2, 87.5)
box(X, 73.5, Wd, 14, "Qwen3-0.6B-Base  +  LoRA adapters",
    "0.6 billion parameters, 28 layers, state size 1,024.  Qwen's weights are frozen.\nLoRA rank 16, alpha 32, dropout 0.05, on all attention and feed-forward projections (trained).", face=PURPLE, edge=PURPLE_E)
arrow(X + Wd / 2, 73.5, X + Wd / 2, 69)
box(X, 59, 44, 10, "Average over all tokens", "final-layer state → 1,024 numbers", face=PURPLE, edge=PURPLE_E)
box(X + 48, 59, 44, 10, "Standardise", "each number: − mean, ÷ spread\n(fixed, from 512 training prompts)", face=PURPLE, edge=PURPLE_E)
arrow(X + 44, 64, X + 48, 64); arrow(X + 70, 59, X + 70, 54.5)
box(X, 43.5, Wd, 11, "Output network (trained)", "Linear 1,024 → 256   ·   GELU   ·   Dropout 0.1   ·   Linear 256 → 2 (starts at zero)", face=GREY, edge=GREY_E)
arrow(X + 22, 43.5, X + 22, 38.5); arrow(X + 70, 43.5, X + 70, 38.5)
box(X, 27.5, 44, 11, "Output 1: opening gap", "open vs yesterday's close, minus the market\n(not tradeable; helps it learn to read)", face=GREY, edge=GREY_E, ss=9.4)
box(X + 48, 27.5, 44, 11, "Output 2: open-to-close", "close vs open of today, minus the market\n(the tradeable one)", face=AMBER, edge=AMBER_E, ss=9.4)
arrow(X + 22, 27.5, X + 40, 22.5); arrow(X + 70, 27.5, X + 52, 22.5)
box(X + 10, 10.5, 72, 12, "Daily ranking", "score = output 1 + output 2 (each ÷ its spread), or output 2 alone\nsort the day's stocks → top fifth vs bottom fifth = long-short", face=GREY, edge=GREY_E)
ax.text(X, 5.6, "Targets: each move minus the market's (SPY), divided by its training-period spread, capped at ±3.  Loss: smooth L1 on both outputs.", color=MUTED, fontsize=9.8)
ax.text(X, 2.2, "1 bp = 0.01%.  AUC 0.50 = no skill.  Survivors only; most of the return comes from short-selling small stocks.", color=MUTED, fontsize=9.8)

# ---- right column: facts ----
RX, RW = 102, 64
def panel(y, h, title, rows, edge=GREY_E):
    ax.add_patch(FancyBboxPatch((RX, y), RW, h, boxstyle="round,pad=0,rounding_size=1.6", facecolor="#1d2027", edgecolor=edge, linewidth=1.2))
    ax.text(RX + 2.5, y + h - 3.2, title, color=FG, fontsize=12.5, weight="bold")
    for k, (a, b) in enumerate(rows):
        yy = y + h - 7.6 - k * 3.4
        ax.text(RX + 2.5, yy, a, color=MUTED, fontsize=10.2, va="center"); ax.text(RX + RW - 2.5, yy, b, color=FG, fontsize=10.2, va="center", ha="right")
panel(82.5, 30.5, "Data", [("Headlines", "Benzinga (Hugging Face), real clock times"), ("Prices", "Yahoo Finance, daily, adjusted"), ("Market", "SPY"),
                        ("Training   2010 – 2014", "48,000 of 100,001 stock-days"), ("Validation   2015", "20,516 stock-days"), ("Test   2016 – mid-2020", "109,577 stock-days, 1,620 companies"),
                        ("Filters", "close ≥ $1, moves capped at ±30%")], GREEN_E)
panel(49.5, 30.5, "Training", [("Trained parts", "LoRA adapters + output network"), ("Optimiser", "AdamW, weight decay 0.01"), ("Learning rate", "1e-4 adapters, 1e-3 output network"),
                             ("Schedule", "5% warm-up, cosine decay"), ("Batch", "8 prompts × 2 accumulated"), ("Precision", "bfloat16, gradient checkpointing"),
                             ("Length", "1 pass, 3,000 steps, 75 min (RTX 3060, 6 GB)")], PURPLE_E)
panel(9.5, 37.5, "Results  (before trading costs)", [("All stocks, test: within-day AUC", "0.521 ± 0.002"), ("All stocks, test: long-short", "+66.4 ± 5.2 bp/day"),
                             ("    of which sold side / bought side", "+48 / +18 bp/day"), ("Word-count model, same data", "+34.5 ± 4.2 bp/day"),
                             ("418 large companies", "+25.8 ± 4.6 bp/day"), ("Least-traded half", "+143 ± 14 bp/day"),
                             ("Headlines only (ticker, prices hidden)", "+58 ± 9 bp/day"), ("No headlines (ticker + prices)", "−9 ± 10 bp/day"),
                             ("48 large companies, Nov 2025 – Nov 2026", "+6.1 ± 8.0 bp/day")], AMBER_E)
fig.savefig("architecture_arch6.png", dpi=170, bbox_inches="tight", facecolor=BG)
