"""Draws architecture_pipeline.png: the model step by step, with the function of each part. White background."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
INK, MUTED = "#1c2333", "#5b6577"
C = {"in": ("#e3f4ee", "#1f9d7a"), "qwen": ("#ebe7fb", "#6a55d8"), "head": ("#eef0f3", "#6b7482"), "out": ("#fdf1d6", "#c98a12"), "use": ("#e6f0fb", "#2f73c9")}
rows = [
 ("in", "1  Prompt", "ticker · 5 days of prices · pre-open headlines", "input",
  ["Everything known about one stock before the open, written as one short text (about 95 tokens).",
   "Headlines carry the signal. Prices and ticker add context: is this good news after a fall or after a run-up?",
   "Only information from before the open is allowed in, so the prediction could really have been made in time."]),
 ("in", "2  Tokeniser", "text → token numbers", "fixed",
  ["Cuts the text into the word pieces Qwen was trained on and turns them into numbers.",
   "Needed because the network works on numbers, not letters. It is Qwen's own tokeniser, unchanged."]),
 ("qwen", "3  Qwen3-0.6B-Base", "28 layers · 0.6 billion weights", "frozen",
  ["A pretrained language model: it already understands English, companies, numbers and finance vocabulary.",
   "This is what lets it read \"EPS of $0.46 vs $0.45 Est\" as a beat, which a word-count model cannot.",
   "The base version is used, not the chat version: we need its internal understanding, not a written answer."]),
 ("qwen", "4  LoRA adapters", "rank 16, inside every layer of Qwen", "trained",
  ["Small trainable additions (under 2% of Qwen's size) attached to each layer, while Qwen's own weights stay fixed.",
   "They teach Qwen what matters for this task, such as which kinds of headline are followed by which moves.",
   "Needed because training all 0.6 billion weights would not fit in 6 GB of GPU memory and would overfit quickly."]),
 ("qwen", "5  Average over all tokens", "one state per token → 1,024 numbers per prompt", "fixed",
  ["Qwen gives one state per token; the output network needs one summary of the whole prompt.",
   "Averaging uses every headline equally. Reading only the last token worked worse here and in the literature."]),
 ("qwen", "6  Standardise", "each number: subtract mean, divide by spread", "fixed",
  ["Qwen's summaries of different prompts are about 96% identical; the useful differences are a small part on top.",
   "This step removes the shared part and rescales the rest, so the differences between prompts become visible.",
   "Without it the model gave the same answer for every stock. That was the fault in the first runs."]),
 ("head", "7  Output network", "1,024 → 256 → 2", "trained",
  ["A small two-layer network that turns the 1,024-number summary into the two predictions.",
   "Its last layer starts at zero, so training begins from \"no opinion\" and moves only where the data supports it."]),
 ("out", "8  Two outputs", "① opening gap     ② open-to-close", "output",
  ["② is the prediction: how much the stock will beat or lag the market from today's open to today's close.",
   "① predicts the jump at the open. It cannot be traded, but it is easy to learn and teaches the model to read news.",
   "Both share steps 3-7, so what the model learns for ① improves what ② has to work with."]),
 ("use", "9  Daily ranking", "sort all of today's stocks by output ②", "use",
  ["The model scores one stock at a time; the comparison between stocks happens here, outside the model.",
   "Top fifth = expected to do best, bottom fifth = expected to do worst. The market's own move cancels between them.",
   "This is where the result is measured: how much the top fifth beat the bottom fifth (long-short)."]),
]
BH, GAP = 13.0, 4.0; n = len(rows); top = n * (BH + GAP)
fig, ax = plt.subplots(figsize=(17, 0.128 * top + 2.2)); fig.patch.set_facecolor("white"); ax.set_facecolor("white")
ax.set_xlim(0, 170); ax.set_ylim(-12, top + 12); ax.axis("off")
ax.text(4, top + 8.2, "How the model works, step by step", color=INK, fontsize=20, weight="bold")
ax.text(4, top + 3.6, "arch6: Qwen3-0.6B-Base with LoRA. One stock and one morning go in; one prediction comes out; the day's stocks are then ranked.", color=MUTED, fontsize=11.5)
BX, BW, EX = 14, 50, 70
badge_col = {"trained": "#c0392b", "frozen": "#2f73c9", "fixed": "#6b7482", "input": "#1f9d7a", "output": "#c98a12", "use": "#2f73c9"}
ys = []
for i, (kind, title, sub, badge, expl) in enumerate(rows):
    y = top - (i + 1) * (BH + GAP) + GAP; ys.append(y); face, edge = C[kind]
    ax.add_patch(FancyBboxPatch((BX, y), BW, BH, boxstyle="round,pad=0,rounding_size=1.8", facecolor=face, edgecolor=edge, linewidth=1.8))
    ax.text(BX + BW / 2, y + BH * 0.63, title, ha="center", va="center", color=INK, fontsize=13.5, weight="bold")
    ax.text(BX + BW / 2, y + BH * 0.30, sub, ha="center", va="center", color="#3c4556", fontsize=10.2)
    ax.text(BX + BW - 1.6, y + BH - 1.9, badge, ha="right", va="center", color="white", fontsize=8.6, weight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=badge_col[badge], edgecolor="none"))
    for k, line in enumerate(expl):
        ax.text(EX, y + BH - 2.6 - k * 3.9, ("•  " if True else "") + line.replace("$", r"\$"), color=INK if k == 0 else "#39414f", fontsize=10.3, va="center")
    if i < n - 1:
        ax.add_patch(FancyArrowPatch((BX + BW / 2, y), (BX + BW / 2, y - GAP), arrowstyle="-|>", mutation_scale=17, color="#7b8494", linewidth=1.7, shrinkA=0, shrinkB=0))
# training loop: from the outputs back up to the trained parts
y_out, y_head, y_lora = ys[7], ys[6], ys[3]; lx = 7.5
ax.plot([BX, lx, lx], [y_out + BH / 2, y_out + BH / 2, y_lora + BH / 2], color="#c0392b", linewidth=1.6, linestyle=(0, (5, 3)))
for yy in (y_lora, y_head):
    ax.add_patch(FancyArrowPatch((lx, yy + BH / 2), (BX, yy + BH / 2), arrowstyle="-|>", mutation_scale=15, color="#c0392b", linewidth=1.6, linestyle=(0, (5, 3)), shrinkA=0, shrinkB=0))
ax.text(lx - 1.6, (y_out + y_lora) / 2 + BH / 2, "training only: compare both outputs with what really happened, then adjust the trained parts", rotation=90, ha="center", va="center", color="#c0392b", fontsize=9.6)
# legend and footer
lg = [("trained", "changed during training"), ("frozen", "pretrained, never changed"), ("fixed", "a calculation, nothing to learn")]
x = 4
for b, t in lg:
    ax.text(x, -2.2, b, color="white", fontsize=8.8, weight="bold", va="center", bbox=dict(boxstyle="round,pad=0.28", facecolor=badge_col[b], edgecolor="none"))
    ax.text(x + 8.5, -2.2, t, color=MUTED, fontsize=10, va="center"); x += 46
ax.text(4, -7.4, "Training: steps 1-8 on 48,000 past examples (2010-2014); the real moves are known, so the error on both outputs is fed back.   "
        "Use: steps 1-9 every morning; no feedback, only scoring and ranking.", color=MUTED, fontsize=10)
fig.savefig("architecture_pipeline.png", dpi=170, bbox_inches="tight", facecolor="white")
