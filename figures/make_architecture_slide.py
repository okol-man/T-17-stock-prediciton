"""Draws the model step by step as a compact card grid for slides. White background, no title or legend.
   architecture_slide_4x2.png : 4 columns x 2 rows (a wide strip)
   architecture_slide_2x4.png : 2 columns x 4 rows (half a slide wide)"""
import textwrap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
INK, ARR = "#1c2333", "#7b8494"
C = {"in": ("#e3f4ee", "#1f9d7a"), "qwen": ("#ebe7fb", "#6a55d8"), "head": ("#eef0f3", "#6b7482"), "out": ("#fdf1d6", "#c98a12"), "use": ("#e6f0fb", "#2f73c9")}
TAG = {"trained": "#c0392b", "frozen": "#2f73c9", "fixed": "#6b7482", "input": "#1f9d7a", "output": "#c98a12", "use": "#2f73c9"}
cards = [
 ("in", "1  Prompt", "ticker · 5 days of prices · headlines", "input",
  "Everything known about one stock before the open, as one short text. Headlines carry the signal; prices and ticker add context. Tokenised into numbers for Qwen."),
 ("qwen", "2  Qwen3-0.6B-Base", "28 layers · 0.6 billion weights", "frozen",
  "Pretrained language model: already understands English, numbers and finance terms, so it can read \"EPS $0.46 vs $0.45 est\" as a beat. Base version, not chat."),
 ("qwen", "3  LoRA adapters", "rank 16, inside every Qwen layer", "trained",
  "Small trainable additions (under 2% of Qwen) that teach it this task. Training all weights would not fit in 6 GB and would overfit."),
 ("qwen", "4  Average over tokens", "→ 1,024 numbers per prompt", "fixed",
  "Turns one state per token into one summary of the whole prompt, using every headline equally."),
 ("qwen", "5  Standardise", "subtract mean, divide by spread", "fixed",
  "Qwen's summaries are about 96% identical across prompts. This removes the shared part so the differences show. Without it: the same answer for every stock."),
 ("head", "6  Output network", "1,024 → 256 → 2", "trained",
  "Small network that turns the summary into two predictions. Starts at zero: \"no opinion\" until the data says otherwise."),
 ("out", "7  Two outputs", "① opening gap    ② open-to-close", "output",
  "② is the prediction: beat or lag the market from open to close. ① is the jump at the open: not tradeable, but it teaches the model to read news."),
 ("use", "8  Daily ranking", "sort today's stocks by output ②", "use",
  "Stocks are compared here, outside the model: top fifth vs bottom fifth. The market's own move cancels between them."),
]
def draw(ncol, nrow, CW, wrap, name, lines=5):
    GX, GY, LH = 4.6, 4.6, 2.75; CH = 11.6 + lines * LH
    W, H = ncol * CW + (ncol - 1) * GX, nrow * CH + (nrow - 1) * GY
    fig, ax = plt.subplots(figsize=(W / 10, H / 10)); fig.patch.set_facecolor("white"); ax.set_position([0, 0, 1, 1]); ax.set_xlim(-0.6, W + 0.6); ax.set_ylim(-0.6, H + 0.6); ax.axis("off")
    pos = []
    for i, (kind, title, sub, tag, text) in enumerate(cards):
        r, c = divmod(i, ncol); x, y = c * (CW + GX), H - (r + 1) * CH - r * GY; pos.append((x, y)); face, edge = C[kind]
        ax.add_patch(FancyBboxPatch((x, y), CW, CH, boxstyle="round,pad=0,rounding_size=1.4", facecolor=face, edgecolor=edge, linewidth=1.8))
        ax.text(x + 2, y + CH - 3.3, title, color=INK, fontsize=14, weight="bold", va="center")
        ax.text(x + CW - 1.7, y + CH - 3.2, tag, ha="right", va="center", color="white", fontsize=8.8, weight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor=TAG[tag], edgecolor="none"))
        ax.text(x + 2, y + CH - 7.0, sub, color=edge, fontsize=10.3, weight="bold", va="center")
        for k, line in enumerate(textwrap.wrap(text, wrap)): ax.text(x + 2, y + CH - 10.9 - k * LH, line.replace("$", r"\$"), color="#333b49", fontsize=10.2, va="center")
    def arr(p, q): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=17, color=ARR, linewidth=1.9, shrinkA=0, shrinkB=0))
    for i in range(len(cards) - 1):
        (x, y), (x2, y2) = pos[i], pos[i + 1]
        if (i + 1) % ncol: arr((x + CW, y + CH / 2), (x2, y2 + CH / 2))
        else:
            ym = y - GY / 2
            ax.plot([x + CW / 2, x + CW / 2, x2 + CW / 2], [y, ym, ym], color=ARR, linewidth=1.9, solid_capstyle="round"); arr((x2 + CW / 2, ym), (x2 + CW / 2, y2 + CH))
    fig.savefig(name, dpi=200, facecolor="white"); print(name, [len(textwrap.wrap(t[4], wrap)) for t in cards])
draw(4, 2, 37.5, 41, "architecture_slide_4x2.png", lines=4)
draw(2, 4, 46.0, 52, "architecture_slide_2x4.png", lines=4)
