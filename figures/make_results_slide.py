"""Draws results_slide.png: one 16:9 results slide. White background."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"; BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9aa3b0"
fig = plt.figure(figsize=(16, 9)); fig.patch.set_facecolor("white")
def clean(ax):
    for s in ["top", "right", "bottom"]: ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#b5b5b5"); ax.tick_params(axis="x", bottom=False, labelbottom=False); ax.tick_params(axis="y", length=0, labelsize=12.5, colors=INK)

# ---------- A: model vs baseline ----------
ax = fig.add_axes([0.158, 0.585, 0.395, 0.285]); clean(ax)
groups = ["All 1,620 stocks", "418 large companies", "Least-traded half"]
q, qe = [69.0, 17.5, 160.6], [5.1, 4.5, 15.1]; w, we = [34.5, 13.1, 75.1], [4.2, 3.7, 12.7]
qa = ["0.524 ± 0.002", "0.509 ± 0.003", "0.548 ± 0.004"]; wa = ["0.511 ± 0.002", "0.505 ± 0.003", "0.524 ± 0.004"]
h = 0.34
for i in range(3):
    y = 2 - i
    ax.barh(y + h / 2 + 0.02, q[i], h, color=BLUE, xerr=qe[i], error_kw=dict(ecolor="#1b3f73", lw=1.2, capsize=2.5))
    ax.barh(y - h / 2 - 0.02, w[i], h, color=ORANGE, xerr=we[i], error_kw=dict(ecolor="#8a3c12", lw=1.2, capsize=2.5))
    ax.text(q[i] + qe[i] + 3, y + h / 2 + 0.02, f"+{q[i]:.1f} ± {qe[i]:.0f}", va="center", fontsize=12.5, color=INK, weight="bold")
    ax.text(250, y + h / 2 + 0.02, f"AUC {qa[i]}", va="center", fontsize=11, color=MUTED)
    ax.text(w[i] + we[i] + 3, y - h / 2 - 0.02, f"+{w[i]:g} ± {we[i]:.0f}", va="center", fontsize=12.5, color=INK)
    ax.text(250, y - h / 2 - 0.02, f"AUC {wa[i]}", va="center", fontsize=11, color=MUTED)
ax.set_yticks([2, 1, 0]); ax.set_yticklabels(groups); ax.set_xlim(0, 340); ax.set_ylim(-0.6, 2.6)
fig.text(0.03, 0.935, "Fine-tuned Qwen-0.6B vs word-count baseline", fontsize=17, weight="bold", color=INK)
fig.text(0.03, 0.9, "Ranked by the open-to-close output.  Long-short bp/day (1 bp = 0.01%) and AUC.  Test 2016 – mid-2020.", fontsize=11.2, color=MUTED)
fig.patches.extend([plt.Rectangle((0.158, 0.549), 0.011, 0.018, transform=fig.transFigure, color=BLUE), plt.Rectangle((0.30, 0.549), 0.011, 0.018, transform=fig.transFigure, color=ORANGE)])
fig.text(0.174, 0.558, "Qwen-0.6B + LoRA", fontsize=11.5, color=INK, va="center"); fig.text(0.316, 0.558, "Word-count model", fontsize=11.5, color=INK, va="center")

# ---------- B: what the model relies on ----------
ax2 = fig.add_axes([0.158, 0.185, 0.395, 0.225]); clean(ax2)
rows = [("Full prompt", 69.0, 5.1, BLUE), ("Prices hidden", 49.4, 4.5, BLUE), ("Headlines hidden", 32.3, 5.1, BLUE)]
AUCS = {"Full prompt": "0.524 ± 0.002", "Prices hidden": "0.517 ± 0.002", "Headlines hidden": "0.511 ± 0.002"}
ys = []
for i, (name, v, e, c) in enumerate(rows):
    y = len(rows) - 1 - i; ys.append(y)
    if name is None: continue
    ax2.barh(y, v, 0.62, color=c, xerr=e, error_kw=dict(ecolor="#3a3f48", lw=1.2, capsize=2.5))
    ax2.text(max(v, 0) + e + 2.5, y, f"{v:+.1f} ± {e:.0f}".replace("-", "−"), va="center", fontsize=12.5, color=INK, weight="bold" if i == 0 else "normal")
    ax2.text(112, y, f"AUC {AUCS[name]}", va="center", fontsize=11, color=MUTED)
ax2.axvline(0, color="#b5b5b5", lw=1); ax2.set_yticks([y for y, r in zip(ys, rows) if r[0]]); ax2.set_yticklabels([r[0] for r in rows if r[0]]); ax2.set_xlim(0, 165); ax2.set_ylim(-0.7, len(rows) - 0.3)
ax2.spines["left"].set_visible(False)
fig.text(0.03, 0.485, "What does the model rely on?", fontsize=17, weight="bold", color=INK)
fig.text(0.03, 0.452, "The trained model scored again with parts of its prompt hidden, on all 1,119 test days.", fontsize=11.2, color=MUTED)
fig.text(0.03, 0.125, "Prices hidden: the model sees ticker and headlines.   Headlines hidden: it sees ticker and prices.", fontsize=11.2, color=MUTED)


# ---------- C: literature + takeaways ----------
X = 0.585
fig.text(X, 0.935, "Published results for comparison", fontsize=17, weight="bold", color=INK)
fig.text(X, 0.9, "Long-short return per day, before costs, as stated in the papers", fontsize=11.2, color=MUTED)
papers = [("Lopez-Lira & Tang 2023", "GPT-4, not trained · 4,123 US stocks, 2021–2024", "34 bp", "small 73 · large 0"),
          ("Ke, Kelly & Xiu 2019", "Trained word-count model · US stocks, 2004–2017", "33 bp", "10 weighted by size"),
          ("Chen, Kelly & Xiu 2022", "LLM embeddings + regression · US stocks, 2004–2019", "≈ 22 bp", "from yearly figure"),
          ("Glasserman & Lin 2023", "GPT-3.5, not trained · 6,723 US stocks, 2015–2022", "16–31 bp", "S&P 500: 6–14")]
y = 0.845
for name, desc, val, note in papers:
    fig.add_artist(plt.Line2D([X, 0.975], [y + 0.034, y + 0.034], color=GRID, lw=1.2, transform=fig.transFigure))
    fig.text(X, y, name, fontsize=13.5, weight="bold", color=INK, va="center"); fig.text(X, y - 0.03, desc, fontsize=10.8, color=MUTED, va="center")
    fig.text(0.975, y, val, fontsize=15, weight="bold", color=INK, va="center", ha="right"); fig.text(0.975, y - 0.03, note, fontsize=10.8, color=MUTED, va="center", ha="right")
    y -= 0.083
fig.add_artist(plt.Line2D([X, 0.975], [y + 0.034, y + 0.034], color=GRID, lw=1.2, transform=fig.transFigure))
fig.text(X, y - 0.012, "Ours, same measure:  word-count 34.5 bp,  Qwen 69.0 bp", fontsize=13, weight="bold", color=BLUE, va="center")

fig.text(X, 0.385, "Reading the results", fontsize=17, weight="bold", color=INK)
pts = [("Headlines are the main source.", "Without prices +49 remains; without headlines +32, from prices and ticker."),
       ("Qwen beats word counts two to one on all stocks.", "On large companies the lead is small: +17.5 against +13.1."),
       ("Small stocks carry it.", "Three quarters of the return is the sold side, mostly in thinly traded stocks."),
       ("Before costs, survivors only.", "Costs of 10–20 bp per round trip remove most of a 34 bp effect."),
       ("Not confirmed on recent data.", "2025–26, 48 large companies: −6 ± 9 bp/day, AUC 0.493 ± 0.009.")]
y = 0.33
for a, b in pts:
    fig.text(X, y, "•", fontsize=14, color=BLUE, va="center"); fig.text(X + 0.014, y, a, fontsize=12.6, weight="bold", color=INK, va="center")
    fig.text(X + 0.014, y - 0.027, b, fontsize=11.2, color=MUTED, va="center"); y -= 0.064
fig.savefig("results_slide.png", dpi=200, facecolor="white")
