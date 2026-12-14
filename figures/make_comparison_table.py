"""Draws comparison_papers_vs_ours.png: published papers next to this project's runs."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
cols = ["Source", "Model", "Stocks and test period", "AUC or reported accuracy", "Long-short, bp/day (before costs)"]
W = [0.175, 0.175, 0.21, 0.2, 0.24]
rows = [
 ("PAPERS  (figures as stated in the papers)",),
 ("Tetlock 2007", "Negative-word count", "Dow index, 1984-1999", "not reported", "4.4"),
 ("Tetlock et al. 2008 (2006 draft)", "Negative-word share", "S&P 500, 1980-2004", "not reported", "about 10"),
 ("Ke, Kelly & Xiu 2019", "Trained word-count model", "All US stocks, 2004-2017", "not reported", "33 equal-weighted; 10 size-weighted"),
 ("Chen, Kelly & Xiu (slides 2025)", "LLM embeddings + regression", "US stocks, 2004-2019", "not reported", "about 22 equal-weighted (from yearly)"),
 ("Lopez-Lira & Tang 2023 (v6)", "GPT-4, not trained", "4,123 US stocks, Oct 2021 - May 2024", "58% of days profitable", "34 all; 73 small; 28 medium; 0 large"),
 ("Glasserman & Lin 2023", "GPT-3.5, not trained", "6,723 US stocks; S&P 500; 2015-2022", "not reported", "16-31 all stocks; 6-14 S&P 500"),
 ("Guo & Hauptmann 2024", "Mistral-7B / Llama3-8B, fine-tuned", "630 North American stocks, 2015-2019", "not reported", "not comparable (monthly; 13-20%/year)"),
 ("Kirtac & Germano 2024", "OPT, fine-tuned", "6,214 US stocks, 2010-2023", "74% (random split, same day)", "55 (not a clean forecast test)"),
 ("Ding et al. 2015", "Event network", "S&P 500 + 15 stocks, 9 months of 2013", "64-65% accuracy", "not reported"),
 ("Xu & Cohen 2018", "Recurrent network on tweets", "88 large stocks, 3 months of 2015", "58% (small-move days removed)", "not reported"),
 ("OUR RUNS  (test 2016 to mid-2020 unless noted)",),
 ("arch6, pre-open news", "Qwen-0.6B, fine-tuned", "All 1,620 stocks", "AUC 0.521 ± 0.002", "+66.4 ± 5.2"),
 ("arch6, pre-open news", "Word-count", "All 1,620 stocks", "AUC 0.511 ± 0.002", "+34.5 ± 4.2"),
 ("arch6, least-traded half", "Qwen-0.6B", "Small stocks", "not computed", "+143 ± 14"),
 ("arch6, 418 large companies", "Qwen-0.6B", "Large stocks", "not computed", "+25.8 ± 4.6"),
 ("arch6, date-only news of day X-1", "Qwen-0.6B, not retrained", "All stocks, 300 test days", "not computed", "+46.4 ± 6.1"),
 ("arch5, pre-open news", "Qwen-0.6B, fine-tuned", "418 large companies", "AUC 0.508 ± 0.003", "+17.4 ± 4.1"),
 ("arch5, pre-open news", "Word-count", "418 large companies", "AUC 0.511 ± 0.003", "+14.0 ± 3.5"),
 ("arch5 on S&P 100", "Qwen-0.6B", "59 of the S&P 100", "AUC 0.513 ± 0.007", "+15.5 ± 4.9"),
 ("arch5 on Finnhub export", "Qwen-0.6B, not retrained", "48 large stocks, Nov 2025 - Nov 2026", "AUC 0.502 ± 0.008", "+14.8 ± 8.7"),
 ("arch3 v2, plain up/down next day", "Qwen-0.6B, fine-tuned", "418 large companies, 2023", "AUC 0.515 ± 0.005 (val. 0.498)", "none: accuracy = always guessing up"),
 ("arch0, prices only", "LightGBM", "418 large companies, 2023", "AUC 0.510 ± 0.004", "not computed"),
 ("LIKE FOR LIKE  (long-short, bp/day)",),
 ("Largest companies", "", "S&P 100 / S&P 500 / largest third", "papers: 0 to 14", "ours: +10 to +17"),
 ("All stocks", "", "", "papers: 16 to 34", "ours: +34.5 word-count; +66.4 Qwen"),
 ("Small stocks", "", "", "papers: 73", "ours: +75 word-count; +143 Qwen"),
]
RH = 1.0; n = len(rows) + 1; NAVY = "#1f2a44"
fig, ax = plt.subplots(figsize=(20, 0.42 * n + 1.6)); ax.set_xlim(0, 1); ax.set_ylim(-n * RH - 1.4, 2.6); ax.axis("off")
xs = [sum(W[:i]) for i in range(5)]
def draw(y, vals, face, color="black", bold_last=False, bold=False):
    ax.add_patch(Rectangle((0, y - RH), 1, RH, facecolor=face, edgecolor="#d5d8de", linewidth=0.6))
    for i, v in enumerate(vals):
        ax.text(xs[i] + 0.006, y - RH / 2, v, va="center", ha="left", fontsize=10.5, color=color, weight="bold" if bold or (bold_last and i == 4) else "normal")
draw(0, cols, NAVY, "white", bold=True); k = 0
for r, row in enumerate(rows, start=1):
    y = -r * RH
    if len(row) == 1: draw(y, row, "#dfe5f1", NAVY, bold=True); k = 0
    else: draw(y, row, "#ffffff" if k % 2 == 0 else "#f5f6f8", bold_last=True); k += 1
for x in xs[1:]: ax.plot([x, x], [-n * RH + RH, 0 - RH], color="#e3e5ea", linewidth=0.6, zorder=0.5)
ax.text(0.5, 2.0, "News-based stock prediction: published papers and this project", ha="center", fontsize=17, weight="bold", color=NAVY)
ax.text(0.5, 1.05, "Long-short = top group minus bottom group of the model's daily ranking.  1 bp = 0.01%.  AUC 0.50 = no skill.  The papers do not report AUC.", ha="center", fontsize=11, color="#444")
ax.text(0.5, -n * RH - 0.75, "Our data: Benzinga headlines + Yahoo prices, surviving companies only, trained on 2010-2014.  Paper figures read from the papers on 2026-12-13; "
        "Tetlock 2008 from the 2006 draft, Chen-Kelly-Xiu from the authors' slides.", ha="center", fontsize=9.5, color="#555")
fig.savefig("comparison_papers_vs_ours.png", dpi=170, bbox_inches="tight", facecolor="white")
