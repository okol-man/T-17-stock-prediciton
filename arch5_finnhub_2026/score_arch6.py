"""Scores the Finnhub 2025-2026 pre-open examples with the all-stocks model (arch6), no retraining."""
import glob, math, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
MODEL_ID = "Qwen/Qwen3-0.6B-Base"; FINAL = glob.glob("arch6_allstocks_preopen/data/final_adapter_*")[0]
ex = pd.read_parquet("arch5_finnhub_2026/results/predictions.parquet")
tok = AutoTokenizer.from_pretrained(MODEL_ID); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "left"; tok.truncation_side = "left"
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": 0}), FINAL).eval()
class Head(torch.nn.Module):
    def __init__(self, h):
        super().__init__(); self.register_buffer("mu", torch.zeros(h)); self.register_buffer("sd", torch.ones(h))
        self.net = torch.nn.Sequential(torch.nn.Linear(h, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2))
    def forward(self, x): return self.net((x - self.mu) / self.sd)
head = Head(model.config.hidden_size).to(model.device); head.load_state_dict(torch.load(f"{FINAL}/head.pt", map_location=model.device)); head.eval()
@torch.no_grad()
def predict(prompts, bs=8):
    idx = np.argsort([len(p) for p in prompts], kind="stable"); out = np.zeros((len(prompts), 2))
    for i in range(0, len(prompts), bs):
        j = idx[i:i + bs]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc = tok([prompts[k] for k in j], padding=True, truncation=True, max_length=512, return_tensors="pt").to(model.device)
            base = model.get_base_model(); hs = getattr(base, base.base_model_prefix)(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float(); h = (hs * m).sum(1) / m.sum(1)
        with torch.autocast("cuda", enabled=False): out[j] = head(h).float().cpu().numpy()
    return out
def add(df, col, suf):
    z = predict((df.ticker + "\n" + df.price_text + "\n" + df[col] + "\nOpen:").tolist()); df["a6_o2c" + suf] = z[:, 1]; df["a6_both" + suf] = z[:, 0] / z[:, 0].std() + z[:, 1] / z[:, 1].std()
add(ex, "news", ""); bz = ex[ex.news_bz.notna()].copy(); add(bz, "news_bz", "_bz")
ex = ex.merge(bz[["ticker", "date", "a6_o2c_bz", "a6_both_bz"]], on=["ticker", "date"], how="left")
ex.to_parquet("arch5_finnhub_2026/results/predictions.parquet", index=False)
def stats(s, p, min_n=10):
    L, S, A = [], [], []
    for _, x in s.groupby("date"):
        if len(x) < min_n: continue
        k = max(1, int(len(x) * 0.2)); y = x.sort_values(p); L.append(y.r_o2c.tail(k).mean()); S.append(-y.r_o2c.head(k).mean())
        if x.label_o2c.nunique() == 2: A.append(roc_auc_score(x.label_o2c, x[p]))
    L, S = np.array(L), np.array(S); o = L + S
    return f"AUC {np.mean(A):.4f} +- {np.std(A, ddof=1)/math.sqrt(len(A)):.4f} | long-short {o.mean()*1e4:+6.1f} +- {o.std(ddof=1)/math.sqrt(len(o))*1e4:4.1f} (bought {L.mean()*1e4:+5.1f}, sold {S.mean()*1e4:+5.1f}) | {len(o)} days"
print(f"Finnhub Nov 2025 - Nov 2026: {len(ex):,} stock-days, {ex.ticker.nunique()} companies")
for name, s, cols in [("all publishers", ex, {"arch6 Qwen, both outputs": "a6_both", "arch6 Qwen, open-to-close output": "a6_o2c", "arch5 Qwen, both outputs": "z_both", "word-count (taught on o2c)": "p_words_o2c"}),
                      ("Benzinga headlines only", ex[ex.a6_both_bz.notna()], {"arch6 Qwen, both outputs": "a6_both_bz", "arch6 Qwen, open-to-close output": "a6_o2c_bz", "arch5 Qwen, both outputs": "z_both_bz"})]:
    print(f"\n{name} ({len(s):,} stock-days):")
    for k, c in cols.items(): print(f"  {k:34} {stats(s, c)}")
h = ex.assign(half=np.where(ex.date < "2026-06-01", "Nov 2025 - May 2026", "Jun 2026 - Nov 2026"))
print(); [print(f"  {k}: arch6 both {stats(s, 'a6_both')}") for k, s in h.groupby("half", sort=False)]
