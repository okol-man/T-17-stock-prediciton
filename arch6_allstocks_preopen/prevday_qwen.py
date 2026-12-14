"""Scores previous-day news windows with the Qwen model trained on pre-open news (no retraining), 300 random test days."""
import glob, math, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
D = "arch6_allstocks_preopen"; MODEL_ID = "Qwen/Qwen3-0.6B-Base"; FINAL = glob.glob(f"{D}/data/final_adapter_*")[0]
tok = AutoTokenizer.from_pretrained(MODEL_ID); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "left"; tok.truncation_side = "left"
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": 0}), FINAL).eval()
class Head(torch.nn.Module):
    def __init__(self, h):
        super().__init__(); self.register_buffer("mu", torch.zeros(h)); self.register_buffer("sd", torch.ones(h))
        self.net = torch.nn.Sequential(torch.nn.Linear(h, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2))
    def forward(self, x): return self.net((x - self.mu) / self.sd)
head = Head(model.config.hidden_size).to(model.device); head.load_state_dict(torch.load(f"{FINAL}/head.pt", map_location=model.device)); head.eval()
@torch.no_grad()
def predict(prompts, bs=32):
    idx = np.argsort([len(p) for p in prompts], kind="stable"); out = np.zeros((len(prompts), 2))
    for i in range(0, len(prompts), bs):
        j = idx[i:i + bs]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc = tok([prompts[k] for k in j], padding=True, truncation=True, max_length=512, return_tensors="pt").to(model.device)
            base = model.get_base_model(); hs = getattr(base, base.base_model_prefix)(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float(); h = (hs * m).sum(1) / m.sum(1)
        with torch.autocast("cuda", enabled=False): out[j] = head(h).float().cpu().numpy()
    return out
def ls(s, p, r="r_o2c", q=0.2, min_n=15):
    o = []
    for _, x in s.groupby("date"):
        if len(x) < min_n: continue
        k = max(1, int(len(x) * q)); x = x.sort_values(p); o.append(x[r].tail(k).mean() - x[r].head(k).mean())
    o = np.array(o); return f"{o.mean()*1e4:+6.1f} +- {o.std(ddof=1)/math.sqrt(len(o))*1e4:4.1f}" if len(o) > 5 else "    n/a"
G = {"all stocks": lambda s: s, "418 large": lambda s: s[s.in_old], "added companies": lambda s: s[~s.in_old], "least traded half": lambda s: s[s.liq < .5], "most traded 20%": lambda s: s[s.liq >= .8]}
for name in ["session", "dateonly"]:
    ex = pd.read_parquet(f"{D}/data/prevday_{name}.parquet"); ex = ex[ex.split == "test"]
    days = pd.Series(np.sort(ex.date.unique())).sample(300, random_state=0); ex = ex[ex.date.isin(days)].reset_index(drop=True)
    z = predict((ex.ticker + "\n" + ex.price_text + "\n" + ex.news + "\nOpen:").tolist())
    ex["q_o2c"] = z[:, 1]; ex["q_both"] = z[:, 0] / z[:, 0].std() + z[:, 1] / z[:, 1].std()
    ex.drop(columns=["news", "price_text"]).to_parquet(f"{D}/results/prevday_{name}_qwen.parquet", index=False)
    print(f"\n=== news window: {name} | {len(ex):,} test stock-days on 300 days | long-short bp/day on open-to-close of day X ===", flush=True)
    print(pd.DataFrame({g: {"Qwen, both outputs": ls(fn(ex), "q_both"), "Qwen, open-to-close output": ls(fn(ex), "q_o2c"), "word-count trained on this window": ls(fn(ex), "w_r_o2c")} for g, fn in G.items()}).to_string(), flush=True)
