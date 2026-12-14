"""Scores the Finnhub 2025-2026 pre-open examples with the arch5 model trained on 2010-2014 (no retraining).
Run from ~/Desktop/ml_project after build_and_check.py."""
import os, math, json, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import roc_auc_score
ARCH = "arch5_finnhub_2026"; MODEL_ID = "Qwen/Qwen3-0.6B-Base"; MAX_LEN = 512
FINAL = "arch5_qwen_preopen/data/final_adapter_Qwen3-0.6B-Base_d12_h5_nall_c110_mlp_meanstd_e1_preopen2"
ex = pd.read_parquet(f"{ARCH}/data/examples.parquet")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "left"; tok.truncation_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": 0})
model = PeftModel.from_pretrained(model, FINAL).eval()
class Head(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.register_buffer("mu", torch.zeros(hidden)); self.register_buffer("sd", torch.ones(hidden))
        self.net = torch.nn.Sequential(torch.nn.Linear(hidden, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2))
    def forward(self, h): return self.net((h - self.mu) / self.sd)
head = Head(model.config.hidden_size).to(model.device); head.load_state_dict(torch.load(os.path.join(FINAL, "head.pt"), map_location=model.device)); head.eval()

@torch.no_grad()
def predict(prompts, bs=32):
    idx = np.argsort([len(p) for p in prompts], kind="stable"); out = np.zeros((len(prompts), 2))
    for i in range(0, len(prompts), bs):
        j = idx[i : i + bs]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc = tok([prompts[k] for k in j], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(model.device)
            base = model.get_base_model(); hs = getattr(base, base.base_model_prefix)(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float(); h = (hs * m).sum(1) / m.sum(1)
        with torch.autocast("cuda", enabled=False): out[j] = head(h).float().cpu().numpy()
    return out

def add_scores(df, news_col, suffix):
    z = predict((df.meta_text + "\n" + df.price_text + "\n" + df[news_col] + "\nOpen:").tolist())
    df["z_gap" + suffix], df["z_o2c" + suffix] = z[:, 0], z[:, 1]
    df["z_both" + suffix] = z[:, 0] / z[:, 0].std() + z[:, 1] / z[:, 1].std()
add_scores(ex, "news", "")
bz = ex[ex.news_bz.notna()].copy(); add_scores(bz, "news_bz", "_bz")
ex = ex.merge(bz[["ticker", "date", "z_gap_bz", "z_o2c_bz", "z_both_bz"]], on=["ticker", "date"], how="left")
ex["fade_gap"] = -ex.r_gap; ex["architecture"] = ARCH
os.makedirs(f"{ARCH}/results", exist_ok=True); ex.to_parquet(f"{ARCH}/results/predictions.parquet", index=False)
print("scored", len(ex), "examples;", ex.z_both_bz.notna().sum(), "with Benzinga-only prompts")
