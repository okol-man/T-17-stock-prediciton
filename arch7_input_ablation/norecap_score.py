"""Existing arch6 model, same 300 test days, with headlines that only report a price move removed."""
import glob, math, re, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
D = "arch6_allstocks_preopen"; MODEL_ID = "Qwen/Qwen3-0.6B-Base"; FINAL = glob.glob(f"{D}/data/final_adapter_*")[0]
RECAP = re.compile(r"\b(shares?|stocks?|movers?|moving|gainers?|losers?|pre-?market|premarket|week (high|low)s?|52-week|trading (higher|lower|up|down)|"
                   r"(up|down|higher|lower|gain(s|ed)?|fall(s|en)?|fell|rise(s|n)?|rose|jump(s|ed)?|drop(s|ped)?|surge(s|d)?|plunge(s|d)?|spike(s|d)?|slip(s|ped)?|tumble(s|d)?|soar(s|ed)?|rall(y|ies|ied)) ?~?\d|\d+(\.\d+)?%)", re.I)
ex = pd.read_parquet("arch7_input_ablation/full/data/examples_d12_h5_n16000_all_all_c110.parquet"); ex = ex[ex.split == "test"].reset_index(drop=True)
lines = ex.news.str.split("\n"); keep = [[h for h in L if not RECAP.search(h)] for L in lines]
ex["n_all"] = lines.map(len); ex["n_kept"] = [len(k) for k in keep]; ex["news_clean"] = ["\n".join(k) if k else "H: No news" for k in keep]
ex["news_recap"] = ["\n".join(h for h in L if RECAP.search(h)) or "H: No news" for L in lines]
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
def score(col):
    z = predict((ex.meta_text + "\n" + ex.price_text + "\n" + ex[col] + "\nOpen:").tolist()); return z[:, 0] / z[:, 0].std() + z[:, 1] / z[:, 1].std()
def ls(s, p, q=0.2, min_n=15):
    o = []
    for _, x in s.groupby("date"):
        if len(x) < min_n: continue
        k = max(1, int(len(x) * q)); x = x.sort_values(p); o.append(x.r_o2c.tail(k).mean() - x.r_o2c.head(k).mean())
    o = np.array(o); return f"{o.mean()*1e4:+6.1f} +- {o.std(ddof=1)/math.sqrt(len(o))*1e4:4.1f} ({len(o)} days)"
ex["s_full"] = score("news"); ex["s_clean"] = score("news_clean"); ex["s_recap"] = score("news_recap")
some = ex[ex.n_kept > 0]; mixed = ex[(ex.n_kept > 0) & (ex.n_kept < ex.n_all)]; only_recap = ex[ex.n_kept == 0]; none_recap = ex[ex.n_kept == ex.n_all]
print(f"{len(ex):,} stock-days | share of headlines that are price-move recaps: {1 - ex.n_kept.sum() / ex.n_all.sum():.1%} | stock-days with only recap headlines: {len(only_recap):,}, with none: {len(none_recap):,}, mixed: {len(mixed):,}")
print("all stock-days, full prompt:                               ", ls(ex, "s_full"))
print("stock-days with no recap headline at all, full prompt:     ", ls(none_recap, "s_full"))
print("stock-days with only recap headlines, full prompt:         ", ls(only_recap, "s_full", min_n=8))
print("stock-days with 1+ real headline, all headlines shown:     ", ls(some, "s_full"))
print("  the same stock-days, recap headlines removed:            ", ls(some, "s_clean"))
print("stock-days with a recap headline, ONLY recap headlines shown:", ls(ex[ex.n_kept < ex.n_all], "s_recap", min_n=8))
ex.drop(columns=["news", "news_clean", "news_recap", "price_text", "meta_text"]).to_parquet("arch7_input_ablation/norecap_scores.parquet", index=False)
