"""Hide-parts test on the WHOLE test set (109,577 stock-days), most important variants first. Resumable (parts of 4,000)."""
import os, glob, math, time, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
D = "arch6_allstocks_preopen"; MODEL_ID = "Qwen/Qwen3-0.6B-Base"; FINAL = glob.glob(f"{D}/data/final_adapter_*")[0]; OUT = f"{D}/results/ablate_full"; os.makedirs(OUT, exist_ok=True)
ex = pd.read_parquet(f"{D}/data/examples_d12_h5_n48000_all_all_c110.parquet"); ex = ex[ex.split == "test"].reset_index(drop=True)
flat = "P 0,0,10; 0,0,10; 0,0,10; 0,0,10; 0,0,10 | 20d 0,0"
A6 = FINAL; A7 = "arch7_input_ablation/%s/data"
JOBS = [  # (name, adapter folder, prompts) - most important first; every prompt ends with "Open:" exactly as in training
 ("headlines_only", A6, "XXXX\n" + flat + "\n" + ex.news), ("headlines_hidden", A6, ex.meta_text + "\n" + ex.price_text + "\nH: No news"),
 ("prices_hidden", A6, ex.meta_text + "\n" + flat + "\n" + ex.news),
 ("prices_only", A6, "XXXX\n" + ex.price_text + "\nH: No news"), ("ticker_only", A6, ex.meta_text + "\n" + flat + "\nH: No news")]
tok = AutoTokenizer.from_pretrained(MODEL_ID); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "left"; tok.truncation_side = "left"
class Head(torch.nn.Module):
    def __init__(self, h):
        super().__init__(); self.register_buffer("mu", torch.zeros(h)); self.register_buffer("sd", torch.ones(h))
        self.net = torch.nn.Sequential(torch.nn.Linear(h, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2))
    def forward(self, x): return self.net((x - self.mu) / self.sd)
model = head = loaded = None
def load(folder):
    global model, head, loaded
    if loaded == folder: return
    model = head = None; torch.cuda.empty_cache()
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": 0}), folder).eval()
    head = Head(model.config.hidden_size).to(model.device); head.load_state_dict(torch.load(f"{folder}/head.pt", map_location=model.device)); head.eval(); loaded = folder
BS = [64]
@torch.no_grad()
def run(batch):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(model.device)
        base = model.get_base_model(); hs = getattr(base, base.base_model_prefix)(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float(); h = (hs * m).sum(1) / m.sum(1)
    with torch.autocast("cuda", enabled=False): return head(h).float().cpu().numpy()
def predict(prompts):
    idx = np.argsort([len(p) for p in prompts], kind="stable"); out = np.zeros((len(prompts), 2)); i = 0
    while i < len(prompts):
        j = idx[i:i + BS[0]]
        try: out[j] = run([prompts[k] for k in j]); i += BS[0]
        except torch.OutOfMemoryError: torch.cuda.empty_cache(); BS[0] = max(8, BS[0] // 2); print("out of memory, batch size now", BS[0], flush=True)
    return out
def stats(s, p):
    L, S, A = [], [], []
    for _, x in s.groupby("date"):
        if len(x) < 15: continue
        k = max(1, int(len(x) * 0.2)); y = x.sort_values(p); L.append(y.r_o2c.tail(k).mean()); S.append(-y.r_o2c.head(k).mean())
        if x.label_o2c.nunique() == 2: A.append(roc_auc_score(x.label_o2c, x[p]))
    L, S = np.array(L), np.array(S); o = L + S
    return f"AUC {np.mean(A):.4f} +- {np.std(A, ddof=1)/math.sqrt(len(A)):.4f} | long-short {o.mean()*1e4:+6.1f} +- {o.std(ddof=1)/math.sqrt(len(o))*1e4:4.1f} (bought {L.mean()*1e4:+5.1f}, sold {S.mean()*1e4:+5.1f}) | {len(o)} days"
t00 = time.time()
for name, folder, col in JOBS:
    col = col + "\nOpen:"; uniq = pd.Series(col.unique()); todo = not os.path.exists(f"{OUT}/{name}_{(len(uniq) - 1) // 4000 * 4000:06d}.npy")
    if todo: load(folder)
    PART = 4000; z = np.zeros((len(uniq), 2)); t0 = time.time()
    for i in range(0, len(uniq), PART):
        path = f"{OUT}/{name}_{i:06d}.npy"
        if os.path.exists(path): z[i:i + PART] = np.load(path)
        else: z[i:i + PART] = predict(uniq.iloc[i:i + PART].tolist()); np.save(path, z[i:i + PART])
    m = pd.DataFrame(z, index=uniq.values).loc[col.values].to_numpy()
    ex["s_" + name] = m[:, 0] / m[:, 0].std() + m[:, 1] / m[:, 1].std(); ex["o_" + name] = m[:, 1]
    print(f"{name:17} {len(uniq):,} unique prompts, {(time.time() - t0) / 60:.1f} min (total {(time.time() - t00) / 60:.0f} min) | both outputs: {stats(ex, 's_' + name)}", flush=True)
    print(f"{'':17} open-to-close output only: {stats(ex, 'o_' + name)}", flush=True)
    ex[["ticker", "date", "r_o2c", "label_o2c", "liq"] + [c for c in ex.columns if c[:2] in ("s_", "o_")]].to_parquet(f"{D}/results/ablation_full.parquet", index=False)
