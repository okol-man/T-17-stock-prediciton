# ===== cell 1 =====
try:
    import transformers, peft, accelerate
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate"])

# ===== cell 3 =====
ARCH = "arch6_allstocks_preopen"
DRIVE_DIR = "/content/drive/MyDrive/ml_project"

# --- this architecture's own split (the time-stamped source covers 2010-2020 only) ---
TRAIN_END = "2014-12-31"
VAL_END = "2015-12-31"
TEST_END = "2020-12-31"
SEED = 42

# --- examples: one company on one day that has at least one headline published before the open ---
SOURCES = ["benzinga_6000stocks"] # only sources whose clock times were checked against the opening gap
PREOPEN_MARGIN_MIN = 5            # a headline must be stamped at least this many minutes before the 09:30 open
N_TRAIN = 48000
N_VAL = None
N_TEST = None                     # None = all (about 49,000), which makes the test AUC accurate to about +-0.003
DAY_HEADLINES = 12                # at most this many pre-open headlines per company and day
COMPACT_CHARS = 110
HISTORY_DAYS = 5                  # previous days in the price line (0 = no price line)
TARGET_MODE = "size"
DROP_RECAP = False                # True = leave out headlines that only report the price move ("shares up 5% pre-market"), as Lopez-Lira & Tang 2023 do

# --- model and training (the setup that works, from architecture 4) ---
MODEL_ID = "Qwen/Qwen3-0.6B-Base"
MAX_LEN = 512
BATCH_SIZE = 8
GRAD_ACCUM = 2                    # effective batch = 16
LR = 1e-4                         # for the LoRA weights
READOUT = "mlp"
HEAD_HIDDEN = 256
HEAD_LR = 1e-3
POOL = "mean"                     # the output network reads the average of Qwen's state over all tokens
EPOCHS = 1
EVAL_EVERY = 250                  # print validation scores every this many steps
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
SAVE_EVERY = 100
STOP_AFTER_STEPS = None

# ===== cell 4 =====
import os, json, math, time, zlib, re
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch

try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    DRIVE_DIR = "."
DATA = os.path.join(DRIVE_DIR, "dataset")
ARCH_DATA = os.path.join(DRIVE_DIR, ARCH, "data"); RESULTS = os.path.join(DRIVE_DIR, ARCH, "results")
os.makedirs(ARCH_DATA, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)
assert os.path.exists(os.path.join(DATA, "news.parquet")), "dataset/news.parquet not found - run build_dataset_colab.ipynb first"

# ===== cell 6 =====
TAG = f"{MODEL_ID.split('/')[-1]}_d{DAY_HEADLINES}_h{HISTORY_DAYS}_n{N_TRAIN or 'all'}_c{COMPACT_CHARS}_{READOUT}_{POOL}std_e{EPOCHS}_preopen2" + ("_size" if TARGET_MODE == "size" else "") + ("_norecap" if DROP_RECAP else "")
EX_PATH = os.path.join(ARCH_DATA, f"examples_d{DAY_HEADLINES}_h{HISTORY_DAYS}_n{N_TRAIN or 'all'}_{N_VAL or 'all'}_{N_TEST or 'all'}_c{COMPACT_CHARS}{'_norecap' if DROP_RECAP else ''}.parquet")
RECAP = re.compile(r"\b(shares?|stocks?|movers?|moving|gainers?|losers?|pre-?market|premarket|week (high|low)s?|52-week|trading (higher|lower|up|down)|"
                   r"(up|down|higher|lower|gain(s|ed)?|fall(s|en)?|fell|rise(s|n)?|rose|jump(s|ed)?|drop(s|ped)?|surge(s|d)?|plunge(s|d)?|spike(s|d)?|slip(s|ped)?|tumble(s|d)?|soar(s|ed)?|rall(y|ies|ied)) ?~?\d|\d+(\.\d+)?%)", re.I)
CKPT = os.path.join(ARCH_DATA, f"checkpoint_{TAG}"); FINAL = os.path.join(ARCH_DATA, f"final_adapter_{TAG}")
PRED_PARTS = os.path.join(ARCH_DATA, f"pred_parts_{TAG}")

if os.path.exists(EX_PATH):
    ex = pd.read_parquet(EX_PATH)
else:
    meta = pd.read_parquet(os.path.join(DATA, "metadata.parquet"))
    meta = meta[(meta["quote_type"] == "EQUITY") & meta["sector"].notna() & (meta["sector"].astype(str).str.strip() != "")].set_index("ticker")
    companies = set(meta.index)
    px = pd.read_parquet(os.path.join(DATA, "prices.parquet"), columns=["ticker", "date", "Open", "Close", "Volume"])
    SESSIONS = pd.DatetimeIndex(sorted(px.loc[px.ticker == "SPY", "date"].unique()))
    to_utc = lambda idx: idx.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
    opens_utc, closes_utc = to_utc(SESSIONS + pd.Timedelta(hours=9, minutes=30)), to_utc(SESSIONS + pd.Timedelta(hours=16))

    # ---- headlines with a real clock time, published after the previous close and before this session's open ----
    pf, keep = pq.ParquetFile(os.path.join(DATA, "news.parquet")), []
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg, columns=["published_utc", "time_precision", "subset", "tickers", "headline"]).to_pandas()
        df = df[(df["time_precision"] == "minute") & df["subset"].isin(SOURCES)]
        df["tickers"] = [[t for t in tl if t in companies] for tl in df["tickers"]]
        df = df[df["tickers"].map(len) > 0]
        if not len(df): continue
        pub = pd.DatetimeIndex(df["published_utc"])
        i = closes_utc.searchsorted(pub, side="right")                       # first session whose close is after publication
        ok = i < len(SESSIONS); df, pub, i = df[ok], pub[ok], i[ok]
        pre = pub < opens_utc[i] - pd.Timedelta(minutes=PREOPEN_MARGIN_MIN)  # before that session's open (so: after the previous close)
        keep.append(df.assign(date=SESSIONS[i])[pre][["tickers", "date", "published_utc", "headline"]])
    nx = pd.concat(keep, ignore_index=True).explode("tickers").rename(columns={"tickers": "ticker"})
    nx["headline"] = nx["headline"].str[:COMPACT_CHARS]
    if DROP_RECAP: nx = nx[[not RECAP.search(h) for h in nx["headline"]]]
    nx = nx.drop_duplicates(["ticker", "date", "headline"]).sort_values("published_utc")
    count = nx.groupby(["ticker", "date"]).size().rename("n_headlines")
    docs = nx.groupby(["ticker", "date"]).tail(DAY_HEADLINES).groupby(["ticker", "date"])["headline"].agg(lambda h: "\n".join("H: " + x for x in h)).rename("news")
    docs = pd.concat([docs, count], axis=1).reset_index()

    # ---- prices: returns of the predicted day (targets) and rows of the previous days (inputs) ----
    px = px[px.ticker.isin(companies | {"SPY"})].sort_values(["ticker", "date"])
    g = px.groupby("ticker"); prev = g["Close"].shift(1)
    px["c2c"] = px["Close"] / prev - 1; px["gap"] = px["Open"] / prev - 1; px["o2c"] = px["Close"] / px["Open"] - 1
    px["r20"] = g["Close"].pct_change(20); px["volx"] = px["Volume"] / g["Volume"].transform(lambda v: v.rolling(20).mean())
    spy = px[px.ticker == "SPY"].set_index("date")[["c2c", "gap", "o2c", "r20"]].add_prefix("m_")
    f = px[px.ticker != "SPY"].join(spy, on="date")
    f["row"] = [f"{round(a * 1000)},{round(b * 1000)},{round(v * 10)}" if a == a and b == b and v == v else None
                for a, b, v in zip(f["c2c"], f["m_c2c"], f["volx"])]
    g = f.groupby("ticker")
    for k in range(HISTORY_DAYS): f[f"row_{k}"] = g["row"].shift(k + 1)       # price rows end at the previous close
    f["p20"], f["m_p20"] = g["r20"].shift(1), g["m_r20"].shift(1)
    f["r_gap"], f["r_o2c"], f["r_c2c"] = f["gap"] - f["m_gap"], f["o2c"] - f["m_o2c"], f["c2c"] - f["m_c2c"]
    f = f.dropna(subset=[f"row_{k}" for k in range(HISTORY_DAYS)] + ["p20", "m_p20", "r_gap", "r_o2c", "r_c2c"])
    ex = docs.merge(f, on=["ticker", "date"])
    ex["label_gap"] = (ex["r_gap"] > 0).astype(int); ex["label_o2c"] = (ex["r_o2c"] > 0).astype(int)
    ex["split"] = np.select([ex.date <= TRAIN_END, ex.date <= VAL_END, ex.date <= TEST_END], ["train", "val", "test"], "later")
    ex = ex[ex.split != "later"]
    ex["sector"] = ex["ticker"].map(meta["sector"])
    ex["meta_text"] = ex["ticker"].map({t: f"{t}|{meta.at[t, 'name']}|{meta.at[t, 'sector']}|{meta.at[t, 'industry']}" for t in ex["ticker"].unique()})
    ex["price_text"] = ["P " + "; ".join(r[f"row_{k}"] for k in range(HISTORY_DAYS - 1, -1, -1)) + f" | 20d {round(r['p20'] * 1000)},{round(r['m_p20'] * 1000)}"
                        for r in ex.to_dict("records")] if HISTORY_DAYS else ""
    want = {"train": N_TRAIN, "val": N_VAL, "test": N_TEST}
    ex = pd.concat([grp.sample(min(len(grp), want[s] or len(grp)), random_state=SEED) for s, grp in ex.groupby("split")], ignore_index=True)
    ex = ex[["ticker", "date", "split", "sector", "r_gap", "r_o2c", "r_c2c", "gap", "o2c", "label_gap", "label_o2c", "n_headlines", "meta_text", "price_text", "news"]]
    ex.to_parquet(EX_PATH, index=False)
print(ex.groupby("split").agg(examples=("date", "size"), days=("date", "nunique"), first=("date", "min"), last=("date", "max"),
                              gap_up_rate=("label_gap", "mean"), o2c_beat_rate=("label_o2c", "mean"), headlines_median=("n_headlines", "median")).to_string())
ex["user"] = (ex["meta_text"] + "\n" + ex["price_text"] + "\n" + ex["news"]) if HISTORY_DAYS else (ex["meta_text"] + "\n" + ex["news"])
print("\n" + ex["user"].iloc[0]); print("Open:")

# ===== cell 8 =====
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

def within_day(s, y, p, min_n=15):
    a = [roc_auc_score(g[y], g[p]) for _, g in s.groupby("date") if len(g) >= min_n and g[y].nunique() == 2]
    return (np.mean(a), np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 5 else (np.nan, np.nan)
def long_short(s, p, r="r_o2c", q=0.2, min_n=15):
    out = []
    for _, g in s.groupby("date"):
        if len(g) < min_n: continue
        k = max(1, int(len(g) * q)); g = g.sort_values(p); out.append(g[r].tail(k).mean() - g[r].head(k).mean())
    out = np.array(out)
    return (out.mean() * 1e4, out.std(ddof=1) / math.sqrt(len(out)) * 1e4, (out > 0).mean()) if len(out) > 5 else (np.nan, np.nan, np.nan)
def report(s, cols, title):
    rows = []
    for name, col in cols.items():
        go, ge = within_day(s, "label_o2c", col); gg, _ = within_day(s, "label_gap", col); ls = long_short(s, col)
        rows.append({"inputs": name, "open-to-close AUC": go, "+-": ge, "gap AUC": gg, "long-short bp/day": ls[0], "+- bp": ls[1], "days up": ls[2]})
    out = pd.DataFrame(rows); print(title); print(out.round(4).to_string(index=False)); return out

_tr = ex[ex.split == "train"]
_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=10 if len(_tr) > 20_000 else 3, max_features=300_000, sublinear_tf=True, dtype=np.float32)
_Xtr, _X = _vec.fit_transform(_tr["news"]), _vec.transform(ex["news"])
ex["p_words_gap"] = LogisticRegression(C=0.2, max_iter=300).fit(_Xtr, _tr["label_gap"]).predict_proba(_X)[:, 1]     # word-count model taught on the gap
ex["p_words_o2c"] = LogisticRegression(C=0.2, max_iter=300).fit(_Xtr, _tr["label_o2c"]).predict_proba(_X)[:, 1]     # word-count model taught on open-to-close
ex["fade_gap"] = -ex["r_gap"]                                                # no news at all: bet against the opening gap (known only AT the open)
REFS = {"word-count model taught on the gap": "p_words_gap", "word-count model taught on open-to-close": "p_words_o2c", "no news: bet against the gap": "fade_gap"}
for part in ["val", "test"]:
    _ = report(ex[ex.split == part], REFS, f"\n{part} ({(ex.split == part).sum():,} examples):")

# ===== cell 10 =====
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
try:    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)       # the T4 only emulates bf16 (slow)
except TypeError: bf16 = "T4" not in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported()
DTYPE = torch.bfloat16 if bf16 else torch.float16

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "left"; tok.truncation_side = "left"          # the answer position is always the last token
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE, device_map={"": 0})
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=DTYPE, device_map={"": 0})
n_params = sum(p.numel() for p in model.parameters())
print(f"{MODEL_ID}: {n_params / 1e9:.2f}B parameters | dtype {DTYPE}"); assert n_params <= 7e9
model.config.use_cache = False
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, task_type="CAUSAL_LM",
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))


ex["prompt"] = ex["user"] + "\nOpen:"
# training targets: direction (0/1) or size (market-relative return in units of its training-period spread, clipped at +-3)
if TARGET_MODE == "size":
    _sd = ex.loc[ex.split == "train", ["r_gap", "r_o2c"]].std()
    ex["t_gap"], ex["t_o2c"] = (ex["r_gap"] / _sd["r_gap"]).clip(-3, 3), (ex["r_o2c"] / _sd["r_o2c"]).clip(-3, 3)
    _t = torch.tensor(ex.loc[ex.split == "train", ["t_gap", "t_o2c"]].to_numpy(), dtype=torch.float32)
    NO_SKILL = float(torch.nn.functional.smooth_l1_loss(_t.mean(0).expand_as(_t), _t))
else:
    ex["t_gap"], ex["t_o2c"] = ex["label_gap"].astype(float), ex["label_o2c"].astype(float); NO_SKILL = math.log(2)
print(f"target: {TARGET_MODE} | training loss with no skill: {NO_SKILL:.4f}")

class Head(torch.nn.Module):
    """Small output network with two outputs (gap, open-to-close). The input is standardised first (per-feature mean and
    spread measured once on training prompts): Qwen's states are ~96% alike across prompts and without this it outputs a constant."""
    def __init__(self, hidden):
        super().__init__()
        self.register_buffer("mu", torch.zeros(hidden)); self.register_buffer("sd", torch.ones(hidden))
        self.net = torch.nn.Sequential(torch.nn.Linear(hidden, HEAD_HIDDEN), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(HEAD_HIDDEN, 2))
        torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.zeros_(self.net[-1].bias)      # start at exactly 50/50
    def forward(self, h): return self.net((h - self.mu) / self.sd)
head = Head(model.config.hidden_size).to(model.device)

def pooled_state(prompts):
    """-> [n, hidden] Qwen's final state per prompt: average over all tokens (POOL = "mean") or the last token."""
    enc = tok(prompts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(model.device)
    base = model.get_base_model()
    hs = getattr(base, base.base_model_prefix)(**enc).last_hidden_state.float()
    if POOL == "mean":
        m = enc["attention_mask"].unsqueeze(-1).float(); return (hs * m).sum(1) / m.sum(1)
    return hs[:, -1]

def answer_logits(prompts):
    """-> [n, 2]: column 0 = gap up vs market, column 1 = beats the market open-to-close (above 0 = yes)."""
    h = pooled_state(prompts)
    with torch.autocast("cuda", enabled=False):
        return head(h)

lens = [len(x) for x in tok(ex["prompt"].sample(min(300, len(ex)), random_state=0).tolist())["input_ids"]]
print(f"prompt length in tokens: median {int(np.median(lens))}, max {max(lens)} | longer than MAX_LEN: {np.mean(np.array(lens) > MAX_LEN):.1%}")

# ===== cell 11 =====
train = ex[ex.split == "train"].reset_index(drop=True)
_rng = np.random.default_rng(SEED)
order = np.concatenate([_rng.permutation(len(train)) for _ in range(EPOCHS)])     # fixed order, so a resumed run continues exactly
per_step = BATCH_SIZE * GRAD_ACCUM
total_steps = math.ceil(len(order) / per_step)

def prepare_trainable():
    for p in model.parameters():                                       # LoRA weights in float32 (needed for mixed precision)
        if p.requires_grad: p.data = p.data.float()
    return [p for p in model.parameters() if p.requires_grad]
def load_head(folder):
    if head is not None: head.load_state_dict(torch.load(os.path.join(folder, "head.pt"), map_location=model.device))
def save_head(folder):
    if head is not None: torch.save(head.state_dict(), os.path.join(folder, "head.pt"))

start_step, state = 0, None
if os.path.isdir(FINAL):
    model.load_adapter(FINAL, adapter_name="default"); load_head(FINAL); start_step = total_steps
    print("final adapter found on Drive - training is skipped")
elif os.path.exists(os.path.join(CKPT, "state.pt")):
    model.load_adapter(CKPT, adapter_name="default", is_trainable=True); load_head(CKPT)
    state = torch.load(os.path.join(CKPT, "state.pt"), weights_only=False); start_step = state["step"]
    print(f"resuming from checkpoint at step {start_step}/{total_steps}")

if start_step == 0 and head is not None:                              # measure the mean and spread of Qwen's states once, before training
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=DTYPE):
        hc = torch.cat([pooled_state(train["prompt"].iloc[i : i + 32].tolist()) for i in range(0, min(512, len(train)), 32)])
    head.mu.copy_(hc.mean(0)); head.sd.copy_(hc.std(0) + 1e-6)

val_quick = ex[ex.split == "val"].head(2000)
def quick_val():
    model.eval(); head.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(val_quick), 32):
            with torch.autocast("cuda", dtype=DTYPE): lg = answer_logits(val_quick["prompt"].iloc[i : i + 32].tolist())
            out.append(lg.float().cpu().numpy())
    model.train(); head.train(); out = np.concatenate(out)
    return roc_auc_score(val_quick["label_gap"], out[:, 0]), roc_auc_score(val_quick["label_o2c"], out[:, 1]), roc_auc_score(val_quick["label_o2c"], out[:, 0])

if start_step < total_steps:
    params = prepare_trainable()
    groups = [{"params": params, "lr": LR}]
    if head is not None:
        groups.append({"params": list(head.parameters()), "lr": HEAD_LR}); params = params + list(head.parameters())
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(DTYPE == torch.float16))
    if state: opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"]); scaler.load_state_dict(state["scaler"])

    def save_checkpoint(step):
        model.save_pretrained(CKPT); save_head(CKPT)
        torch.save({"step": step, "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()}, os.path.join(CKPT, "state.tmp"))
        os.replace(os.path.join(CKPT, "state.tmp"), os.path.join(CKPT, "state.pt"))

    model.train(); head is not None and head.train(); t0, running, n_run, stopped = time.time(), 0.0, 0, False
    for step in range(start_step, total_steps):
        for a in range(GRAD_ACCUM):
            idx = order[step * per_step + a * BATCH_SIZE : step * per_step + (a + 1) * BATCH_SIZE]
            if len(idx) == 0: continue
            b = train.iloc[idx]
            with torch.autocast("cuda", dtype=DTYPE):
                lg = answer_logits(b["prompt"].tolist())
            y2 = torch.tensor(b[["t_gap", "t_o2c"]].to_numpy(), dtype=torch.float32, device=lg.device)
            loss = (torch.nn.functional.smooth_l1_loss(lg.float(), y2) if TARGET_MODE == "size" else torch.nn.functional.binary_cross_entropy_with_logits(lg.float(), y2))
            scaler.scale(loss / GRAD_ACCUM).backward(); running += loss.item(); n_run += 1
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        done = step + 1
        if done % EVAL_EVERY == 0:
            vg, vo, vgo = quick_val()
            print(f"step {done}/{total_steps} | VALIDATION on {len(val_quick):,} examples: gap AUC {vg:.4f} (word-count {roc_auc_score(val_quick['label_gap'], val_quick['p_words_gap']):.4f}) | "
                  f"open-to-close AUC {vo:.4f}, from the gap output {vgo:.4f} (word-count {roc_auc_score(val_quick['label_o2c'], val_quick['p_words_gap']):.4f})", flush=True)
        if done % 10 == 0 and done % SAVE_EVERY:
            sps = (time.time() - t0) / (done - start_step)
            print(f"step {done}/{total_steps} | loss {running / n_run:.4f} | {sps:.1f} s per step | about {sps * (total_steps - done) / 60:.0f} min left", flush=True)
        stopped = bool(STOP_AFTER_STEPS) and done - start_step >= STOP_AFTER_STEPS and done < total_steps
        if done % SAVE_EVERY == 0 or stopped:
            save_checkpoint(done)
            el = time.time() - t0
            print(f"step {done}/{total_steps} | loss {running / n_run:.4f} ({NO_SKILL:.4f} = no skill) | "
                  f"{el / 60:.0f} min this run, about {el / (done - start_step) * (total_steps - done) / 60:.0f} min left | checkpoint saved")
            running, n_run = 0.0, 0
        if stopped: break
    if not stopped:
        model.save_pretrained(FINAL); save_head(FINAL); print("training finished - final adapter saved")
TRAINED = os.path.isdir(FINAL)

# ===== cell 13 =====
assert TRAINED, "training is not finished yet - run the training cell again (it continues from the checkpoint)"

@torch.no_grad()
def predict(df, bs=32):
    model.eval(); head.eval()
    idx = np.argsort(df["prompt"].str.len().to_numpy(), kind="stable"); out = np.zeros((len(df), 2))
    for i in range(0, len(df), bs):
        j = idx[i : i + bs]
        with torch.autocast("cuda", dtype=DTYPE):
            lg = answer_logits(df["prompt"].iloc[j].tolist())
        out[j] = lg.float().cpu().numpy()
    return out

res = ex[ex.split != "train"].reset_index(drop=True)
os.makedirs(PRED_PARTS, exist_ok=True); t0, PART, z = time.time(), 2000, np.zeros((len(res), 2))
for i in range(0, len(res), PART):
    path = os.path.join(PRED_PARTS, f"part_{i:06d}.npy")
    if os.path.exists(path):
        z[i : i + PART] = np.load(path)
    else:
        z[i : i + PART] = predict(res.iloc[i : i + PART]); np.save(path, z[i : i + PART])
        print(f"scored {min(i + PART, len(res)):,}/{len(res):,} | {(time.time() - t0) / 60:.0f} min this run", flush=True)
res["z_gap"], res["z_o2c"] = z[:, 0], z[:, 1]
res["p_gap"], res["p_o2c"] = 1 / (1 + np.exp(-z[:, 0])), 1 / (1 + np.exp(-z[:, 1]))
res["z_both"] = res["z_gap"] / res["z_gap"].std() + res["z_o2c"] / res["z_o2c"].std()

COLS = {"Qwen, open-to-close output": "z_o2c", "Qwen, gap output": "z_gap", "Qwen, both outputs added": "z_both", **REFS}
tables = {part: report(res[res.split == part], COLS, f"\n=== {part} ({(res.split == part).sum():,} examples, {res.loc[res.split == part, 'date'].nunique()} days) ===") for part in ["val", "test"]}

# ---- what does the news add once the opening gap is known? small models fitted on the validation year, applied to the test years ----
va, te = res[res.split == "val"], res[res.split == "test"].copy()
def stack(cols):
    X = lambda d: np.column_stack([d[c].to_numpy() if isinstance(c, str) else d[c[0]].to_numpy() * d[c[1]].to_numpy() for c in cols])
    mu, sd = X(va).mean(0), X(va).std(0) + 1e-9
    m = LogisticRegression(C=1.0, max_iter=500).fit((X(va) - mu) / sd, va["label_o2c"]); return m.decision_function((X(te) - mu) / sd)
te["s_gap_only"] = stack(["r_gap"])
te["s_gap_words"] = stack(["r_gap", "p_words_gap", ("r_gap", "p_words_gap")])
te["s_gap_qwen"] = stack(["r_gap", "z_gap", "z_o2c", ("r_gap", "z_gap")])
stacked = report(te, {"opening gap only": "s_gap_only", "opening gap + word-count model": "s_gap_words", "opening gap + Qwen": "s_gap_qwen"},
                 "\n=== test, for a trader who sees the gap at the open ===")

print("\nQwen (both outputs added), long-short open-to-close by test year, basis points per day:")
for y, g in te.groupby(te.date.dt.year):
    ls = long_short(g, "z_both"); wd = within_day(g, "label_o2c", "z_both"); print(f"  {y}: {ls[0]:+6.1f} +- {ls[1]:.1f} | AUC {wd[0]:.4f} +- {wd[1]:.4f} | {len(g):,} examples")
print("\nQwen test AUC (open-to-close, both outputs added) by number of pre-open headlines:")
for lo, hi in [(1, 1), (2, 3), (4, 10**6)]:
    s = te[(te.n_headlines >= lo) & (te.n_headlines <= hi)]
    if len(s) > 500: print(f"  {lo}{'' if lo == hi else ('-' + str(hi) if hi < 10**6 else '+')} headlines: pooled AUC {roc_auc_score(s.label_o2c, s.z_both):.4f} ({len(s):,} examples)")

rows = []
for part, tb in tables.items():
    s = res[res.split == part]
    for _, r in tb.iterrows():
        col = COLS[r["inputs"]]; p = (1 / (1 + np.exp(-s[col]))) if col.startswith("z_") else s[col]
        rows.append({"architecture": ARCH, "target": "beats the market open-to-close (news before the open)", "period": part, "inputs": r["inputs"], "trees": np.nan,
                     "AUC": roc_auc_score(s.label_o2c, s[col]), "accuracy": accuracy_score(s.label_o2c, (s[col] > (0 if col.startswith(("z_", "fade")) else 0.5))),
                     "log-loss": log_loss(s.label_o2c, np.clip(p, 1e-6, 1 - 1e-6)) if not col.startswith("fade") and col != "z_both" else np.nan, "examples": len(s),
                     "AUC within day": r["open-to-close AUC"], "AUC within day +-": r["+-"], "gap AUC within day": r["gap AUC"],
                     "long-short bp/day": r["long-short bp/day"], "long-short +-": r["+- bp"]})
for _, r in stacked.iterrows():
    rows.append({"architecture": ARCH, "target": "beats the market open-to-close (gap known)", "period": "test", "inputs": r["inputs"], "trees": np.nan,
                 "AUC": np.nan, "accuracy": np.nan, "log-loss": np.nan, "examples": len(te), "AUC within day": r["open-to-close AUC"], "AUC within day +-": r["+-"],
                 "gap AUC within day": r["gap AUC"], "long-short bp/day": r["long-short bp/day"], "long-short +-": r["+- bp"]})
metrics = pd.DataFrame(rows)

# ===== cell 14 =====
out = res[["ticker", "date", "split", "sector", "r_gap", "r_o2c", "r_c2c", "label_gap", "label_o2c", "n_headlines", "p_o2c", "p_gap", "z_o2c", "z_gap", "z_both", "p_words_gap", "p_words_o2c"]].copy()
out.insert(0, "architecture", ARCH)
out.to_parquet(os.path.join(RESULTS, "predictions.parquet"), index=False)
metrics.to_csv(os.path.join(RESULTS, "metrics.csv"), index=False)
json.dump({"architecture": ARCH, "model": MODEL_ID, "train_end": TRAIN_END, "val_end": VAL_END, "test_end": TEST_END, "seed": SEED, "sources": SOURCES,
           "preopen_margin_min": PREOPEN_MARGIN_MIN, "n_train": int((ex.split == "train").sum()), "day_headlines": DAY_HEADLINES, "history_days": HISTORY_DAYS,
           "task": "headlines stamped after the previous close and before the open + prices to the previous close -> (1) gap vs SPY, (2) open-to-close vs SPY",
           "readout": READOUT, "pool": POOL, "head_input": "standardised", "head_hidden": HEAD_HIDDEN, "head_lr": HEAD_LR, "max_len": MAX_LEN,
           "batch": BATCH_SIZE * GRAD_ACCUM, "lr": LR, "lora_r": LORA_R, "epochs": EPOCHS, "target_mode": TARGET_MODE, "drop_recap": DROP_RECAP},
          open(os.path.join(RESULTS, "config.json"), "w"), indent=1)
print("saved to", RESULTS, ":", sorted(os.listdir(RESULTS)))
