"""Builds the trained model from the public Qwen3-0.6B-Base and the files in this folder, and scores prompts.

What is stored here (41 MB) is everything that was trained:
    adapter_model.safetensors, adapter_config.json   the LoRA adapters
    head.pt                                          the output network and the standardisation values (mu, sd)
    model_info.json                                  settings and the scale of the outputs
The base model (about 1.2 GB) is downloaded from Hugging Face on first use; it is public and needs no token.

Use from the repository root:

    python model/load_model.py                     # scores a built-in example

    from model.load_model import PreopenModel, make_prompt
    m = PreopenModel()
    prompt = make_prompt("BKU", [(-2.4, -1.1, 1.1), (0.6, 1.0, 1.3), (-0.6, -0.2, 0.6), (-0.7, 0.4, 0.6), (0.8, 0.2, 0.8)],
                         stock_20d=-4.7, market_20d=2.0, headlines=["BankUnited, Inc. Reports Q2 EPS of $0.46 vs $0.45 Est"])
    m.score([prompt])        # -> array of shape [n, 2]: column 0 = opening gap, column 1 = open-to-close

Outputs are in units of the target's training-period standard deviation: multiply column 1 by model_info["sigma_o2c"]
to get an expected open-to-close return relative to the market. The model was built for ranking one day's stocks
against each other; a single score on its own means little.
"""
import json, os
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))


def make_prompt(ticker, days, stock_20d, market_20d, headlines):
    """The prompt format the model was trained on.

    ticker      the stock's symbol
    days        the last five trading days, oldest first; each (stock change %, market change %, volume / 20-day average)
    stock_20d   the stock's change over the last 20 trading days, in percent (to the previous close)
    market_20d  the market's (SPY) change over the same 20 days, in percent
    headlines   headlines published after the previous close and at least 5 minutes before the open, oldest first
    """
    price = "P " + "; ".join(f"{round(s * 10)},{round(m * 10)},{round(v * 10)}" for s, m, v in days) + f" | 20d {round(stock_20d * 10)},{round(market_20d * 10)}"
    news = "\n".join("H: " + h[:110] for h in headlines[-12:])
    return f"{ticker}\n{price}\n{news}\nOpen:"


class _Head(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.register_buffer("mu", torch.zeros(hidden))
        self.register_buffer("sd", torch.ones(hidden))
        self.net = torch.nn.Sequential(torch.nn.Linear(hidden, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2))

    def forward(self, h):
        return self.net((h - self.mu) / self.sd)


class PreopenModel:
    def __init__(self, folder=HERE, device=None):
        self.info = json.load(open(os.path.join(folder, "model_info.json")))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        base_id = self.info["base_model"]
        self.tok = AutoTokenizer.from_pretrained(base_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"
        base = AutoModelForCausalLM.from_pretrained(base_id, dtype=self.dtype).to(self.device)      # downloads Qwen on first use
        self.model = PeftModel.from_pretrained(base, folder).eval()                                   # attaches the LoRA adapters
        self.head = _Head(self.model.config.hidden_size).to(self.device)
        self.head.load_state_dict(torch.load(os.path.join(folder, "head.pt"), map_location=self.device, weights_only=True))
        self.head.eval()

    @torch.no_grad()
    def score(self, prompts, batch_size=32):
        """-> numpy array [n, 2]: column 0 = opening gap vs market, column 1 = open-to-close vs market (the prediction)."""
        order = np.argsort([len(p) for p in prompts], kind="stable")
        out = np.zeros((len(prompts), 2))
        core = self.model.get_base_model()
        core = getattr(core, core.base_model_prefix)
        for i in range(0, len(prompts), batch_size):
            j = order[i:i + batch_size]
            enc = self.tok([prompts[k] for k in j], padding=True, truncation=True, max_length=self.info["max_tokens"], return_tensors="pt").to(self.device)
            with torch.autocast(self.device, dtype=self.dtype, enabled=self.device == "cuda"):
                states = core(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (states * mask).sum(1) / mask.sum(1)                                             # average over the real tokens
            out[j] = self.head(pooled).float().cpu().numpy()
        return out


if __name__ == "__main__":
    m = PreopenModel()
    days = [(-2.4, -1.1, 1.1), (0.6, 1.0, 1.3), (-0.6, -0.2, 0.6), (-0.7, 0.4, 0.6), (0.8, 0.2, 0.8)]
    examples = {"earnings beat": ["BankUnited, Inc. Reports Q2 EPS of $0.46 vs $0.45 Est"],
                "earnings miss": ["BankUnited, Inc. Reports Q2 EPS of $0.40 vs $0.45 Est"],
                "share offering": ["BankUnited Announces Proposed Public Offering of Common Stock"]}
    prompts = [make_prompt("BKU", days, -4.7, 2.0, h) for h in examples.values()]
    print(prompts[0], "\n")
    z = m.score(prompts)
    for (name, _), (gap, o2c) in zip(examples.items(), z):
        print(f"{name:15} gap output {gap:+.3f}   open-to-close output {o2c:+.3f}   (expected open-to-close vs market: {o2c * m.info['sigma_o2c'] * 100:+.2f}%)")
