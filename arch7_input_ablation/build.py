"""Three training sets that differ only in what the prompt contains. Same 16,000 training rows, same 60 validation days, same 300 test days."""
import os, pandas as pd
src = pd.read_parquet("arch6_allstocks_preopen/data/examples_d12_h5_n48000_all_all_c110.parquet")
tr = src[src.split == "train"].sample(16000, random_state=1)
va = src[src.split == "val"]; va = va[va.date.isin(pd.Series(va.date.unique()).sample(60, random_state=0))]
te = src[src.split == "test"]; te = te[te.date.isin(pd.Series(te.date.unique()).sample(300, random_state=0))]      # the same 300 days as ablate.py
ex = pd.concat([tr, va, te], ignore_index=True); print(ex.groupby("split").size().to_dict())
for name, h in [("full", 5), ("noprices", 0), ("nonews", 5)]:
    d = ex.copy()
    if name == "nonews": d["news"] = "H: no news"
    os.makedirs(f"arch7_input_ablation/{name}/data", exist_ok=True)
    d.to_parquet(f"arch7_input_ablation/{name}/data/examples_d12_h{h}_n16000_all_all_c110.parquet", index=False)
