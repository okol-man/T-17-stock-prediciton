#!/bin/bash
# The three arch7 training scripts are arch6's run_qwen.py with three settings changed. Run from the repo root, after build.py.
for v in full noprices nonews; do
  h=5; [ "$v" = noprices ] && h=0
  sed -e "s|^ARCH = .*|ARCH = \"arch7_input_ablation/$v\"|" -e 's|^N_TRAIN = .*|N_TRAIN = 16000|' -e "s|^HISTORY_DAYS = .*|HISTORY_DAYS = $h|" \
      arch6_allstocks_preopen/run_qwen.py > arch7_input_ablation/run_$v.py
done
