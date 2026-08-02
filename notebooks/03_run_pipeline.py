# ============================================================
# FULL PIPELINE — run these cells in order in Colab (T4 GPU)
# Assumes Cells 1-3 from before already ran (env, Drive+GitHub, data)
# ============================================================

# ---- CELL A: pull latest code from your repo ----
%cd /content/repo
!git pull
!pip install -q -r requirements.txt

# ---- CELL B: point config at your actual downloaded dataset paths ----
# Edit configs/config.py directly (DataConfig.image_root, train/test
# annotation paths) to match what you found inside the Figshare archive.
# Quick sanity check before training:
from configs.config import DATA
import json, os
print("image_root exists:", os.path.isdir(DATA.image_root))
print("train_annotations exists:", os.path.isfile(DATA.train_annotations))
with open(DATA.train_annotations) as f:
    sample = json.load(f)[:2]
print(json.dumps(sample, indent=2, ensure_ascii=False))

# ---- CELL C: smoke test on a tiny subset before committing GPU hours ----
!python -m src.train --target_pct 0.04 --run_name smoke_test --max_train_samples 20

# ---- CELL D: full training run #1 — LoRA at ~4% trainable params ----
!python -m src.train --target_pct 0.04 --run_name lora_4pct

# ---- CELL E: full training run #2 — LoRA at ~10% trainable params ----
!python -m src.train --target_pct 0.10 --run_name lora_10pct

# ---- CELL F: evaluate both runs ----
!python -m src.evaluate \
    --adapter_dir /content/drive/MyDrive/qwen-vlm-hematology-lora/checkpoints/lora_4pct \
    --run_name lora_4pct

!python -m src.evaluate \
    --adapter_dir /content/drive/MyDrive/qwen-vlm-hematology-lora/checkpoints/lora_10pct \
    --run_name lora_10pct

# ---- CELL G: final comparison table ----
!python -m src.compare_results

# ---- CELL H: push everything (code + results, NOT checkpoints) to GitHub ----
%cd /content/repo
!git add .
!git commit -m "Add training runs, evaluation results, and comparison table"
!git push

