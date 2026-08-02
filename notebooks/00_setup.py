# ============================================================
# CELL 1 — Environment setup
# Run this first in a fresh Colab session (Runtime: T4 GPU)
# ============================================================

!nvidia-smi   # confirm you actually got a GPU

!pip install -q -U transformers accelerate peft bitsandbytes \
    datasets pillow sentencepiece huggingface_hub wandb qwen-vl-utils

import torch
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

