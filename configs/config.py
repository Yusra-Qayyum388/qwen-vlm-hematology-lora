"""
Central configuration for the WBCMor-VQA Qwen-0.8B LoRA fine-tuning pipeline.
Edit the paths in DataConfig once you've downloaded the dataset; everything
else is parameterized so the same code runs both the 4% and 10% LoRA jobs.
"""
import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    # Root folder where images live after extracting the Figshare archive
    image_root: str = "/content/data/images"

    # Annotation files — adjust filenames once you've inspected the actual
    # Figshare archive contents. Expected schema per record (paper Sec 5):
    #   image_id / image_path, question_en, answer_en, question_ur, answer_ur,
    #   source ("LeukemiaAttri" | "WBCAtt"), split ("train" | "test")
    train_annotations: str = "/content/data/annotations/train.json"
    test_annotations: str = "/content/data/annotations/test.json"

    # Which language(s) to train on: "en", "ur", or "combined"
    language_mode: str = "combined"

    max_train_samples: int = None   # set an int for quick smoke tests
    max_eval_samples: int = None


@dataclass
class ModelConfig:
    # Confirm the exact HF repo id before running — Qwen3.5 0.8B multimodal
    model_id: str = "Qwen/Qwen3.5-0.8B-VL-Instruct"   # VERIFY on HF Hub
    torch_dtype: str = "bfloat16"
    max_seq_length: int = 512          # matches paper's Qwen2-VL setting
    max_new_tokens: int = 32           # matches paper's inference setting


@dataclass
class LoraConfig:
    target_pct: float = 0.04           # 0.04 -> ~4%, 0.10 -> ~10%
    rank: int = None                   # auto-searched if None (see src/lora_search.py)
    alpha_multiplier: int = 2          # alpha = rank * alpha_multiplier (common heuristic)
    dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",   # LLM attention
        "gate_proj", "up_proj", "down_proj",       # LLM MLP (adds capacity for 10% run)
    ])
    bias: str = "none"


@dataclass
class TrainConfig:
    output_dir: str = "/content/drive/MyDrive/qwen-vlm-hematology-lora/checkpoints"
    run_name: str = "lora_4pct"        # override per run: lora_4pct / lora_10pct
    num_train_epochs: int = 3          # matches paper baseline
    learning_rate: float = 5e-5        # matches paper baseline for Qwen2-VL
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 20
    save_steps: int = 200
    eval_steps: int = 200
    save_total_limit: int = 2
    seed: int = 42
    bf16: bool = True
    report_to: str = "none"            # set to "wandb" if you want tracking


@dataclass
class EvalConfig:
    metrics: List[str] = field(default_factory=lambda: ["bleu4", "rouge_l", "bertscore"])
    eval_batch_size: int = 4
    results_dir: str = "/content/drive/MyDrive/qwen-vlm-hematology-lora/results"


def get_lora_run_config(target_pct: float, run_name: str) -> "LoraConfig":
    cfg = LoraConfig(target_pct=target_pct)
    return cfg


DATA = DataConfig()
MODEL = ModelConfig()
TRAIN = TrainConfig()
EVAL = EvalConfig()

os.makedirs(TRAIN.output_dir, exist_ok=True) if os.path.isabs(TRAIN.output_dir) else None

