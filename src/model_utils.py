"""
Loads the base Qwen VLM and applies LoRA at a target trainable-parameter
budget (e.g. 4% or 10%).
"""
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor

from src.lora_search import find_rank_for_target


def load_base_model_and_processor(model_id: str, torch_dtype: str = "bfloat16"):
    dtype = getattr(torch, torch_dtype)
    model = AutoModelForVision2Seq.from_pretrained(
        model_id, torch_dtype=dtype, device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def apply_lora(model, target_modules, target_pct: float,
                alpha_multiplier: int = 2, dropout: float = 0.05):
    rank, achieved_pct, peft_model = find_rank_for_target(
        base_model=model,
        target_modules=target_modules,
        target_pct=target_pct,
        alpha_multiplier=alpha_multiplier,
        dropout=dropout,
    )
    return peft_model, rank, achieved_pct

