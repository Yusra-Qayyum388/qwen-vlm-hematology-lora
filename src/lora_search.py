"""
Finds the LoRA rank `r` that gets trainable params closest to a target
percentage (e.g. 4% or 10%) of the base model's total parameters, for a
given set of target_modules. This removes guesswork from "LoRA 0.04 /
0.10 parameter finetuning" — we directly hit the requested budget instead
of picking an arbitrary rank.
"""
from peft import LoraConfig as PeftLoraConfig, get_peft_model
import copy


def _trainable_pct(model) -> float:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable / total


def find_rank_for_target(base_model, target_modules, target_pct: float,
                          alpha_multiplier: int = 2, dropout: float = 0.05,
                          bias: str = "none", search_space=(2, 4, 8, 16, 32, 64, 128, 256)):
    """
    Tries increasing ranks, returns the (rank, achieved_pct, peft_model)
    whose trainable % is closest to target_pct without wildly overshooting.
    NOTE: this wraps/unwraps the model repeatedly — call it once per run,
    not inside the training loop.
    """
    results = []
    for r in search_space:
        model_copy = copy.deepcopy(base_model)
        cfg = PeftLoraConfig(
            r=r,
            lora_alpha=r * alpha_multiplier,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias=bias,
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model_copy, cfg)
        pct = _trainable_pct(peft_model)
        results.append((r, pct))
        del model_copy, peft_model
        if pct >= target_pct:
            break

    # pick the closest match
    best_r, best_pct = min(results, key=lambda x: abs(x[1] - target_pct))
    print("Rank search results:")
    for r, pct in results:
        marker = "  <-- selected" if r == best_r else ""
        print(f"  r={r:>4}  trainable={pct*100:.2f}%{marker}")

    final_cfg = PeftLoraConfig(
        r=best_r,
        lora_alpha=best_r * alpha_multiplier,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias=bias,
        task_type="CAUSAL_LM",
    )
    final_model = get_peft_model(base_model, final_cfg)
    final_model.print_trainable_parameters()
    return best_r, best_pct, final_model

