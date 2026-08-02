"""
Usage (from repo root, in Colab or terminal):

    python -m src.train --target_pct 0.04 --run_name lora_4pct
    python -m src.train --target_pct 0.10 --run_name lora_10pct

Each run is fully independent and writes its own checkpoint + trainable-%
report, so you end up with two directories to compare in evaluation.
"""
import argparse
import json
import os

from transformers import TrainingArguments, Trainer

from configs.config import DATA, MODEL, TRAIN
from configs.config import LoraConfig as LoraCfgDefaults
from src.data import WBCMorVQADataset, build_collate_fn
from src.model_utils import load_base_model_and_processor, apply_lora


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_pct", type=float, required=True,
                         help="e.g. 0.04 for 4%% or 0.10 for 10%%")
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--max_train_samples", type=int, default=None,
                         help="use a small number first to smoke-test the pipeline")
    args = parser.parse_args()

    lora_defaults = LoraCfgDefaults()
    run_output_dir = os.path.join(TRAIN.output_dir, args.run_name)
    os.makedirs(run_output_dir, exist_ok=True)

    print(f"\n=== Loading base model: {MODEL.model_id} ===")
    model, processor = load_base_model_and_processor(MODEL.model_id, MODEL.torch_dtype)

    print(f"\n=== Applying LoRA, target={args.target_pct*100:.0f}% ===")
    peft_model, rank, achieved_pct = apply_lora(
        model,
        target_modules=lora_defaults.target_modules,
        target_pct=args.target_pct,
        alpha_multiplier=lora_defaults.alpha_multiplier,
        dropout=lora_defaults.dropout,
    )

    # Record the exact config used, for your write-up / reproducibility
    with open(os.path.join(run_output_dir, "lora_run_info.json"), "w") as f:
        json.dump({
            "requested_target_pct": args.target_pct,
            "achieved_pct": achieved_pct,
            "rank": rank,
            "target_modules": lora_defaults.target_modules,
            "alpha": rank * lora_defaults.alpha_multiplier,
        }, f, indent=2)

    print(f"\n=== Loading dataset (language_mode={DATA.language_mode}) ===")
    train_ds = WBCMorVQADataset(
        DATA.train_annotations, DATA.image_root, DATA.language_mode,
        max_samples=args.max_train_samples or DATA.max_train_samples,
    )
    eval_ds = WBCMorVQADataset(
        DATA.test_annotations, DATA.image_root, DATA.language_mode,
        max_samples=DATA.max_eval_samples,
    )
    print(f"Train samples: {len(train_ds)} | Eval samples: {len(eval_ds)}")

    collate_fn = build_collate_fn(processor)

    training_args = TrainingArguments(
        output_dir=run_output_dir,
        run_name=args.run_name,
        num_train_epochs=TRAIN.num_train_epochs,
        learning_rate=TRAIN.learning_rate,
        per_device_train_batch_size=TRAIN.per_device_train_batch_size,
        gradient_accumulation_steps=TRAIN.gradient_accumulation_steps,
        warmup_ratio=TRAIN.warmup_ratio,
        weight_decay=TRAIN.weight_decay,
        logging_steps=TRAIN.logging_steps,
        save_steps=TRAIN.save_steps,
        eval_steps=TRAIN.eval_steps,
        eval_strategy="steps",
        save_total_limit=TRAIN.save_total_limit,
        seed=TRAIN.seed,
        bf16=TRAIN.bf16,
        report_to=TRAIN.report_to,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collate_fn,
    )

    print(f"\n=== Starting training: {args.run_name} ===")
    trainer.train()

    print(f"\n=== Saving LoRA adapter to {run_output_dir} ===")
    peft_model.save_pretrained(run_output_dir)
    processor.save_pretrained(run_output_dir)

    print("Done.")


if __name__ == "__main__":
    main()

