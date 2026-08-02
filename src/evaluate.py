"""
Usage:
    python -m src.evaluate --adapter_dir <path to a saved run> --run_name lora_4pct

Computes BLEU-4, ROUGE-L, and BERTScore (matching the paper's evaluation
protocol) on the test split, broken down by language (en / ur) so you can
directly compare against Table 4 of the paper and against your own 4% vs
10% runs.
"""
import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoProcessor, AutoModelForVision2Seq
from evaluate import load as load_metric  # HF `evaluate` library

from configs.config import DATA, MODEL, EVAL
from src.data import WBCMorVQADataset


def generate_predictions(model, processor, dataset, max_new_tokens, batch_size):
    model.eval()
    predictions, references, languages = [], [], []

    with torch.no_grad():
        for i in range(0, len(dataset), batch_size):
            batch = [dataset[j] for j in range(i, min(i + batch_size, len(dataset)))]
            for ex in batch:
                messages = ex["messages"]
                prompt_messages = [messages[0]]  # user turn only, for inference
                text = processor.apply_chat_template(
                    prompt_messages, tokenize=False, add_generation_prompt=True
                )
                image = messages[0]["content"][0]["image"]
                inputs = processor(text=[text], images=[image],
                                    return_tensors="pt").to(model.device)

                output_ids = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False  # greedy, matches paper
                )
                gen_text = processor.batch_decode(
                    output_ids[:, inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )[0]

                reference = messages[1]["content"][0]["text"]
                predictions.append(gen_text.strip())
                references.append(reference.strip())
                languages.append(ex["language"])

    return predictions, references, languages


def compute_metrics(predictions, references):
    bleu = load_metric("bleu")
    rouge = load_metric("rouge")
    bertscore = load_metric("bertscore")

    bleu_score = bleu.compute(
        predictions=[p.split() for p in predictions],
        references=[[r.split()] for r in references],
        max_order=4,
    )["bleu"]

    rouge_score = rouge.compute(predictions=predictions, references=references)["rougeL"]

    bert_score = bertscore.compute(
        predictions=predictions, references=references, lang="en"
    )
    bert_f1 = sum(bert_score["f1"]) / len(bert_score["f1"])

    return {"bleu4": bleu_score, "rouge_l": rouge_score, "bertscore_f1": bert_f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_dir", type=str, required=True)
    parser.add_argument("--run_name", type=str, required=True)
    args = parser.parse_args()

    print(f"=== Loading base model + adapter from {args.adapter_dir} ===")
    base_model = AutoModelForVision2Seq.from_pretrained(
        MODEL.model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    processor = AutoProcessor.from_pretrained(args.adapter_dir)

    test_ds = WBCMorVQADataset(
        DATA.test_annotations, DATA.image_root, language_mode="combined",
        max_samples=DATA.max_eval_samples,
    )

    predictions, references, languages = generate_predictions(
        model, processor, test_ds, MODEL.max_new_tokens, EVAL.eval_batch_size
    )

    results = {}
    for lang in ["en", "ur"]:
        idxs = [i for i, l in enumerate(languages) if l == lang]
        if not idxs:
            continue
        preds_l = [predictions[i] for i in idxs]
        refs_l = [references[i] for i in idxs]
        results[lang] = compute_metrics(preds_l, refs_l)
        print(f"[{lang}] {results[lang]}")

    results["combined"] = compute_metrics(predictions, references)
    print(f"[combined] {results['combined']}")

    os.makedirs(EVAL.results_dir, exist_ok=True)
    out_path = os.path.join(EVAL.results_dir, f"{args.run_name}_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()

