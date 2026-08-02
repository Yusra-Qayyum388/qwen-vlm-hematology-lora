"""
Usage:
    python -m src.compare_results

Reads results/lora_4pct_results.json and results/lora_10pct_results.json
(produced by src/evaluate.py) and prints/saves a single comparison table —
this is the actual deliverable table for your supervisor.
"""
import json
import os
import pandas as pd

from configs.config import EVAL

RUNS = ["lora_4pct", "lora_10pct"]
LANGS = ["en", "ur", "combined"]
METRICS = ["bleu4", "rouge_l", "bertscore_f1"]


def main():
    rows = []
    for run in RUNS:
        path = os.path.join(EVAL.results_dir, f"{run}_results.json")
        if not os.path.exists(path):
            print(f"Missing: {path} — run src/evaluate.py for this run first.")
            continue
        with open(path) as f:
            data = json.load(f)
        for lang in LANGS:
            if lang not in data:
                continue
            row = {"run": run, "language": lang}
            row.update({m: data[lang].get(m) for m in METRICS})
            rows.append(row)

    if not rows:
        print("No results found yet.")
        return

    df = pd.DataFrame(rows)
    print("\n=== Final Comparison: LoRA 4% vs 10%, English vs Urdu ===\n")
    print(df.to_string(index=False))

    out_path = os.path.join(EVAL.results_dir, "final_comparison_table.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

