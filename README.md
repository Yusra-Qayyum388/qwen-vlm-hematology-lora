# Qwen 0.8B VLM — LoRA Fine-tuning on WBCMor-VQA (Multilingual Hematology)

Fine-tuning Qwen3.5-0.8B (multimodal) on the WBCMor-VQA bilingual
(English/Urdu) hematology VQA dataset using LoRA at two capacity
budgets: ~4% and ~10% of total trainable parameters.

## Source paper & dataset
- Paper: Malik et al., "Multilingual Hematology Visual Question Answering
  Dataset" (WBCMor-VQA), arXiv:2606.25246
- Dataset (Figshare): https://figshare.com/articles/dataset/WBC-Mor-VQA_Multilingual_Hematology_Visual_Question_Answering_dataset/32727159
- Reference implementation (Qwen2-VL baseline): https://github.com/intelligentMachines-ITU/WBC-Mor-VQA-dataset
- License: CC BY-NC 4.0 — research use only, not for clinical deployment

## Pipeline structure
```
configs/config.py     - all paths + hyperparameters in one place
src/data.py            - dataset loading + Qwen chat-template formatting
src/lora_search.py     - auto-finds LoRA rank to hit 4% / 10% trainable-param targets
src/model_utils.py     - base model + LoRA loading
src/train.py            - training entrypoint (run once per LoRA budget)
src/evaluate.py        - BLEU-4 / ROUGE-L / BERTScore, split by language
src/compare_results.py - final 4% vs 10%, EN vs UR comparison table
notebooks/              - Colab cells, run in numeric order
```

## How to run (Colab, T4 GPU)
1. `notebooks/00_setup.py` — install deps, confirm GPU
2. `notebooks/01_drive_and_github.py` — mount Drive, auth GitHub
3. `notebooks/02_load_dataset.py` — clone reference repo, fetch dataset
4. Edit `configs/config.py` — set real dataset paths once downloaded
5. `notebooks/03_run_pipeline.py` — smoke test -> both training runs -> eval -> comparison table -> push to GitHub

## Status
- [x] Dataset source confirmed (Figshare + GitHub)
- [x] Pipeline code written (data, LoRA, train, eval, compare)
- [ ] Dataset downloaded and schema verified against `src/data.py` assumptions
- [ ] Qwen3.5-0.8B-VL exact HF repo id confirmed
- [ ] Both LoRA runs completed
- [ ] Results write-up

## Known assumptions to verify
- `src/data.py` assumes annotation JSON keys: `image_id`, `question_en`,
  `answer_en`, `question_ur`, `answer_ur`, `source`. Confirm against the
  real Figshare files and adjust `_load_raw_records()` if different.
- `configs/config.py` model_id `Qwen/Qwen3.5-0.8B-VL-Instruct` — verify
  exact repo id on Hugging Face Hub before the first training run.

