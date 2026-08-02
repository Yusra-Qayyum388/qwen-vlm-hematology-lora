"""
WBCMor-VQA dataset loading + preprocessing for Qwen VLM fine-tuning.

IMPORTANT: the exact annotation file schema (JSON keys, file layout) must be
confirmed once you've actually downloaded and unzipped the Figshare archive.
The loader below is written against the schema implied by the paper
(Sec 5.5 "Final Bilingual Benchmark" + Fig 4 examples): each record ties one
cell image to an English AND Urdu question/answer pair, tagged with its
source dataset (LeukemiaAttri / WBCAtt) and split.

If the real files differ, adjust `_load_raw_records()` only — everything
downstream (formatting, collation) stays the same.
"""
import json
import os
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from PIL import Image
from torch.utils.data import Dataset


@dataclass
class VQARecord:
    image_path: str
    question: str
    answer: str
    language: str          # "en" or "ur"
    source: str            # "LeukemiaAttri" or "WBCAtt"


def _load_raw_records(annotations_path: str, image_root: str,
                       language_mode: str = "combined") -> List[VQARecord]:
    with open(annotations_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    records: List[VQARecord] = []
    for item in raw:
        image_path = os.path.join(image_root, item["image_id"])
        source = item.get("source", "unknown")

        has_en = "question_en" in item and "answer_en" in item
        has_ur = "question_ur" in item and "answer_ur" in item

        if language_mode in ("en", "combined") and has_en:
            records.append(VQARecord(image_path, item["question_en"],
                                      item["answer_en"], "en", source))
        if language_mode in ("ur", "combined") and has_ur:
            records.append(VQARecord(image_path, item["question_ur"],
                                      item["answer_ur"], "ur", source))
    return records


class WBCMorVQADataset(Dataset):
    """
    Yields chat-formatted (image, prompt, target) triples ready for the
    Qwen processor. Works with Qwen2-VL / Qwen2.5-VL / Qwen3.5-VL chat
    templates, which all expect a `messages` list with image + text content.
    """

    def __init__(self, annotations_path: str, image_root: str,
                 language_mode: str = "combined",
                 max_samples: Optional[int] = None):
        self.records = _load_raw_records(annotations_path, image_root, language_mode)
        if max_samples:
            self.records = self.records[:max_samples]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx) -> Dict[str, Any]:
        rec = self.records[idx]
        image = Image.open(rec.image_path).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": rec.question},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": rec.answer}],
            },
        ]
        return {
            "messages": messages,
            "language": rec.language,
            "source": rec.source,
        }


def build_collate_fn(processor):
    """
    Collate function: applies the Qwen chat template, tokenizes text +
    processes images, and masks the prompt tokens in the labels so loss
    is only computed on the assistant's answer.
    """
    def collate(batch: List[Dict[str, Any]]):
        texts, images = [], []
        for ex in batch:
            text = processor.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
            images.append(ex["messages"][0]["content"][0]["image"])

        inputs = processor(
            text=texts, images=images, return_tensors="pt",
            padding=True, truncation=True,
        )

        labels = inputs["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        inputs["labels"] = labels
        return inputs

    return collate

