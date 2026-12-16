"""Prepare REDv2 as a multi-label emotion dataset for RoMTEB.

The authors' classification setting (RED README) uses ``agreed_labels``:
a bit is 1 only when at least two of the three annotators marked that
emotion. Each example keeps the list of agreed emotion ids. Ties are
kept. Nothing is collapsed to a single argmax.

Order: sadness, surprise, fear, anger, neutral, trust, joy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from romteb._hf_datasets import DatasetDict, load_dataset

from romteb.data_prep._common import print_stats, push_to_hub


TARGET_REPO = "alina0195/romteb-red-v2-multilabel"
LOCAL_DIR = Path(__file__).resolve().parents[2] / "data" / "red_v2_multilabel"
RED_LABELS = [
    "sadness",
    "surprise",
    "fear",
    "anger",
    "neutral",
    "trust",
    "joy",
]
SOURCE_FILES = {
    "train": "https://raw.githubusercontent.com/Alegzandra/RED-Romanian-Emotion-Datasets/main/REDv2/data/train.json",
    "validation": "https://raw.githubusercontent.com/Alegzandra/RED-Romanian-Emotion-Datasets/main/REDv2/data/valid.json",
    "test": "https://raw.githubusercontent.com/Alegzandra/RED-Romanian-Emotion-Datasets/main/REDv2/data/test.json",
}


def agreed_ids(agreed_labels) -> list[int] | None:
    if not isinstance(agreed_labels, list) or len(agreed_labels) != len(RED_LABELS):
        return None
    return [i for i, value in enumerate(agreed_labels) if int(value) == 1]


def _normalize_split(split):
    def _map_row(row):
        text = (row.get("text") or "").strip()
        label = agreed_ids(row.get("agreed_labels")) or []
        return {"text": text, "label": label}

    mapped = split.map(_map_row)
    mapped = mapped.filter(lambda row: bool(row["text"]) and bool(row["label"]))
    keep_cols = {"text", "label"}
    drop_cols = [c for c in mapped.column_names if c not in keep_cols]
    if drop_cols:
        mapped = mapped.remove_columns(drop_cols)
    return mapped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    raw = load_dataset("json", data_files=SOURCE_FILES)
    out = DatasetDict({split: _normalize_split(ds) for split, ds in raw.items()})

    print_stats("REDv2EmotionMultilabelClassification", out, text_keys=["text"])
    print(f"Labels: {dict(enumerate(RED_LABELS))}")
    print("Target: agreed_labels (1 iff at least 2 of 3 annotators).")

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    for split, part in out.items():
        part.to_json(LOCAL_DIR / f"{split}.jsonl")
    print(f"Wrote {LOCAL_DIR}")

    if args.dry_run:
        return
    try:
        sha = push_to_hub(
            out,
            TARGET_REPO,
            commit_message="REDv2 multi-label agreed emotions",
        )
    except Exception as exc:
        print(f"Hub upload skipped: {exc}")
        print("The task reads the local jsonl files until a revision is pinned.")
        return
    print(f"\nPin: revision = {sha!r}")


if __name__ == "__main__":
    main()
