"""Prepare the canonical RoNLI dataset from the original ACL 2024 repository.

Source: https://github.com/Eduard6421/RONLI (Poesina et al., ACL 2024),
pinned to commit ``RONLI_COMMIT``. Only these three files are read:

    dataset/datasets/train.json        55,102 pairs, distant supervision
    dataset/datasets/validation.json    3,059 pairs, manually annotated
    dataset/datasets/test.json          3,000 pairs, manually annotated

The repo also ships train_easy/train_hard/train_curriculum*, old_validation
and a second validation.json; they must NOT be globbed into the splits.

Upstream label ids, confirmed in corpus/NLI_extractor.py and
dataset/generate_datasets/check_outputs.py (word_to_class):

    0 = Contrastive   (contradiction)
    1 = Entailment
    2 = Consequence   (reasoning)
    3 = Unrelated     (random pairs; the "neutral" class)

RoNLI is a 4-class corpus. Earlier Hub copies treated it as 3-class MNLI
(entailment / neutral / contradiction), dropped Unrelated, and mixed
curriculum files into train. Those copies are deprecated.

Output: alina0195/romteb-ronli-updated, original splits kept verbatim:

    train      : train.json
    validation : validation.json   (dev; use for early stopping / LR selection)
    test       : test.json         (3,000 pairs; score only here)

USAGE:
    ./apptainer-exec-romteb.sh romteb/data_prep/prep_ronli.py --dry_run
    ./apptainer-exec-romteb.sh romteb/data_prep/prep_ronli.py
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

RONLI_COMMIT = "fd75ce0a8cf09af638a94efea2e0e016bbfcb112"
GITHUB_ZIP_URL = f"https://github.com/Eduard6421/RONLI/archive/{RONLI_COMMIT}.zip"
SPLIT_FILES = {
    "train": "dataset/datasets/train.json",
    "validation": "dataset/datasets/validation.json",
    "test": "dataset/datasets/test.json",
}
EXPECTED_ROWS = {"train": 55_102, "validation": 3_059, "test": 3_000}
EXPECTED_LABELS = {
    "train": {0: 2_463, 1: 1_236, 2: 24_411, 3: 26_992},
    "validation": {0: 74, 1: 72, 2: 1_135, 3: 1_778},
    "test": {0: 74, 1: 96, 2: 952, 3: 1_878},
}

TARGET_REPO = "alina0195/romteb-ronli-updated"
DEPRECATED_REPO = "alina0195/romteb-ronli"
LABEL_NAMES = {0: "Contrastive", 1: "Entailment", 2: "Consequence", 3: "Unrelated"}
LABEL_NAME_LIST = [LABEL_NAMES[i] for i in range(4)]


def load_raw_splits(source_dir: str | None = None) -> dict[str, list[dict]]:
    """Read the three split files from a local clone or the pinned GitHub zip."""
    if source_dir:
        root = Path(source_dir)
        return {
            split: json.loads((root / rel).read_text(encoding="utf-8"))
            for split, rel in SPLIT_FILES.items()
        }

    print(f"Downloading {GITHUB_ZIP_URL} ...")
    with urllib.request.urlopen(GITHUB_ZIP_URL, timeout=300) as resp:
        blob = resp.read()
    out: dict[str, list[dict]] = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        prefix = z.namelist()[0].split("/")[0]
        for split, rel in SPLIT_FILES.items():
            with z.open(f"{prefix}/{rel}") as f:
                out[split] = json.load(f)
    return out


def normalize(records: list[dict], split: str) -> list[dict]:
    """Keep upstream text and ids as they are; fail loudly on anything unexpected."""
    rows = []
    for i, r in enumerate(records):
        s1 = r.get("sentence1")
        s2 = r.get("sentence2")
        label = r.get("label")
        if not isinstance(s1, str) or not isinstance(s2, str):
            raise ValueError(f"[{split}] row {i}: sentence1/sentence2 must be strings")
        if not s1.strip() or not s2.strip():
            raise ValueError(f"[{split}] row {i} guid={r.get('guid')}: empty sentence")
        if label not in LABEL_NAMES:
            raise ValueError(f"[{split}] row {i} guid={r.get('guid')}: unexpected label {label!r}")
        rows.append({
            "sentence1": s1,
            "sentence2": s2,
            "label": int(label),
            "guid": str(r.get("guid", "")),
        })
    return rows


def leakage_report(splits: dict[str, list[dict]]) -> dict:
    def pairs(rows):
        return {(r["sentence1"], r["sentence2"]) for r in rows}

    train_pairs = pairs(splits["train"])
    val_pairs = pairs(splits["validation"])
    test_pairs = pairs(splits["test"])
    return {
        "validation_pairs_also_in_train": len(val_pairs & train_pairs),
        "test_pairs_also_in_train": len(test_pairs & train_pairs),
        "test_pairs_also_in_validation": len(test_pairs & val_pairs),
        "unique_train_pairs": len(train_pairs),
        "unique_validation_pairs": len(val_pairs),
        "unique_test_pairs": len(test_pairs),
    }


def build(source_dir: str | None = None) -> tuple[dict[str, list[dict]], dict]:
    raw = load_raw_splits(source_dir)
    for split, n in EXPECTED_ROWS.items():
        if len(raw[split]) != n:
            raise ValueError(f"{split} has {len(raw[split])} rows, expected {n}")

    splits = {split: normalize(recs, split) for split, recs in raw.items()}
    for split, rows in splits.items():
        counts = dict(Counter(r["label"] for r in rows))
        if counts != EXPECTED_LABELS[split]:
            raise ValueError(f"{split} label counts {counts} != {EXPECTED_LABELS[split]}")

    stats = {
        "source": f"Eduard6421/RONLI@{RONLI_COMMIT[:7]}",
        "label_names": LABEL_NAMES,
        "label_counts": {
            split: {LABEL_NAMES[k]: v for k, v in sorted(EXPECTED_LABELS[split].items())}
            for split in splits
        },
        **leakage_report(splits),
    }
    return splits, stats


DATASET_CARD = """\
---
language:
- ro
license: cc-by-nc-sa-4.0
task_categories:
- text-classification
pretty_name: RoNLI
size_categories:
- 10K<n<100K
annotations_creators:
- machine-generated
- expert-generated
language_creators:
- found
source_datasets:
- original
paperswithcode_id: ronli
tags:
- nli
- romanian
---

# RoNLI (original splits)

Canonical copy of **RoNLI**, the Romanian Natural Language Inference corpus from
Poesina, Caragea and Ionescu, ACL 2024. Rows are taken verbatim from
[`Eduard6421/RONLI`](https://github.com/Eduard6421/RONLI) at commit
`fd75ce0a8cf09af638a94efea2e0e016bbfcb112`.

This repository **replaces** the broken Hub copies that mixed curriculum files
into train, dropped the Unrelated class, and replaced the 3,000-pair test set
with a 244-pair slice. Those copies lived at
[`alina0195/romteb-ronli`](https://huggingface.co/datasets/alina0195/romteb-ronli)
and are **deprecated**. Use this repository instead.

## Splits

| split | pairs | annotation |
|---|---|---|
| `train` | 55,102 | distant supervision (discourse markers, then stripped) |
| `validation` | 3,059 | manual |
| `test` | 3,000 | manual |

Use `validation` for early stopping and hyperparameter choice. Score only `test`.
Do not merge validation into test.

Curriculum files from the original repo (`train_easy`, `train_hard`,
`train_curriculum*`) are **not** included.

## Labels (4 classes)

RoNLI is **not** 3-class MNLI. Upstream ids:

| id | name | MNLI analogue |
|---|---|---|
| 0 | Contrastive | contradiction |
| 1 | Entailment | entailment |
| 2 | Consequence | *(no MNLI class; reasoning / "thus")* |
| 3 | Unrelated | neutral |

| split | Contrastive | Entailment | Consequence | Unrelated |
|---|---|---|---|---|
| train | 2,463 | 1,236 | 24,411 | 26,992 |
| validation | 74 | 72 | 1,135 | 1,778 |
| test | 74 | 96 | 952 | 1,878 |

## Columns

- `sentence1` (`string`)
- `sentence2` (`string`)
- `label` (`ClassLabel`: Contrastive, Entailment, Consequence, Unrelated)
- `guid` (`string`)

## License

[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), as in the
original repository.

## Citation

```bibtex
@inproceedings{poesina2024ronli,
  title={A Novel Cartography-Based Curriculum Learning Method Applied on RoNLI: The First Romanian Natural Language Inference Corpus},
  author={Poesina, Eduard Gabriel and Caragea, Cornelia and Ionescu, Radu Tudor},
  booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year={2024}
}
```
"""


DEPRECATED_CARD = """\
---
license: cc-by-nc-sa-4.0
pretty_name: RoNLI (deprecated)
---

# Deprecated

This dataset is **deprecated**. Do not use it for new experiments.

The files here mixed curriculum subsets into train (128,546 rows instead of
55,102), dropped the Unrelated class, and replaced the original 3,000-pair
test set with 244 pairs. Label names were also mapped as if RoNLI were 3-class
MNLI.

Use the original splits instead:

**[`alina0195/romteb-ronli-updated`](https://huggingface.co/datasets/alina0195/romteb-ronli-updated)**

```python
from datasets import load_dataset
ds = load_dataset("alina0195/romteb-ronli-updated")
```

Source: Poesina et al., ACL 2024, https://github.com/Eduard6421/RONLI
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true", help="Build and print stats, do not push.")
    parser.add_argument("--source_dir", default=None, help="Local RONLI clone instead of the GitHub zip.")
    parser.add_argument("--skip_deprecate", action="store_true", help="Do not update alina0195/romteb-ronli.")
    args = parser.parse_args()

    splits, stats = build(args.source_dir)
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    if args.dry_run:
        print("\n--dry_run set; not pushing to HF.")
        return

    from romteb._hf_datasets import ClassLabel, Dataset, DatasetDict, Features, Value
    from romteb.data_prep._common import print_stats, push_to_hub
    from huggingface_hub import HfApi

    features = Features({
        "sentence1": Value("string"),
        "sentence2": Value("string"),
        "label": ClassLabel(names=LABEL_NAME_LIST),
        "guid": Value("string"),
    })
    out = DatasetDict({
        split: Dataset.from_list(rows, features=features)
        for split, rows in splits.items()
    })
    print_stats("RoNLI", out, text_keys=["sentence1", "sentence2"])
    sha = push_to_hub(
        out,
        TARGET_REPO,
        commit_message=(
            f"RoNLI original splits from RONLI@{RONLI_COMMIT[:7]}: "
            "train 55102 / validation 3059 / test 3000, 4-class labels "
            "(0 Contrastive, 1 Entailment, 2 Consequence, 3 Unrelated)"
        ),
    )

    api = HfApi()
    api.upload_file(
        path_or_fileobj=DATASET_CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=TARGET_REPO,
        repo_type="dataset",
        commit_message="Dataset card: original RoNLI splits, 4 classes",
    )
    try:
        api.create_tag(
            TARGET_REPO,
            tag="original-splits",
            repo_type="dataset",
            revision=sha,
            tag_message="Canonical original train/validation/test from Eduard6421/RONLI",
            exist_ok=True,
        )
    except TypeError:
        api.create_tag(
            TARGET_REPO,
            tag="original-splits",
            repo_type="dataset",
            revision=sha,
        )

    if not args.skip_deprecate:
        api.upload_file(
            path_or_fileobj=DEPRECATED_CARD.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=DEPRECATED_REPO,
            repo_type="dataset",
            commit_message="Deprecate: use alina0195/romteb-ronli-updated (original RoNLI splits)",
        )
        try:
            api.create_tag(
                DEPRECATED_REPO,
                tag="deprecated",
                repo_type="dataset",
                tag_message="Broken splits; superseded by alina0195/romteb-ronli-updated",
                exist_ok=True,
            )
        except Exception as exc:
            print(f"tag deprecated skipped: {exc}")
        print(f"Deprecated {DEPRECATED_REPO} -> use {TARGET_REPO}")

    print(f"\nPin: revision = {sha!r}")


if __name__ == "__main__":
    main()
