"""RoABSA aspect-level sentiment, one row per annotated aspect.

Source: upb-nlp/RoABSA. Each ``aspect - polarity`` pair becomes:

    {review} [sep] {aspect}   ->   polarity

The published test split repeats every review four times: annotators 22
and 26, and each of those rows again. Test keeps annotator 22 and drops
the extra copy. Train is already one row per review, so dedupe is a
no-op there. A review that lists the same aspect twice with different
polarities would produce the same input twice; those pairs are dropped.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import pandas as pd
from romteb._hf_datasets import Dataset, DatasetDict

from romteb.data_prep._common import print_stats, push_to_hub


SOURCE_REPO = "upb-nlp/RoABSA"
TARGET_REPO = "alina0195/romteb-roabsa"
TEXT_SEP = " [sep] "
TEST_ANNOTATOR = "22"

PARQUET_URLS = {
    "train": (
        "https://huggingface.co/datasets/upb-nlp/RoABSA/resolve/"
        "refs%2Fconvert%2Fparquet/default/train/0000.parquet"
    ),
    "test": (
        "https://huggingface.co/datasets/upb-nlp/RoABSA/resolve/"
        "refs%2Fconvert%2Fparquet/default/test/0000.parquet"
    ),
}

POLARITY_MAP = {
    "negative": 0,
    "neg": 0,
    "neutral": 1,
    "neu": 1,
    "positive": 2,
    "pos": 2,
}

LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}

_PAIR_RE = re.compile(
    r"^(.+?)\s*-\s*(negative|neg|neutral|neu|positive|pos)$",
    re.IGNORECASE,
)


def _strip_wrapping_quotes(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1].strip()
    return text


def _normalize_aspects_polarities(raw) -> dict | list | str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.startswith("{") or text.startswith("["):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return text
        return text
    return None


def _aspect_entries(raw) -> list[str]:
    ap = _normalize_aspects_polarities(raw)
    if ap is None:
        return []
    if isinstance(ap, str):
        return [ap]
    if isinstance(ap, dict):
        choices = ap.get("choices") or []
        return [c for c in choices if isinstance(c, str) and c.strip()]
    if isinstance(ap, list):
        return [c for c in ap if isinstance(c, str) and c.strip()]
    return []


def _parse_pair(entry: str) -> tuple[str, str] | None:
    match = _PAIR_RE.match(_strip_wrapping_quotes(entry))
    if not match:
        return None
    aspect = _strip_wrapping_quotes(match.group(1))
    token = match.group(2).strip().lower()
    if token not in POLARITY_MAP or not aspect:
        return None
    return aspect, LABEL_NAMES[POLARITY_MAP[token]]


def _row_to_examples(item: dict) -> list[dict]:
    body = (item.get("body") or item.get("text") or "").strip()
    if not body:
        return []
    review_id = item.get("id")
    out = []
    for entry in _aspect_entries(item.get("aspects_polarities")):
        parsed = _parse_pair(entry)
        if parsed is None:
            continue
        aspect, label_name = parsed
        out.append(
            {
                "text": f"{body}{TEXT_SEP}{aspect}",
                "label": POLARITY_MAP[label_name],
                "label_name": label_name,
                "aspect": aspect,
                "id": "" if review_id is None else str(review_id),
            }
        )
    return out


def _review_text(example: dict) -> str:
    review, sep, _aspect = example["text"].rpartition(TEXT_SEP)
    if sep != TEXT_SEP or not review:
        raise SystemExit(f"Example is missing the review/aspect split: {example['text'][:80]!r}")
    return review


def _dedupe_source(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """One annotation per review. Test keeps annotator 22 only."""
    out = df.copy()
    out["body"] = out["body"].fillna("").astype(str).str.strip()
    out = out[out["body"].ne("")].copy()
    n_raw = len(df)
    if split_name == "test":
        annotator = out["annotator"].astype(str).str.strip()
        out = out[annotator.eq(TEST_ANNOTATOR)].copy()
        print(f"  {split_name}: kept annotator {TEST_ANNOTATOR} ({len(out):,} of {n_raw:,} rows)")
    else:
        print(f"  {split_name}: {n_raw:,} source rows")

    out["_aspect_key"] = out["aspects_polarities"].astype(str)
    n_before = len(out)
    out = out.drop_duplicates(subset=["body", "_aspect_key"])
    n_dup_rows = n_before - len(out)
    print(f"  {split_name}: removed {n_dup_rows:,} duplicate review rows -> {len(out):,}")
    repeated = out["body"].duplicated()
    if repeated.any():
        raise SystemExit(
            f"{split_name} still has {int(repeated.sum())} reviews with two different annotations"
        )
    return out.drop(columns=["_aspect_key"])


def _examples_for_frame(df: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for item in df.to_dict(orient="records"):
        entries = _aspect_entries(item.get("aspects_polarities"))
        examples = _row_to_examples(item)
        if len(examples) != len(entries):
            raise SystemExit("An aspect string could not be parsed")
        if entries and not examples:
            raise SystemExit("A review lost every aspect pair during parsing")
        rows.extend(examples)
    return rows


def _unique_pairs(examples: list[dict], split_name: str) -> list[dict]:
    """One row per (review, aspect). Drop pairs whose polarity disagrees with itself."""
    grouped: dict[str, list[dict]] = {}
    for example in examples:
        grouped.setdefault(example["text"], []).append(example)

    kept: list[dict] = []
    exact_extra = 0
    conflicts = 0
    for text, group in grouped.items():
        polarities = {example["label_name"] for example in group}
        if len(polarities) > 1:
            conflicts += 1
            continue
        exact_extra += len(group) - 1
        kept.append(group[0])
    print(
        f"  {split_name}: {len(examples):,} aspect rows -> {len(kept):,} "
        f"unique review-aspect pairs "
        f"(dropped {conflicts:,} conflicting pairs, {exact_extra:,} exact copies)"
    )
    if len(kept) != len({example["text"] for example in kept}):
        raise SystemExit(f"{split_name} still has duplicate review-aspect pairs")
    return kept


def _assert_disjoint(splits: dict[str, list[dict]]) -> None:
    reviews = {
        name: {_review_text(example) for example in rows}
        for name, rows in splits.items()
    }
    pairs = {
        name: {example["text"] for example in rows}
        for name, rows in splits.items()
    }
    shared_reviews = reviews["train"] & reviews["test"]
    shared_pairs = pairs["train"] & pairs["test"]
    print(f"  shared reviews between train and test: {len(shared_reviews):,}")
    print(f"  shared review-aspect pairs between train and test: {len(shared_pairs):,}")
    if shared_reviews or shared_pairs:
        raise SystemExit("Train and test share reviews or review-aspect pairs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    print(f"Loading {SOURCE_REPO} via parquet (aspect-level) ...")
    prepared: dict[str, list[dict]] = {}
    for split_name, url in PARQUET_URLS.items():
        print(f"  Downloading {split_name} from {url} ...")
        frame = _dedupe_source(pd.read_parquet(url), split_name)
        examples = _examples_for_frame(frame)
        prepared[split_name] = _unique_pairs(examples, split_name)
        print(
            f"    label distribution: "
            f"{dict(Counter(example['label_name'] for example in prepared[split_name]))}"
        )

    _assert_disjoint(prepared)

    out = DatasetDict(
        {
            split_name: Dataset.from_list(rows)
            for split_name, rows in prepared.items()
        }
    )
    print_stats("RoABSA (review [sep] aspect)", out, text_keys=["text"])

    if args.dry_run:
        return

    sha = push_to_hub(
        out,
        TARGET_REPO,
        commit_message=(
            "RoMTEB RoABSA aspect-level sentiment "
            "(review [sep] aspect; test is annotator 22, deduped)"
        ),
    )
    print(f"\nPin: revision = {sha!r}")


if __name__ == "__main__":
    main()
