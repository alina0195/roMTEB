"""REDv2 multi-label emotion classification.

Gold is the authors' agreed_labels vector: one bit per emotion, set when
at least two of three annotators marked it. The encoder stays frozen.
Each emotion is its own balanced logistic regression on the embedding
(one-vs-rest). The reported score is macro-F1 over the seven emotions.
"""

from __future__ import annotations

from pathlib import Path

from mteb import TaskMetadata
from mteb.abstasks import AbsTaskMultilabelClassification

from romteb.data_prep._common import read_revision
from romteb.eval_config import classification_shots, make_multilabel_probe


_HF_PATH = "alina0195/romteb-red-v2-multilabel"
_LOCAL_DIR = Path(__file__).resolve().parents[3] / "data" / "red_v2_multilabel"


class REDv2EmotionMultilabelClassification(AbsTaskMultilabelClassification):
    multilabel = True
    samples_per_label = classification_shots("REDv2EmotionMultilabelClassification")
    n_experiments = 1
    evaluator_model = make_multilabel_probe()
    metadata = TaskMetadata(
        name="REDv2EmotionMultilabelClassification",
        description=(
            "Romanian multi-label emotion classification on REDv2 tweets. "
            "The seven emotions are sadness, surprise, fear, anger, neutral, "
            "trust and joy. A label is positive only when at least two of "
            "the three annotators marked it (agreed_labels). The frozen "
            "encoder is not updated. A separate class-balanced logistic "
            "regression is trained for each emotion, and the main score is "
            "macro-F1. A tweet can carry more than one emotion; the score "
            "does not require the whole set to match."
        ),
        reference="https://github.com/Alegzandra/RED-Romanian-Emotion-Datasets/tree/main/REDv2",
        dataset={"path": _HF_PATH, "revision": read_revision(_HF_PATH)},
        type="Classification",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["ron-Latn"],
        main_score="f1",
        date=("2022-01-01", "2022-12-31"),
        domains=["Social", "Written"],
        task_subtypes=["Sentiment/Hate speech"],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=(
            "@inproceedings{redv2,\n"
            "  title={RED v2: Enhancing RED Dataset for Multi-Label Emotion Detection},\n"
            "  author={Ciobotaru, Alexandra and Constantinescu, Mihai V. and Dinu, Liviu P. and Dumitrescu, Stefan Daniel},\n"
            "  year={2022},\n"
            "  booktitle={Proceedings of LREC 2022}\n"
            "}"
        ),
    )

    def load_data(self, num_proc: int | None = None, **kwargs) -> None:
        # Local jsonl is the prepared agreed-label export. The Hub repo is
        # used once prep_red_v2.py has pinned a revision.
        if self.data_loaded:
            return
        files = {split: _LOCAL_DIR / f"{split}.jsonl" for split in ("train", "validation", "test")}
        pinned = read_revision(_HF_PATH, default="")
        if pinned or not all(path.is_file() for path in files.values()):
            super().load_data(num_proc=num_proc, **kwargs)
            return
        from datasets import load_dataset

        self.dataset = load_dataset(
            "json",
            data_files={split: str(path) for split, path in files.items()},
        )
        self.dataset_transform(num_proc=num_proc)
        self.data_loaded = True
