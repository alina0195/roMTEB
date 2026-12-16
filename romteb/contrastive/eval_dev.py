"""Reuse the audit evaluation protocols. Never scores the test split."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

try:
    from sentence_transformers.evaluation import SentenceEvaluator
except ImportError:  # host unit tests without the container

    class SentenceEvaluator:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            pass


ROOT = Path("/export/projects/nlp/users/alina_gheorghe/roMTEB")
AUDIT_SCRIPT = ROOT / "scripts/audit_contrastive_msmarco_eval.py"


def load_audit():
    spec = importlib.util.spec_from_file_location("audit_contrastive_msmarco_eval", AUDIT_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {AUDIT_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def protocol_settings(audit=None) -> dict:
    audit = audit or load_audit()
    cached_rows = audit.load_rows(audit.EVAL1000)
    full_eval_rows = audit.load_rows(audit.LOCAL_DIVIDED / "eval")
    cached_ir = audit.ir_from_rows(cached_rows)
    full_ir = audit.ir_from_rows(full_eval_rows)
    return {
        "A": audit.setting_pooled(cached_ir),
        "B": audit.setting_pooled(full_ir),
        "C": audit.setting_per_query(full_ir),
        "C_cached": audit.setting_per_query(cached_ir),
        "_cached_rows": cached_rows,
        "_audit": audit,
    }


class ProtocolEvaluator(SentenceEvaluator):
    """Sentence-Transformers-compatible evaluator for protocol A/B/C."""

    def __init__(self, settings: dict, name: str, encode_batch: int = 32):
        super().__init__()
        self.settings = settings
        self.name = name
        self.encode_batch = encode_batch
        self.audit = load_audit()
        self.primary_metric = f"{name}_ndcg@10"
        self.greater_is_better = True

    def __call__(self, model, output_path=None, epoch=-1, steps=-1, **kwargs):
        model.eval()
        summary, per_query = self.audit.evaluate_dense(
            model, self.settings, encode_batch=self.encode_batch
        )
        prefix = f"{self.name}_"
        scores = {prefix + key: float(summary[key]) for key in self.audit.METRIC_KEYS}
        scores[prefix + "n_queries"] = float(summary["n_queries"])
        scores[prefix + "n_corpus_docs"] = float(summary["n_corpus_docs"])
        if output_path:
            dest = Path(output_path)
            dest.mkdir(parents=True, exist_ok=True)
            tag = ""
            if epoch is not None and epoch != -1:
                tag += f"-ep{epoch}"
            if steps is not None and steps != -1:
                tag += f"-s{steps}"
            self.audit.save_per_query(dest / f"{self.name}{tag}_per_query.jsonl", per_query)
            (dest / f"{self.name}{tag}_summary.json").write_text(
                json.dumps(summary, indent=2, default=str) + "\n"
            )
        return scores


class MultiEvaluator(SentenceEvaluator):
    """Merge protocol evaluators.

    Must subclass ``SentenceEvaluator``. SentenceTransformerTrainer wraps any
    other object in ``SequentialEvaluator(obj)``, which then tries to iterate
    the object as if it were a list of evaluators.
    """

    def __init__(self, evaluators: list):
        super().__init__()
        self.evaluators = list(evaluators)
        first = self.evaluators[0]
        self.primary_metric = getattr(first, "primary_metric", None)
        self.greater_is_better = True

    def __iter__(self):
        return iter(self.evaluators)

    def __len__(self) -> int:
        return len(self.evaluators)

    def __call__(self, model, output_path=None, epoch=-1, steps=-1, **kwargs):
        scores = {}
        model.eval()
        for evaluator in self.evaluators:
            scores.update(evaluator(model, output_path=output_path, epoch=epoch, steps=steps))
        return scores
