"""Query-centric BM25-negative pools and epoch-wise rotation.

The original 200,000 training queries are recovered from
``tmp/msmarco_contrastive_unique200000_seed42/train`` (fingerprint
``fe498d90...``). For each query the official train split contributes every
distinct translated BM25 negative, minus every known positive. The positive
used in the original run is kept as the training positive.

Overnight v2 modes:

  static_first   original (or NFC-corrected) negative every epoch
  random_rotate  original negative in epoch 0; later epochs walk a
                 query-seeded shuffle of the remaining pool without
                 replacement, wrapping only after exhaustion

Identity for gold/negative collisions is NFC(strip(text)). Stored strings
keep original Romanian casing and diacritics. Schedules are precomputed
so ``__getitem__`` has no RNG.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path("/export/projects/nlp/users/alina_gheorghe/roMTEB")
TRAIN200K = ROOT / "tmp/msmarco_contrastive_unique200000_seed42/train"
LOCAL_TRAIN = Path(
    "/export/projects/nlp/users/alina_gheorghe/datasets/mmarco_data/msmarco_ro_divided/train"
)
POOL_DIR = ROOT / "tmp/msmarco_contrastive_negpools_seed42"
EXPECTED_TRAIN_FP = "fe498d90413b4f0ebc45508fa54660703097cc66e68d111fc24a6a5df0e2df4d"
MODES = ("static", "static_first", "random_rotate", "rotate")
STATIC_MODES = ("static", "static_first")
ROTATE_MODES = ("random_rotate", "rotate")


def strip_text(raw) -> str:
    return raw.strip() if isinstance(raw, str) else ""


def identity_key(raw) -> str:
    """NFC + surrounding whitespace. Preserves casing and diacritics."""
    return unicodedata.normalize("NFC", strip_text(raw))


def stable_query_id(index: int, anchor: str) -> str:
    digest = hashlib.sha1(identity_key(anchor).encode("utf-8")).hexdigest()[:16]
    return f"q{index:06d}-{digest}"


def query_rng(seed: int, qid: str) -> random.Random:
    payload = f"{int(seed)}:{qid}".encode("utf-8")
    hashed = hashlib.sha256(payload).digest()
    return random.Random(int.from_bytes(hashed[:8], "little"))


def fingerprint_triplets(rows: Iterable[tuple[str, str, str]]) -> str:
    digest = hashlib.sha256()
    for anchor, positive, negative in rows:
        digest.update((anchor + "\n" + positive + "\n" + negative + "\n").encode())
    return digest.hexdigest()


def iter_arrow_rows(path: Path):
    import pyarrow as pa

    files = sorted(Path(path).glob("data-*.arrow"))
    if not files:
        raise FileNotFoundError(f"no arrow shards in {path}")
    for shard in files:
        with pa.memory_map(str(shard), "r") as source:
            reader = pa.ipc.open_stream(source)
            for batch in reader:
                anchors = batch.column("anchor").to_pylist()
                positives = batch.column("positive").to_pylist()
                negatives = batch.column("negative").to_pylist()
                for anchor, positive, negative in zip(anchors, positives, negatives):
                    yield strip_text(anchor), strip_text(positive), strip_text(negative)


def load_original_queries(path: Path = TRAIN200K) -> list[dict[str, str]]:
    rows = []
    for anchor, positive, negative in iter_arrow_rows(path):
        rows.append(
            {
                "anchor": anchor,
                "positive": positive,
                "original_negative": negative,
            }
        )
    digest = fingerprint_triplets(
        (row["anchor"], row["positive"], row["original_negative"]) for row in rows
    )
    if path == TRAIN200K and digest != EXPECTED_TRAIN_FP:
        raise RuntimeError(
            f"training-query fingerprint {digest} != {EXPECTED_TRAIN_FP}. "
            "Refusing to build pools on a different 200k draw."
        )
    return rows


@dataclass
class QueryPool:
    anchor: str
    positive: str
    original_negative: str
    gold_positives: set[str] = field(default_factory=set)
    _seen_neg: set[str] = field(default_factory=set)
    first_seen: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.gold_positives.add(self.positive)

    def add_positive(self, text: str) -> None:
        key = identity_key(text)
        if key:
            self.gold_positives.add(strip_text(text))

    def add_negative(self, text: str) -> None:
        key = identity_key(text)
        if not key or key in self._seen_neg:
            return
        self._seen_neg.add(key)
        self.first_seen.append(strip_text(text))

    def finalize(self) -> dict:
        rec = finalize_pool(
            anchor=self.anchor,
            positive=self.positive,
            original_negative=self.original_negative,
            gold_positives=self.gold_positives,
            first_seen=self.first_seen,
        )
        self.first_seen.clear()
        self._seen_neg.clear()
        self.gold_positives.clear()
        return rec


def finalize_pool(
    *,
    anchor: str,
    positive: str,
    original_negative: str,
    gold_positives: Iterable[str],
    first_seen: Sequence[str],
) -> dict:
    """Drop known positives; put the original negative first when it survives.

    Collision tests use NFC identity. Stored strings keep original form.
    """
    gold_keys = {identity_key(x) for x in gold_positives if identity_key(x)}
    gold_keys.add(identity_key(positive))
    ordered: list[str] = []
    seen: set[str] = set()
    original = strip_text(original_negative)
    original_key = identity_key(original)
    removed = 0
    conflict = original_key in gold_keys if original_key else False
    if original_key and original_key not in gold_keys:
        ordered.append(original)
        seen.add(original_key)
    elif original_key and original_key in gold_keys:
        removed += 1
    for text in first_seen:
        item = strip_text(text)
        key = identity_key(item)
        if not key or key in seen:
            continue
        if key in gold_keys:
            removed += 1
            continue
        ordered.append(item)
        seen.add(key)
    if not ordered:
        if original:
            ordered = [original]
        else:
            raise ValueError(f"empty negative pool for query {anchor!r}")
    baseline = ordered[0]
    return {
        "anchor": strip_text(anchor),
        "positive": strip_text(positive),
        "original_negative": original,
        "pool": ordered,
        "n_gold_positives": len(gold_keys),
        "n_negatives_dropped_as_positive": removed,
        "n_pool": len(ordered),
        "original_in_pool": original_key in seen,
        "original_is_first": bool(ordered) and identity_key(ordered[0]) == original_key,
        "original_conflicted_with_positive": conflict,
        "baseline_negative": baseline,
    }


def build_query_pool(
    original: dict[str, str],
    train_rows: Iterable[tuple[str, str, str]],
) -> dict:
    rec = QueryPool(
        anchor=original["anchor"],
        positive=original["positive"],
        original_negative=original["original_negative"],
    )
    for anchor, positive, negative in train_rows:
        if anchor != rec.anchor:
            continue
        rec.add_positive(positive)
        rec.add_negative(negative)
    return rec.finalize()


def canonicalize_record(record: dict, index: int) -> dict:
    """NFC-dedupe an already-built pool. Do not reinsert a dropped original."""
    positive = strip_text(record["positive"])
    original = strip_text(record["original_negative"])
    pos_key = identity_key(positive)
    orig_key = identity_key(original)
    ordered: list[str] = []
    seen: set[str] = set()
    removed = int(record.get("n_negatives_dropped_as_positive") or 0)
    extra = 0
    for text in record.get("pool") or []:
        item = strip_text(text)
        key = identity_key(item)
        if not key or key in seen:
            continue
        if key == pos_key:
            extra += 1
            continue
        ordered.append(item)
        seen.add(key)
    if not ordered:
        if original and orig_key != pos_key:
            ordered = [original]
        else:
            raise ValueError(f"empty negative pool for query {record.get('anchor')!r}")
    return {
        "anchor": strip_text(record["anchor"]),
        "positive": positive,
        "original_negative": original,
        "pool": ordered,
        "n_gold_positives": int(record.get("n_gold_positives") or 1),
        "n_negatives_dropped_as_positive": removed + extra,
        "n_pool": len(ordered),
        "original_in_pool": orig_key in seen,
        "original_is_first": identity_key(ordered[0]) == orig_key,
        "original_conflicted_with_positive": orig_key == pos_key or orig_key not in seen,
        "baseline_negative": ordered[0],
        "qid": record.get("qid") or stable_query_id(index, record["anchor"]),
    }


def build_schedule(
    pool: Sequence[str],
    *,
    original_negative: str,
    mode: str,
    seed: int,
    qid: str,
) -> list[str]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected {MODES}")
    if not pool:
        raise ValueError(f"empty pool for {qid}")
    orig_key = identity_key(original_negative)
    baseline = next((item for item in pool if identity_key(item) == orig_key), pool[0])
    if mode in STATIC_MODES:
        return [baseline]
    rest = [item for item in pool if identity_key(item) != identity_key(baseline)]
    query_rng(seed, qid).shuffle(rest)
    return [baseline, *rest] if rest else [baseline]


def select_negative(pool: Sequence[str], epoch: int, mode: str = "static_first", **kwargs) -> str:
    """Backward-compatible selector. Prefer a precomputed schedule in training."""
    if epoch < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")
    original = kwargs.get("original_negative", pool[0] if pool else "")
    qid = kwargs.get("qid", "q")
    seed = int(kwargs.get("seed", 42))
    schedule = kwargs.get("schedule") or build_schedule(
        pool, original_negative=original, mode=mode, seed=seed, qid=qid
    )
    return schedule[epoch % len(schedule)]


def permute_pool(pool: Sequence[str], seed: int, index: int, qid: str | None = None) -> list[str]:
    ordered = list(pool)
    rng = query_rng(seed, qid or f"idx-{index}")
    rng.shuffle(ordered)
    return ordered


def materialize_triplets(
    records: Sequence[dict],
    *,
    mode: str,
    epoch: int,
    seed: int = 42,
) -> list[dict[str, str]]:
    rows = []
    for i, record in enumerate(records):
        qid = record.get("qid") or stable_query_id(i, record["anchor"])
        schedule = record.get("_schedule") or build_schedule(
            record["pool"],
            original_negative=record.get("baseline_negative") or record["original_negative"],
            mode=mode,
            seed=seed,
            qid=qid,
        )
        rows.append(
            {
                "qid": qid,
                "anchor": record["anchor"],
                "positive": record["positive"],
                "negative": schedule[epoch % len(schedule)],
            }
        )
    return rows


def hash_triplets(rows: Sequence[dict]) -> str:
    return fingerprint_triplets((row["anchor"], row["positive"], row["negative"]) for row in rows)


def rotation_report(records: Sequence[dict], *, mode: str, seed: int, n_epochs: int = 2) -> dict:
    epoch0 = materialize_triplets(records, mode=mode, epoch=0, seed=seed)
    changed = 0
    singleton = 0
    for i, record in enumerate(records):
        qid = record.get("qid") or stable_query_id(i, record["anchor"])
        schedule = build_schedule(
            record["pool"],
            original_negative=record.get("baseline_negative") or record["original_negative"],
            mode=mode,
            seed=seed,
            qid=qid,
        )
        if len(schedule) == 1:
            singleton += 1
        if n_epochs > 1 and schedule[1 % len(schedule)] != schedule[0]:
            changed += 1
    n = len(records)
    return {
        "n_queries": n,
        "mode": mode,
        "epoch0_hash": hash_triplets(epoch0),
        "queries_pool_eq_1": singleton,
        "queries_new_negative_epoch1": changed,
        "pct_new_negative_epoch1": round(100.0 * changed / n, 4) if n else 0.0,
    }


class EpochHandle:
    """Picklable mutable epoch. A one-element list so workers see in-process copies
    after respawn; the trainer writes it before each epoch when persistent_workers
    is false."""

    def __init__(self, epoch: int = 0) -> None:
        self._box = [int(epoch)]

    def set(self, epoch: int) -> None:
        self._box[0] = int(epoch)

    def get(self) -> int:
        return int(self._box[0])


class RotatingTripletDataset:
    """Map-style dataset that yields (anchor, positive, negative) for MNRL.

    ``column_names`` is what SentenceTransformerTrainer / NO_DUPLICATES expect.
    String-key access (``dataset["anchor"]``) returns the full column so the
    NO_DUPLICATES sampler can uniqueness-check without walking every row.

    Call :meth:`set_epoch` at the beginning of every trainer epoch, and keep
    ``dataloader_persistent_workers=False`` so workers respawn and pickle the
    updated epoch.
    """

    column_names = ["anchor", "positive", "negative"]

    def __init__(
        self,
        records: Sequence[dict],
        *,
        mode: str = "static_first",
        seed: int = 42,
        epoch: int = 0,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.seed = int(seed)
        self.epoch_handle = EpochHandle(epoch)
        self.qids = []
        self.anchors = []
        self.positives = []
        self.pools = []
        self.schedules = []
        for i, row in enumerate(records):
            qid = row.get("qid") or stable_query_id(i, row["anchor"])
            pool = list(row["pool"])
            if not pool:
                raise ValueError(f"empty pool at index {i}")
            schedule = build_schedule(
                pool,
                original_negative=row.get("baseline_negative") or row["original_negative"],
                mode=mode,
                seed=seed,
                qid=qid,
            )
            self.qids.append(qid)
            self.anchors.append(row["anchor"])
            self.positives.append(row["positive"])
            self.pools.append(pool)
            self.schedules.append(schedule)
        if not self.anchors:
            raise ValueError("no training records")

    def set_epoch(self, epoch: int) -> None:
        self.epoch_handle.set(int(epoch))

    def __len__(self) -> int:
        return len(self.anchors)

    @property
    def num_rows(self) -> int:
        return len(self.anchors)

    @property
    def features(self) -> dict[str, str]:
        return {name: "string" for name in self.column_names}

    def _row(self, index: int) -> dict[str, str]:
        epoch = self.epoch_handle.get()
        schedule = self.schedules[index]
        return {
            "anchor": self.anchors[index],
            "positive": self.positives[index],
            "negative": schedule[epoch % len(schedule)],
        }

    def __getitem__(self, index):
        if isinstance(index, str):
            if index == "anchor":
                return list(self.anchors)
            if index == "positive":
                return list(self.positives)
            if index == "negative":
                epoch = self.epoch_handle.get()
                return [sched[epoch % len(sched)] for sched in self.schedules]
            raise KeyError(index)
        if isinstance(index, slice):
            return [self._row(i) for i in range(*index.indices(len(self)))]
        return self._row(int(index))

    def __getitems__(self, indices: Sequence[int]) -> list[dict[str, str]]:
        return [self._row(int(i)) for i in indices]

    def unique_anchors_in_batch(self, indices: Sequence[int]) -> bool:
        seen = [self.anchors[i] for i in indices]
        return len(seen) == len(set(seen))

    def to_hf_dataset(self, epoch: int | None = None):
        """Materialized HuggingFace view of the triplets actually seen at ``epoch``."""
        from datasets import Dataset

        if epoch is None:
            epoch = self.epoch_handle.get()
        negatives = [sched[epoch % len(sched)] for sched in self.schedules]
        return Dataset.from_dict(
            {
                "anchor": list(self.anchors),
                "positive": list(self.positives),
                "negative": negatives,
            }
        )

    def coverage(self, n_epochs: int) -> dict:
        used = []
        for pool in self.pools:
            n = min(n_epochs, len(pool))
            used.append(n / len(pool))
        return {
            "n_queries": len(self.pools),
            "n_epochs": n_epochs,
            "mean_pool": sum(len(p) for p in self.pools) / len(self.pools),
            "min_pool": min(len(p) for p in self.pools),
            "max_pool": max(len(p) for p in self.pools),
            "mean_fraction_used": sum(used) / len(used),
            "queries_fully_covered": sum(
                1 for pool in self.pools if n_epochs >= len(pool)
            ),
            "queries_wrapping": sum(1 for pool in self.pools if n_epochs > len(pool)),
        }


def make_materialize_callback(dataset: RotatingTripletDataset, output_dir: Path):
    """Rebuild a HuggingFace Dataset of the actual epoch triplets.

    NO_DUPLICATES then inspects the same (anchor, positive, negative) rows
    the model will see. ``persistent_workers`` must stay false.
    """
    from transformers import TrainerCallback

    output_dir = Path(output_dir)

    class MaterializeEpochCallback(TrainerCallback):
        def __init__(self):
            self.trainer = None

        def _swap(self, epoch: int, rebuild: bool) -> None:
            dataset.set_epoch(epoch)
            materialized = dataset.to_hf_dataset(epoch)
            path = output_dir / f"triplets_epoch{epoch}.hash"
            digest = hash_triplets(
                [
                    {
                        "anchor": materialized["anchor"][i],
                        "positive": materialized["positive"][i],
                        "negative": materialized["negative"][i],
                    }
                    for i in range(len(materialized))
                ]
            )
            path.write_text(digest + "\n")
            logging.info(
                "materialized epoch=%d mode=%s n=%d hash=%s",
                epoch,
                dataset.mode,
                len(materialized),
                digest,
            )
            if self.trainer is None:
                return
            self.trainer.train_dataset = materialized
            if rebuild:
                self.trainer._train_dataloader = self.trainer.get_train_dataloader()

        def on_train_begin(self, args, state, control, **kwargs):
            self._swap(int(getattr(state, "epoch", 0) or 0), rebuild=False)

        def on_epoch_begin(self, args, state, control, **kwargs):
            epoch = int(state.epoch)
            self._swap(epoch, rebuild=state.global_step > 0)

        def on_epoch_end(self, args, state, control, **kwargs):
            epoch = int(state.epoch)
            dest = Path(args.output_dir) / f"checkpoint-epoch-{epoch}"
            if self.trainer is not None:
                self.trainer.save_model(str(dest))
                logging.info("saved epoch checkpoint %s", dest)

    return MaterializeEpochCallback()


def make_set_epoch_callback(dataset: RotatingTripletDataset):
    """HuggingFace callback. ``persistent_workers`` must stay false."""
    from transformers import TrainerCallback

    class SetEpochCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            epoch = int(getattr(state, "epoch", 0) or 0)
            dataset.set_epoch(epoch)
            logging.info("negative-rotation epoch=%d mode=%s", epoch, dataset.mode)

        def on_epoch_begin(self, args, state, control, **kwargs):
            epoch = int(state.epoch)
            dataset.set_epoch(epoch)
            logging.info("negative-rotation epoch=%d mode=%s", epoch, dataset.mode)

        def on_train_end(self, args, state, control, **kwargs):
            logging.info(
                "negative-rotation finished epoch=%s mode=%s",
                getattr(state, "epoch", None),
                dataset.mode,
            )

    return SetEpochCallback()


class SetEpochCallback:
    """Duck-typed callback used in tests; the trainer uses :func:`make_set_epoch_callback`."""

    def __init__(self, dataset: RotatingTripletDataset) -> None:
        self.dataset = dataset

    def on_train_begin(self, args, state, control, **kwargs):
        epoch = int(getattr(state, "epoch", 0) or 0)
        self.dataset.set_epoch(epoch)

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.dataset.set_epoch(int(state.epoch))


def pool_stats(records: Sequence[dict]) -> dict:
    sizes = [int(row["n_pool"]) for row in records]
    dropped = [int(row["n_negatives_dropped_as_positive"]) for row in records]
    golds = [int(row["n_gold_positives"]) for row in records]
    original_first = sum(1 for row in records if row.get("original_is_first"))
    original_in = sum(1 for row in records if row.get("original_in_pool"))
    sizes_sorted = sorted(sizes)
    n = len(sizes_sorted)

    def pct(q: float) -> int:
        return sizes_sorted[min(n - 1, int(q * (n - 1)))]

    return {
        "n_queries": n,
        "pool_min": sizes_sorted[0],
        "pool_p50": pct(0.5),
        "pool_mean": round(sum(sizes) / n, 4),
        "pool_p90": pct(0.9),
        "pool_p99": pct(0.99),
        "pool_max": sizes_sorted[-1],
        "mean_gold_positives": round(sum(golds) / n, 4),
        "mean_dropped_as_positive": round(sum(dropped) / n, 4),
        "queries_original_in_pool": original_in,
        "queries_original_is_first": original_first,
        "queries_pool_eq_1": sum(1 for x in sizes if x == 1),
        "total_unique_negatives": sum(sizes),
    }


def write_meta(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def coverage_from_sizes(sizes: Sequence[int], n_epochs: int) -> dict:
    used = [min(n_epochs, n) / n for n in sizes]
    return {
        "n_queries": len(sizes),
        "n_epochs": n_epochs,
        "mean_pool": round(sum(sizes) / len(sizes), 4),
        "mean_fraction_used": round(sum(used) / len(used), 4),
        "queries_fully_covered": sum(1 for n in sizes if n_epochs >= n),
        "queries_wrapping": sum(1 for n in sizes if n_epochs > n),
        "unique_negatives_seen": int(sum(min(n_epochs, n) for n in sizes)),
        "steps_at_batch_64": n_epochs * (len(sizes) // 64),
        "relative_to_original_2ep": round(n_epochs / 2.0, 3),
    }


def coverage_table(stats: dict, epoch_grid: Sequence[int] = (1, 2, 4, 8, 16, 32)) -> list[dict]:
    """Approximate coverage from mean pool size. Prefer :func:`coverage_from_sizes`."""
    mean_pool = float(stats["pool_mean"])
    rows = []
    for n_epochs in epoch_grid:
        approx = min(1.0, n_epochs / max(mean_pool, 1.0))
        rows.append(
            {
                "epochs": n_epochs,
                "approx_mean_fraction_used": round(approx, 4),
                "steps_at_batch_64": n_epochs * (stats["n_queries"] // 64),
                "relative_to_original_2ep": round(n_epochs / 2.0, 3),
            }
        )
    return rows


POOL_COLUMNS = [
    "anchor",
    "positive",
    "original_negative",
    "pool",
    "n_gold_positives",
    "n_negatives_dropped_as_positive",
    "n_pool",
    "original_in_pool",
    "original_is_first",
]


def load_pool_records(path: Path) -> list[dict]:
    path = Path(path)
    parquet = path / "pools.parquet" if path.is_dir() else path
    if parquet.is_file():
        import pyarrow.parquet as pq

        table = pq.read_table(parquet)
        columns = {name: table.column(name).to_pylist() for name in table.column_names}
    elif path.is_dir() and (path / "dataset_info.json").is_file():
        from datasets import load_from_disk

        dataset = load_from_disk(str(path))
        columns = {name: dataset[name] for name in dataset.column_names}
    else:
        raise FileNotFoundError(f"no pools at {path}")
    n = len(next(iter(columns.values())))
    return [
        canonicalize_record({name: columns[name][i] for name in columns}, i)
        for i in range(n)
    ]


def records_to_arrow(records: Sequence[dict]):
    import pyarrow as pa

    payload = {name: [row[name] for row in records] for name in POOL_COLUMNS}
    arrays = {
        "anchor": pa.array(payload["anchor"], type=pa.string()),
        "positive": pa.array(payload["positive"], type=pa.string()),
        "original_negative": pa.array(payload["original_negative"], type=pa.string()),
        "pool": pa.array(payload["pool"], type=pa.list_(pa.string())),
        "n_gold_positives": pa.array(payload["n_gold_positives"], type=pa.int32()),
        "n_negatives_dropped_as_positive": pa.array(
            payload["n_negatives_dropped_as_positive"], type=pa.int32()
        ),
        "n_pool": pa.array(payload["n_pool"], type=pa.int32()),
        "original_in_pool": pa.array(payload["original_in_pool"], type=pa.bool_()),
        "original_is_first": pa.array(payload["original_is_first"], type=pa.bool_()),
    }
    return pa.table(arrays)
