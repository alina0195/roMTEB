# Remote vs local RoMTEB: git, Hub repos, and how each task is scored

Working copy of this note lives on branch `local/prep-and-eval-updates`.
Git remote is `git@github.com:alina0195/roMTEB.git`.

| Ref | Commit | What it is |
|---|---|---|
| `origin/main` (GitHub `main` before the BM25 cherry-pick) | `9e0a393` | Last published merge (PR #1). |
| local `main` after BM25 | `1fa45d5` | `9e0a393` + cherry-picked BM25 loader fix. |
| `local/prep-and-eval-updates` | `3606657` | Uncommitted lab work snapshot `b058563` + same BM25 fix. |
| `origin/chore/taxonomy-audit-finetune-docs` extra commit | `a7793d2` | BM25-RO loader for newer mteb `BM25Search` (now applied). |
| `origin/fix/remove-k-shot` | `af70ac6` | Older full-train + weighted LR sketch. **Do not merge.** `main` already has the full-train protocol plus a k8 sidecar. |

**Proposal for dataset prep:** keep the local REDv2 / RoABSA / RoNLI pipelines.
They match the protocol notes on `main` more closely than the older prep still on `origin/main`.

**Proposal for evaluation extras** (pooling, context window, ModernBERT prediction trunk): treat as an explicit protocol decision, not mixed blindly with dataset-prep merges.

---

## 1. Git: what differed

`origin/main` had **no extra commit** beyond `9e0a393`. The missing remote commit was `a7793d2` (BM25), not a new `main` commit.

### BM25 loader (`a7793d2`) — now on local `main` and `local/prep-and-eval-updates`

Older `load_bm25_ro` monkey-patched `_encode`. Newer mteb dropped that hook and tokenises inside `index()`. Symptom: `AttributeError: 'BM25Search' object has no attribute '_encode'`.

The fix folds Romanian diacritics at two entry points:

- wrap `index()` so corpus `title`/`text` are folded before indexing
- wrap the lazily built tokenizer `transform` so queries are folded too (`_ro_folding_installed` avoids double wrapping)

Log line: `diacritics folded on corpus + queries`.

### Dataset processing: `origin/main` vs local branch

**REDv2 — methods differ.**  
Remote/`main` projects multi-label tweets to a **single dominant emotion** (`argmax` of `sum_labels`, drop ties) as `REDv2EmotionClassification` on `alina0195/romteb-red-v2-emotion`.  
Local uses the authors’ **`agreed_labels`** (bit = 1 if ≥2 of 3 annotators), keeps multi-label rows, Hub pin `alina0195/romteb-red-v2-multilabel` (`93600b49…`), task `REDv2EmotionMultilabelClassification`. Old single-label task is marked retired (`RETIRED_TASKS`).

**RoABSA — methods differ.**  
`main`: text is `Entitate: {aspect}\\n{review}`; weaker dedupe. Pin `0832feb4…`.  
Local: `{review} [sep] {aspect}`; test **annotator 22 only**; drop duplicate reviews and conflicting (review, aspect) polarities; fail if train/test leak; pin `fc8a5e54…`. Reported size in README: train 7,868 / test 1,693 aspect rows. Neutral is the minority class (224 / 7,868 train).

**RoNLI — methods differ.**  
`main` prep still merges validation into test and writes `alina0195/romteb-ronli`.  
Local keeps **original splits** (train 55,102 / validation 3,059 / test 3,000), 4 classes, Hub `alina0195/romteb-ronli-updated` (`ba9c6aec…`), deprecates the old repo.

### Evaluation extras on the local branch only

Classification probe on both sides is already full-train, `n_experiments=1`, class-weighted logistic regression, plus an 8-shot sidecar.

Local additions:

- Multi-label probe: `MultiOutputClassifier` of balanced LRs; primary metric **macro-F1** for REDv2.
- `--pooling {default,mean,cls}` and `--max_seq_length`; default max length is the model’s context window (no 512 cap).
- For raw ModernBERT (not a Sentence-Transformers checkpoint): pool **prediction trunk** (`head.dense` + activation + LayerNorm), not raw `last_hidden_state`. Previous loader kept as `run_benchmark.before_prediction_trunk.py`.
- `--skip_tasks`, Deberta `eager` attention, lab model prompt stubs.

---

## 2. How embeddings are evaluated (shared protocol)

The **encoder is frozen** on the official path. Nothing in the default `romteb-eval` run updates encoder weights.

| Family | Encoder | What is trained | Train budget | Eval split | Primary score |
|---|---|---|---|---|---|
| Classification (single-label) | Frozen | Logistic regression on embeddings (`class_weight="balanced"`, `max_iter=1000`) | **All train rows** (`samples_per_label = 10**9`, `n_experiments = 1`) | `test` | Accuracy; **macro-F1 also printed** for `RoABSAClassification` and `RoNLIClassification` |
| Classification (REDv2 local) | Frozen | One balanced LR **per emotion** (`MultiOutputClassifier`) | All train rows that have at least one agreed label | `test` | **macro-F1** (`TASK_PRIMARY_METRIC`) |
| PairClassification | Frozen | **Nothing** | n/a | `test` | Cosine **average precision** (`max_ap`: best of MTEB similarity functions, typically cosine) |
| STS | Frozen | **Nothing** | n/a | `test` | Spearman of cosine vs gold [0, 5] (`cosine_spearman`) |
| Open retrieval | Frozen | **Nothing** | n/a | `test` | nDCG@10 |
| MCQ QA (JuRo, WWTBM, GRILE, RoMedQA) | Frozen | **Nothing** | n/a | `test` | accuracy@1 (Recall@1) except RoMedQA **MAP@1000** |
| Reranking (Wikipedia) | Frozen | **Nothing** | n/a | `test` | MAP@1000 |
| Bitext mining | Frozen | **Nothing** | n/a | `test` | F1; **excluded from Overall** |

### Classification details

- Probe is a **new** `LogisticRegression` instance per task (`make_probe()`).
- MTEB `_undersample_data` keeps a class while `count < samples_per_label`. `FULL_TRAIN = 10**9` is larger than any class, so **every train example is used**.
- Optional per-class cap: `FULL_TRAIN_CAPS` (empty by default; RoNLI 5000 is commented).
- Official eval is **one draw**. Ten identical full-train fits would be wasted.
- **k8 sidecar** (unless `--skip_k8`): 8 shots per class × 10 draws, MTEB default probe `LogisticRegression(max_iter=100)`, **unweighted**. Written beside the full-train JSON. **Skipped for multilabel REDv2.**
- Learning-curve override: `ROMTEB_K_SHOT=<int>` forces k-shot + 10 draws + default MTEB probe for every classification task.
- Fine-tuning the encoder on labelled classification train is **out of protocol**. Lab scripts (`scripts/train_cls_phase3.py`, etc.) are experiments, not the leaderboard.

### Pair classification details (`RoNLIPairClassification`)

- Embed `sentence1` and `sentence2` separately.
- Score the pair by cosine (and MTEB’s other sims); report **`max_ap`**.
- Binary XNLI-style: keep **Entailment vs Contrastive** only (`labels` 1 / 0). Drop Consequence and Unrelated.
- **No logistic regression.**

### STS details (`RoSTS`)

- Cosine similarity of the two frozen sentence vectors vs gold similarity in [0, 5]; Spearman.
- Optional `_ft` row via `scripts/finetune_encoder.py sts` is a **separate** leaderboard row, never averaged with frozen.

### Open retrieval

- BEIR layout: corpus / queries / qrels.
- Encode queries and documents; rank the **full corpus**; nDCG@10.
- Lexical baseline: `romteb/bm25s-ro` (Romanian stemmer, stopwords, diacritic fold).

### QA / MCQ (exam option ranking, not open IR)

These are structurally **reranking**: `top_ranked[qid]` = that question’s options only (3–5 docs). The encoder never searches a large bank.

| Task | Pool k | Golds | Primary | Random baseline (eval_config) | Overall? |
|---|---:|---|---|---|---|
| `JuRoLegalExamRetrieval` | 3 | some questions have 2 golds | accuracy@1 | acc 0.381 / MAP 0.639 | **Excluded** (`OVERALL_EXCLUDE_TASKS`) — models sit on random |
| `WWTBMRoQARetrieval` | 4 | single gold | accuracy@1 | acc 0.249 / MAP 0.520 | Included |
| `GrileGrammarRetrieval` | 4 | single gold | accuracy@1 | acc 0.260 / MAP 0.531 | Included |
| `RoMedQAv2Retrieval` | 5 | 1–5 golds (mean ~1.7) | **MAP@1000** | acc 0.342 / MAP 0.553 | Included |

Full-option-bank MCQ retrieval v1 variants were **removed** (duplicate surface forms / collapse). Do not bring them back.

`XQuADRetrieval` stays in per-task tables but is **demoted** (`SATURATED_TASKS`): BM25 already ≥ 0.85 nDCG@10.

### Aggregation (not a task metric)

- Never mix metrics inside one mean.
- Two tasks from the same source (MASSIVE intent+scenario; RoNLI cls+pair; Wikipedia retrieval+reranking) share `TASK_DATASET` so domain means do not double-count.
- Bitext is a separate table, not in Overall.
- Official Overall = Borda over categories, then mean of category ranks.

---

## 3. Task-by-task: how it is solved, Hub pin, what to delete

Pins are from `romteb/tasks/_revisions.json` on `local/prep-and-eval-updates`. Reused MTEB tasks are not re-uploaded; they load upstream `mteb/*` datasets.

### Classification (custom)

| Task | How it is solved | Train used | Hub **keep** | Deprecated / old |
|---|---|---|---|---|
| `RoABSAClassification` | Frozen embed `{review} [sep] {aspect}` → 3-way polarity LR | Full train aspect rows (~7,868) | [`alina0195/romteb-roabsa`](https://huggingface.co/datasets/alina0195/romteb-roabsa) @ `fc8a5e542a9dfe9941ec89e69b5f7320badbbf67` | Same repo old pin `0832feb4…` (Entitate: prefix). Extra Hub copy [`alina0195/roabsa`](https://huggingface.co/datasets/alina0195/roabsa) is unused by code — **candidate delete**. |
| `RoOffenseClassification` | Frozen comment embed → 5-class LR | Full train | [`alina0195/romteb-ro-offense`](https://huggingface.co/datasets/alina0195/romteb-ro-offense) @ `7ff082c5…` | — |
| `HateSpeechROClassification` | Frozen → binary/hate LR | Full train | [`alina0195/romteb-hatespeech-ro`](https://huggingface.co/datasets/alina0195/romteb-hatespeech-ro) @ `98ff6916…` | — |
| `REDv2EmotionMultilabelClassification` | Frozen tweet embed → 7 independent balanced LRs on **agreed** emotions; tweet may have several labels; score does not require the whole set to match | Full train (rows with ≥1 agreed emotion) | [`alina0195/romteb-red-v2-multilabel`](https://huggingface.co/datasets/alina0195/romteb-red-v2-multilabel) @ `93600b49246ce808ebdfece5ab01de333a5b3c38` | [`alina0195/romteb-red-v2-emotion`](https://huggingface.co/datasets/alina0195/romteb-red-v2-emotion) @ `0e18a2e4…` — **argmax single-label, delete after confirming no old runs need it** |
| `SciTechBanROClassification` | Frozen → news-label LR | Full train | [`alina0195/romteb-scitechbanro`](https://huggingface.co/datasets/alina0195/romteb-scitechbanro) @ `9505ec37…` | — |
| `SaRoCoClassification` | Frozen → sarcasm/related LR | Full train | [`alina0195/romteb-saroco`](https://huggingface.co/datasets/alina0195/romteb-saroco) @ `cebc980e…` | — |
| `HistNERoMentionClassification` | Frozen `Mențiune: {span}\\nContext: {sentence}` → PERS/ORG/LOC/PROD/DATE LR. **Not IOB NER.** | Full train | [`alina0195/romteb-histnero-mentions`](https://huggingface.co/datasets/alina0195/romteb-histnero-mentions) @ `6770b7b5…` | — |
| `RoNLIClassification` | Embed premise and hypothesis **separately**; LR on SentEval `[u, v, \|u-v\|, u*v]` (env `ROMTEB_RONLI_PROBE=3part` drops the product). 4 classes. Macro-F1. | Full original **train.json** (55,102). Validation is **not** scored and is **not** merged into test. | [`alina0195/romteb-ronli-updated`](https://huggingface.co/datasets/alina0195/romteb-ronli-updated) @ `ba9c6aeca210cbf0aee0869140c60898d8713915` | [`alina0195/romteb-ronli`](https://huggingface.co/datasets/alina0195/romteb-ronli) @ `50a24a3d…` — **broken: curriculum in train, dropped Unrelated, 244-pair test. DELETE.** |

### Classification (reused MTEB, Romanian subset)

Encoder frozen + same full-train LR probe. Data stays on MTEB Hub, not `alina0195/*`.

| Task | Train / test (from `docs/reused_mteb_tasks.md`) | Dataset |
|---|---|---|
| `MassiveIntentClassification` (ron) | train 11,514 / test 2,974 (60 intents) | `mteb/amazon_massive_intent` |
| `MassiveScenarioClassification` (ron) | same texts, 18 scenarios | `mteb/amazon_massive_scenario` |
| `SIB200Classification` (ron_Latn) | train 701 / test 204 | `mteb/sib200` |
| `RomanianSentimentClassification.v2` | MTEB Romanian sentiment | `mteb/romanian_sentiment` |

`TASK_DATASET` maps both MASSIVE tasks to `MASSIVE` so they count once in domain means.

`RomanianReviewsSentiment.v2` (LaRoSeDa) was **removed** (heuristic stars, ceiling collapse). Do not re-add.

### Pair classification

| Task | How it is solved | Eval pairs | Hub keep | Deprecated |
|---|---|---|---|---|
| `RoNLIPairClassification` | Frozen cosine AP; Entailment vs Contrastive only | Original `test.json`: **96 Entailment / 74 Contrastive** (local). Remote/`main` still described a merged val∪test (162 / 141). | same `romteb-ronli-updated` | `romteb-ronli` (same broken copy) |

Optional `_ft` pair-metric-learning is a sidecar row (`docs/encoder_finetuning.md`), not the official frozen score.

### STS

| Task | How it is solved | Hub keep |
|---|---|---|
| `RoSTS` | Frozen cosine Spearman vs gold [0, 5] | [`alina0195/romteb-ro-sts`](https://huggingface.co/datasets/alina0195/romteb-ro-sts) @ `d6927b1a…` |

### Open retrieval (not MCQ)

| Task | How it is solved | Hub / source |
|---|---|---|
| `RoDTALLawsRetrieval` | Frozen IR: driving-exam question → traffic-law articles; nDCG@10 | [`alina0195/romteb-rod-tal-retrieval`](https://huggingface.co/datasets/alina0195/romteb-rod-tal-retrieval) @ `4c9f9324…` |
| `MQARoCQARetrieval` | Frozen IR: CQA question → answers; nDCG@10. FAQ subset omitted (WebFAQ overlap). | [`alina0195/romteb-mqa-ro-cqa-retrieval`](https://huggingface.co/datasets/alina0195/romteb-mqa-ro-cqa-retrieval) @ `d10a8742…` |
| `WebFAQRetrieval` (ron) | Frozen IR, MTEB | `mteb/WebFAQRetrieval` |
| `WikipediaRetrievalMultilingual` (ro) | Frozen IR; **LLM-generated queries** | `mteb/WikipediaRetrievalMultilingual` |
| `BelebeleRetrieval` (ron_Latn) | Frozen IR (reading items recast as query→passage) | `mteb/belebele` |
| `XQuADRetrieval` (ro) | Frozen IR; **saturated / demoted** | `google/xquad` via MTEB |

`MSMarcoRoRetrieval` exists in code (`alina0195/romteb-msmarco-ro-retrieval`, source `alina0195/ro-msmarco-divided`) but is **held out for training**. Not in `ROMTEB_TASKS`. Do not put it on the leaderboard.

### MCQ QA (per-question option pool)

| Task | How it is solved | Hub keep |
|---|---|---|
| `JuRoLegalExamRetrieval` | Rank k=3 options; accuracy@1 | [`alina0195/romteb-juro-legal-reranking`](https://huggingface.co/datasets/alina0195/romteb-juro-legal-reranking) @ `fea41fd3…` |
| `WWTBMRoQARetrieval` | Rank k=4 on-screen options; accuracy@1 | [`alina0195/romteb-wwtbm-ro`](https://huggingface.co/datasets/alina0195/romteb-wwtbm-ro) @ `e583cd3e…` |
| `RoMedQAv2Retrieval` | Rank k=5 numbered options; MAP@1000 | [`alina0195/romteb-romedqa-v2-reranking`](https://huggingface.co/datasets/alina0195/romteb-romedqa-v2-reranking) @ `762392c1…` |
| `GrileGrammarRetrieval` | Rank options a–d; accuracy@1 | [`alina0195/romteb-grile-reranking`](https://huggingface.co/datasets/alina0195/romteb-grile-reranking) @ `9e4f57fa…` |

### Reranking / bitext

| Task | How it is solved | Dataset |
|---|---|---|
| `WikipediaRerankingMultilingual` (ro) | Frozen rerank of a short candidate list; MAP@1000 | `mteb/WikipediaRerankingMultilingual` |
| `NTREXBitextMining` | Frozen bitext F1 | `mteb/NTREXBitextMining` |
| `Tatoeba` | Frozen bitext F1 | `mteb/tatoeba-bitext-mining` |
| `IWSLT2017BitextMining` | Frozen bitext F1; **6 test pairs** — ordinal only | `mteb/IWSLT2017BitextMining` |

Clustering is catalogued but **skipped** by the default protocol.

---

## 4. Hugging Face cleanup list

Listed under `alina0195` on 16 Dec 2026. **Do not delete until you confirm no old eval JSON still pins them.** Safe order: stop code from referencing → retag deprecated → delete.

### Delete (protocol says they are wrong or unused)

| Hub id | Why |
|---|---|
| `alina0195/romteb-ronli` | Broken splits (curriculum train, 3-class map, 244-pair test). Replaced by `romteb-ronli-updated`. |
| `alina0195/romteb-red-v2-emotion` | Argmax single-label projection. Replaced by `romteb-red-v2-multilabel`. |

### Delete (removed from the benchmark, leftover uploads)

These are not in `romteb/benchmark.py` / `_revisions.json`:

| Hub id | Why leftover |
|---|---|
| `alina0195/romteb-juro-legal-pair-classification` | MCQ pair-classification experiment; tasks removed |
| `alina0195/romteb-wwtbm-ro-pair-classification` | same |
| `alina0195/romteb-romedqa-v2-pair-classification` | same |
| `alina0195/romteb-rod-tal-pair-classification` | pair-cls task removed |
| `alina0195/romteb-rod-tal-laws` | superseded by `romteb-rod-tal-retrieval` |
| `alina0195/romteb-romath-domain` | RoMath removed from RoMTEB |
| `alina0195/romteb-xquad-ro` | use MTEB `XQuADRetrieval` / `google/xquad` |
| `alina0195/romteb-medqa-ro` | unused name; official medical MCQ is `romteb-romedqa-v2-reranking` |
| `alina0195/roabsa` | duplicate of `romteb-roabsa` |

### Keep (canonical evaluation datasets)

`romteb-roabsa`, `romteb-ro-offense`, `romteb-hatespeech-ro`, `romteb-red-v2-multilabel`, `romteb-scitechbanro`, `romteb-saroco`, `romteb-histnero-mentions`, `romteb-ronli-updated`, `romteb-ro-sts`, `romteb-rod-tal-retrieval`, `romteb-mqa-ro-cqa-retrieval`, `romteb-juro-legal-reranking`, `romteb-wwtbm-ro`, `romteb-romedqa-v2-reranking`, `romteb-grile-reranking`.

### Keep (training / not leaderboard)

`alina0195/ro-msmarco`, `alina0195/ro-msmarco-divided`, `alina0195/romteb-msmarco-ro-retrieval`, `alina0195/fineweb2-ro-split`.

### Git / repo cleanup (not Hub)

| Item | Action |
|---|---|
| `origin/fix/remove-k-shot` | Leave or delete the remote branch; do not merge `af70ac6`. |
| Root `tasks/_revisions.json` | Duplicate of `romteb/tasks/_revisions.json`; keep one. |
| `romteb/data_prep/prep_roabsa_archived.py` | Already deleted on the local branch. |
| `run_benchmark.before_prediction_trunk.py` | Keep only if you still need the pre-trunk ablation. |
| Lab-only untracked: `data/`, `models/`, `eval_outputs/`, `wandb/`, `submit-*.sh` | Do not publish. |

---

## 5. Suggested merge order

1. BM25 fix — **done** on local `main` and `local/prep-and-eval-updates`.
2. Dataset prep + task classes for REDv2 multilabel, RoABSA `[sep]`, RoNLI original splits (this branch).
3. Decide separately whether pooling / max length / ModernBERT prediction trunk belong in the official protocol.
4. Then delete Hub leftovers in §4.

After (2), `origin/main` still will not have the dataset-prep commits until you merge or open a PR from `local/prep-and-eval-updates`.
