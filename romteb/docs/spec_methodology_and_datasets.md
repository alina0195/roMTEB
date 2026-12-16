# Draft text for *Project and Implementation Specifications*

Paste these two sections into the Word document after §5 (Technology Stack). Wording matches the rest of that spec (RoBench / roMTEB, frozen encoder, Borda).

---

## 6. roMTEB evaluation methodology

roMTEB follows the MTEB evaluation contract: a submitted checkpoint is treated as a **frozen sentence encoder**. Official runs do not update encoder weights. Encoding uses the checkpoint’s own SentenceTransformer pooling module and `max_seq_length`, and pools token states from `last_hidden_state`. Length is not raised to the architecture context window, and no extra masked-language-model head is attached. Optional `--pooling` / `--max_seq_length` flags exist only for ablations.

Where MMTEB already defines a Romanian subset, that task is reused. Custom Romanian tasks are prepared once, uploaded to Hugging Face, and **pinned by commit SHA** so a re-run loads the same rows. Clustering exists in the catalog but is **skipped** on the default protocol.

**Classification.** The encoder produces one vector per example. A **class-weighted logistic regression** (`max_iter=1000`, `class_weight="balanced"`) is fitted on the **full train split** (`n_experiments = 1`) and scored on `test`. Accuracy is the category default. Macro-F1 is the main score (or is reported beside accuracy) when the test split is heavily imbalanced (RoABSA, RoNLI 4-class, REDv2). REDv2 is multi-label: one balanced logistic regression per emotion (`MultiOutputClassifier`); the tweet may carry several emotions; the score is **macro-F1** and does not require the full label set to match. An **8-shot × 10-draw** sidecar (MTEB’s historical probe, unweighted `LogisticRegression(max_iter=100)`) is written next to the full-train result for comparability; it is not run for multilabel REDv2.

**Pair classification (RoNLI, XNLI-style).** Premise and hypothesis are embedded separately. No classifier is trained. The pair is scored by cosine (and MTEB’s other similarities); the reported metric is **`max_ap`**. Only Entailment vs Contrastive on the original test split is kept.

**STS (RoSTS).** Cosine similarity of the two frozen sentence vectors is compared with gold scores in [0, 5]; the metric is **Spearman correlation**. Fine-tuned STS or pair-classification rows, if published, are **separate** leaderboard entries and are never averaged with the frozen row.

**Open retrieval.** BEIR layout (corpus, queries, qrels). Queries and documents are encoded; the model ranks the **full corpus**. Primary metric: **nDCG@10**. A Romanian BM25 baseline (`romteb/bm25s-ro`: stemmer, stopwords, diacritic folding) is reported on retrieval/reranking slices.

**MCQ / exam QA (JuRo, WWTBM, GRILE, RoMedQA).** These are closed option pools: `top_ranked` holds only that question’s 3–5 options. The encoder never searches a large bank. Primary metric is **accuracy@1** except RoMedQA, which is multi-gold and uses **MAP@1000**. They are grouped under Retrieval after the taxonomy consolidation. Full-option-bank MCQ retrieval variants were removed (duplicate surface forms / non-discriminative scores). JuRo is kept in per-task tables but **excluded from Overall** because models sit on the empirical random baseline. XQuAD retrieval is kept per-task but **demoted from Overall** (BM25 saturation).

**Reranking.** Wikipedia multilingual reranking (ro): rank a short candidate list; **MAP@1000**.

**Bitext mining.** NTREX, Tatoeba, IWSLT 2017 (en–ro). Metric: F1. This is a **cross-lingual** section: it has its own table and **does not enter Overall**.

**Aggregation.** Heterogeneous metrics are never averaged together. Tasks that share a source corpus (MASSIVE intent+scenario; RoNLI classification+pair; Wikipedia retrieval+reranking) are collapsed to **one dataset voter** before domain or type means. Overall ranking is **category Borda**, then the unweighted mean of category ranks (as in §4.2). Only completed full-preset runs of non-lexical models receive an Overall rank.

MS MARCO Romanian retrieval is **held out for training** and is not a leaderboard task.

---

## 7. Datasets used in the benchmark

The roster mixes **reused MTEB Romanian subsets** and **custom native Romanian sets**. Custom copies live under `alina0195/romteb-*` and are revision-pinned. Private/hidden splits, if used on the cluster, follow §1 and §3.3 (aggregate scores only).

### 7.1 Classification (custom)

| Task | What is encoded | Labels / score | Source (pinned copy) |
|---|---|---|---|
| RoABSA | `{review} [sep] {aspect}` (one row per aspect; test = annotator 22; train/test reviews disjoint) | 3 polarities; accuracy + macro-F1 | `upb-nlp/RoABSA` → `alina0195/romteb-roabsa` (~7,868 train / 1,693 test) |
| RoOffense | news comment | 5 offense classes | `readerbench/news-ro-offense` |
| HateSpeech-RO | social text | hate / not | `readerbench/ro-hate-speech` |
| REDv2 | tweet | 7 emotions, **agreed** bits (≥2 of 3 annotators); multi-label macro-F1 | RED v2 → `alina0195/romteb-red-v2-multilabel` |
| SciTechBanRO | sci/tech news | topic / ban-style labels | ClickbaitSciTechRO |
| SaRoCo | social | sarcasm-related | SaRoCo |
| HistNERo mentions | `Mențiune: {span}` + sentence context (not IOB NER) | PERS/ORG/LOC/PROD/DATE | `avramandrei/histnero` |
| RoNLI (4-class) | SentEval `[u, v, \|u−v\|, u·v]` of premise and hypothesis | Contrastive, Entailment, Consequence, Unrelated; macro-F1 | original RONLI splits via `alina0195/romteb-ronli-updated` (train 55,102 / val 3,059 / **test 3,000**) |

The Hub copy `alina0195/romteb-ronli` is **not** used (curriculum files in train, dropped Unrelated, 244-pair test). Validation is for development only; official scores use **test**.

### 7.2 Classification (reused MTEB)

MASSIVE intent (60) and scenario (18) share the same Romanian utterances (human-translated); they count as **one dataset** in domain means. SIB-200 is topical classification on FLORES translations (small test). RomanianSentiment v2 is the MTEB Romanian sentiment task. LaRoSeDa / review-star sentiment was **removed** (ceiling collapse, heuristic labels).

### 7.3 Pair classification and STS

RoNLI pair classification uses the **same** `romteb-ronli-updated` test file, restricted to Entailment vs Contrastive (96 / 74). RoSTS is Dumitrescu et al.’s Romanian STS Benchmark translation (`alina0195/romteb-ro-sts`), gold similarity in [0, 5].

### 7.4 Open retrieval

RoD-TAL: driving-exam questions → traffic-law articles. MQA-RO CQA: community questions → answers (FAQ subset omitted because it overlaps WebFAQ). Reused MTEB: WebFAQ (native FAQ crawl), Wikipedia retrieval (native passages, **LLM-generated** queries), Belebele (translated reading items as query→passage), XQuAD-ro (translated SQuAD; lexical overlap; demoted from Overall).

### 7.5 MCQ as closed-set retrieval

| Task | Domain | Pool | Note |
|---|---|---|---|
| JuRo | legal exam | k=3, some multi-gold | excluded from Overall |
| WWTBM | quiz-show culture | k=4 | |
| GRILE | grammar exam | k=4 | |
| RoMedQA v2 | medical exam | k=5, 1–5 golds | MAP@1000 |

### 7.6 Reranking and bitext

Wikipedia reranking (ro) shares the Wikipedia source with the retrieval task (one dataset voter). Bitext: NTREX, Tatoeba, IWSLT 2017 en–ro (IWSLT test is tiny: interpret ranks, not absolute scores).

### 7.7 Provenance (short)

Native Romanian supervision is used for RoABSA, offense/hate, REDv2, SaRoCo, HistNERo, RoNLI, RoD-TAL, MQA-CQA, the four MCQ exams, and WebFAQ. MASSIVE, SIB-200, XQuAD, Belebele, RoSTS, and the bitext sets are **translated or parallel**. Wikipedia query sides are **LLM-generated**. That mix should be stated when interpreting domain slices: translated tasks test transfer of a multilingual encoder, not only native Romanian style.
