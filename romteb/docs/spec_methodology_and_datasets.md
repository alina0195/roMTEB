# Text de pus în *Project and Implementation Specifications*

Copiați cele două secțiuni în documentul Word după §5 (Technology Stack). Tonul este aliniat cu restul specificației (RoBench / roMTEB, encoder înghețat, Borda).

---

## 6. Metodologia de evaluare roMTEB

roMTEB respectă contractul de evaluare MTEB: checkpoint-ul trimis este tratat ca un **encoder de propoziții înghețat** (*frozen sentence encoder*). Rulele oficiale **nu** actualizează ponderile encoderului. Codificarea folosește modulul de pooling SentenceTransformer și `max_seq_length` din checkpoint, iar stările de token sunt agregate din `last_hidden_state`. Lungimea nu este ridicată la fereastra de context a arhitecturii și nu se atașează un cap suplimentar de modelare a limbajului mascat. Flag-urile opționale `--pooling` / `--max_seq_length` sunt doar pentru ablații.

Acolo unde MMTEB definește deja un subset românesc, sarcina este reutilizată. Sarcinile românești proprii sunt pregătite o dată, încărcate pe Hugging Face și **fixate pe un SHA de commit**, astfel încât o re-rulare încarcă aceleași rânduri. Clustering-ul există în catalog, dar este **omis** din protocolul implicit.

**Clasificare.** Encoderul produce un vector per exemplu. O **regresie logistică ponderată pe clase** (`max_iter=1000`, `class_weight="balanced"`) este antrenată pe **întregul split de train** (`n_experiments = 1`) și evaluată pe `test`. Acuratețea este metrica implicită a categoriei. Macro-F1 este scorul principal (sau este raportat lângă acuratețe) când testul este puternic dezechilibrat (RoABSA, RoNLI cu 4 clase, REDv2). REDv2 este multi-etichetă: câte o regresie logistică echilibrată per emoție (`MultiOutputClassifier`); un tweet poate avea mai multe emoții; scorul este **macro-F1** și nu cere ca tot setul de etichete să coincidă. Un sidecar **8 exemple/clasă × 10 extrageri** (sonda istorică MTEB, `LogisticRegression(max_iter=100)` neponderată) este scris lângă rezultatul full-train, pentru comparabilitate; nu se rulează pentru REDv2 multi-etichetă.

**Clasificare de perechi (RoNLI, stil XNLI).** Premisa și ipoteza sunt încorporate separat. Nu se antrenează un clasificator. Perechea este scorată prin similaritate cosine (și celelalte similarități MTEB); metrica raportată este **`max_ap`**. Se păstrează doar Entailment vs Contrastive pe split-ul original de test.

**STS (RoSTS).** Similaritatea cosine a celor două vectori înghețați este comparată cu scorurile aur ([0, 5]); metrica este **corelația Spearman**. Dacă se publică și variante fine-tuned pentru STS sau clasificarea de perechi, acestea sunt **rânduri separate** pe leaderboard și nu se mediează cu rândul frozen.

**Regăsire deschisă (*open retrieval*).** Format BEIR (corpus, interogări, qrels). Interogările și documentele sunt codificate; modelul clasează **întregul corpus**. Metrica principală: **nDCG@10**. Un baseline lexical românesc BM25 (`romteb/bm25s-ro`: stemmer, stopwords, pliere de diacritice) este raportat pe felii de retrieval / reranking.

**MCQ / întrebări de examen (JuRo, WWTBM, GRILE, RoMedQA).** Sunt pool-uri închise de opțiuni: `top_ranked` conține doar cele 3–5 variante ale acelei întrebări. Encoderul nu caută într-un banc mare de documente. Metrica principală este **accuracy@1**, cu excepția RoMedQA (mai multe răspunsuri corecte), care folosește **MAP@1000**. După consolidarea taxonomiei, sarcinile sunt grupate la Retrieval. Variantele MCQ pe tot bancul de opțiuni au fost eliminate (forme de suprafață duplicate / scoruri nediscriminative). JuRo rămâne în tabelele per-sarcină, dar este **exclus din Overall**, deoarece modelele stau pe baseline-ul empiric aleator. XQuAD retrieval rămâne per-sarcină, dar este **scos din Overall** (saturație BM25).

**Reranking.** Reranking Wikipedia multilingual (ro): se clasează o listă scurtă de candidați; **MAP@1000**.

**Bitext mining.** NTREX, Tatoeba, IWSLT 2017 (en–ro). Metrică: F1. Este o secțiune **cross-linguală**: are tabel propriu și **nu intră în Overall**.

**Agregare.** Metricile eterogene nu se mediează împreună. Sarcinile care împart același corpus-sursă (MASSIVE intent+scenario; RoNLI clasificare+perechi; Wikipedia retrieval+reranking) sunt reduse la **un singur vot per dataset** înainte de mediile pe domeniu sau pe tip. Clasamentul Overall este **Borda pe categorii**, apoi media nearitmetică a rangurilor de categorie (ca în §4.2). Doar rulările complete, preset *full*, ale modelelor non-lexicale primesc rang Overall.

Regăsirea românească MS MARCO este **rezervată antrenării** și nu este sarcină de leaderboard.

---

## 7. Seturi de date folosite în benchmark

Lista combină **subseturi românești reutilizate din MTEB** și **seturi native românești pregătite pentru RoMTEB**. Copiile proprii sunt sub `alina0195/romteb-*` și sunt pin-uite pe revizie. Split-urile private/ascunse, dacă sunt folosite pe cluster, urmează §1 și §3.3 (doar scoruri agregate).

### 7.1 Clasificare (seturi proprii)

| Sarcină | Ce se codează | Etichete / scor | Sursă (copie pin-uită) |
|---|---|---|---|
| RoABSA | `{recenzie} [sep] {aspect}` (un rând per aspect; test = annotator 22; recenziile train/test sunt disjuncte) | 3 polarități; acuratețe + macro-F1 | `upb-nlp/RoABSA` → `alina0195/romteb-roabsa` (~7.868 train / 1.693 test) |
| RoOffense | comentariu de știri | 5 clase de ofensă | `readerbench/news-ro-offense` |
| HateSpeech-RO | text social | ură / non-ură | `readerbench/ro-hate-speech` |
| REDv2 | tweet | 7 emoții, biți **agreed** (≥2 din 3 annotatori); multi-etichetă, macro-F1 | RED v2 → `alina0195/romteb-red-v2-multilabel` |
| SciTechBanRO | știri sci/tech | etichete de topic / clickbait | ClickbaitSciTechRO |
| SaRoCo | social | sarcazm / etichete conexe | SaRoCo |
| HistNERo mențiuni | `Mențiune: {span}` + contextul propoziției (nu este NER IOB) | PERS/ORG/LOC/PROD/DATE | `avramandrei/histnero` |
| RoNLI (4 clase) | trăsături SentEval `[u, v, \|u−v\|, u·v]` din premisă și ipoteză | Contrastive, Entailment, Consequence, Unrelated; macro-F1 | split-urile originale RONLI via `alina0195/romteb-ronli-updated` (train 55.102 / val 3.059 / **test 3.000**) |

Copia Hub `alina0195/romteb-ronli` **nu** se folosește (fișiere de curriculum în train, clasa Unrelated eliminată, test de 244 de perechi). Validation este doar pentru dezvoltare; scorurile oficiale folosesc **test**.

### 7.2 Clasificare (reutilizate din MTEB)

MASSIVE intent (60 clase) și scenario (18) împart aceleași enunțuri românești (traducere umană); contează ca **un singur dataset** în mediile pe domeniu. SIB-200 este clasificare tematică pe traduceri FLORES (test mic). RomanianSentiment v2 este sarcina MTEB de sentiment în română. LaRoSeDa / sentiment din stele de recenzie a fost **eliminat** (colaps la plafon, etichete euristice).

### 7.3 Clasificare de perechi și STS

Clasificarea de perechi RoNLI folosește **același** fișier de test `romteb-ronli-updated`, restrâns la Entailment vs Contrastive (96 / 74). RoSTS este traducerea românească a STS Benchmark (Dumitrescu et al., `alina0195/romteb-ro-sts`), similaritate aur în [0, 5].

### 7.4 Regăsire deschisă

RoD-TAL: întrebări de examen auto → articole din legislația rutieră. MQA-RO CQA: întrebări din comunitate → răspunsuri (subsetul FAQ este omis, se suprapune cu WebFAQ). Reutilizate din MTEB: WebFAQ (crawl nativ de pagini FAQ), Wikipedia retrieval (pasaje native, interogări **generate de LLM**), Belebele (itemi de lectură traduși, recastați query→passage), XQuAD-ro (SQuAD tradus; suprapunere lexicală; scos din Overall).

### 7.5 MCQ ca regăsire pe mulțime închisă

| Sarcină | Domeniu | Pool | Notă |
|---|---|---|---|
| JuRo | examen juridic | k=3, unele întrebări cu mai multe răspunsuri corecte | exclus din Overall |
| WWTBM | cultură / quiz TV | k=4 | |
| GRILE | examen de gramatică | k=4 | |
| RoMedQA v2 | examen medical | k=5, 1–5 răspunsuri corecte | MAP@1000 |

### 7.6 Reranking și bitext

Reranking-ul Wikipedia (ro) împărtășește sursa cu sarcina de retrieval (un singur vot per dataset). Bitext: NTREX, Tatoeba, IWSLT 2017 en–ro (testul IWSLT este foarte mic: se interpretează ranguri, nu scoruri absolute).

### 7.7 Proveniență (pe scurt)

Supervizarea nativă în română acoperă RoABSA, ofensă/ură, REDv2, SaRoCo, HistNERo, RoNLI, RoD-TAL, MQA-CQA, cele patru examene MCQ și WebFAQ. MASSIVE, SIB-200, XQuAD, Belebele, RoSTS și seturile de bitext sunt **traduse sau paralele**. Interogările Wikipedia sunt **generate de LLM**. Acest amestec trebuie menționat la interpretarea feliilor pe domeniu: sarcinile traduse măsoară transferul unui encoder multilingv, nu doar stilul românesc nativ.
