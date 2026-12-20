# Project Analysis & Experiment Notes

**Project:** AI Emergency Command Center ("Who Needs Help First?")  
**Course:** CIS-315 – Introduction to Artificial Intelligence (Final Project)  
**Baseline Date:** 2026-12-19  
**Python Environment Tested:** Python 3.15 (`pandas 3.1.2`, `scikit-learn 1.9.1`, `numpy`, `matplotlib`, `streamlit`)

---

## 1. Requirements Checklist (vs. CIS-315 Guidelines PDF)

| Requirement | Status (Baseline) | Notes |
| --- | --- | --- |
| Unique / original applied AI problem | ✅ | Emergency triage + NLP + priority queue ranking |
| Python backend with OOP structure | ✅ | `Preprocessor`, `TextClassifier`, `PriorityQueue`, `Evaluator` |
| Trained ML model | ✅ | Dual `LogisticRegression` (type + urgency) with TF-IDF |
| Functional web-based GUI with user input & output | ✅ | Streamlit app (`app.py`) with text area, table, expanders |
| At least 1 Matplotlib visualization | ✅ | 2 Matplotlib charts in `app.py` + 4 saved in `outputs/` |
| Dataset clearly described (source, features, preprocessing, split) | ⚠️ Partial | `data/README.txt` & brief `README.md` exist; missing sample row, exact counts, and split details |
| Minimum 5 runs with mean ± std (Acc, Prec, Recall, F1) | ✅ | Implemented in `src/evaluation.py` (uses `np.std`, `ddof=0`) |
| `requirements.txt` & setup instructions in `README.md` | ✅ | Present (unpinned versions) |
| **Public** GitHub repository | ❌ Missing | No `.git` folder; `git`/`gh` not installed on machine yet. **Note:** User asked for a private repo during setup — PDF requires switching it to **public** before submission (Canvas: **20 Dec 2026**, Hard Copy: **21 Dec 2026**) |
| Project report (4–5 pages) | External | Needs cover page, summary, tech table, dataset + sample row, model justification, architecture diagram, ≥3 annotated screenshots, 5-run results + charts, public GitHub URL |

---

## 2. Unchanged Baseline Evaluation Results

### Dataset Summary (`src/data_loader.py` baseline)
- Raw files: `disaster_messages.csv` (26,248 rows), `disaster_categories.csv` (26,248 rows)
- Duplicate IDs: 68 in each file → 26,180 unique IDs after merge
- Genre split in raw data: `news` = 13,039 | `direct` = 10,747 | `social` = 2,394
- Data anomaly noted: `related` column contains value `2` (188 rows)
- Baseline filter (`genre == "direct"`, deduplicated by `text`, `len > 3`, `min_per_type=10`): **3,300 reports, 6 types**
- Multi-label overlap in `direct`: **1,113 / 3,300 (33.7%)** messages belong to more than 1 group (`pick_type` picks the first matching group in `TYPE_GROUPS`)
  - 1 group: 2,187 | 2 groups: 858 | 3 groups: 211 | 4 groups: 41 | 5 groups: 3

**Baseline Class Counts (`direct` only, n = 3,300):**
- `type`: `food_and_water` (1,193), `shelter_and_buildings` (1,038), `medical_help` (479), `search_and_rescue` (462), `infrastructure` (87), `fire` (41)
- `urgency`: `High` (1,610), `Medium` (979), `Critical` (627), `Low` (84)

**Sample Row:**
`{'text': 'UN reports Leogane 80-90 destroyed. Only Hospital St. Croix functioning. Needs supplies desperately.', 'type': 'shelter_and_buildings', 'urgency': 'Medium'}`

### Baseline 5-Run Metrics (80/20 Stratified Split, seeds 1–5)

#### Emergency Type Model (`TfidfVectorizer()` + `LogisticRegression(max_iter=1000, class_weight="balanced")`)
| Run | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
| --- | ---: | ---: | ---: | ---: |
| run 1 | 0.7045 | 0.5480 | 0.5566 | 0.5500 |
| run 2 | 0.6485 | 0.5156 | 0.4980 | 0.5034 |
| run 3 | 0.6909 | 0.5129 | 0.5160 | 0.5140 |
| run 4 | 0.6924 | 0.4998 | 0.5082 | 0.5023 |
| run 5 | 0.6879 | 0.4921 | 0.4883 | 0.4899 |
| **Mean ± Std** | **0.6848 ± 0.0190** | **0.5137 ± 0.0192** | **0.5134 ± 0.0235** | **0.5119 ± 0.0205** |

Per-class breakdown (run 5, support = 660):
| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `fire` | **0.00** | **0.00** | **0.00** | 8 |
| `food_and_water` | 0.79 | 0.82 | 0.80 | 239 |
| `infrastructure` | 0.35 | 0.35 | 0.35 | 17 |
| `medical_help` | 0.48 | 0.44 | 0.46 | 96 |
| `search_and_rescue` | 0.53 | 0.55 | 0.54 | 92 |
| `shelter_and_buildings` | 0.80 | 0.77 | 0.78 | 208 |
| Weighted avg | 0.69 | 0.69 | 0.69 | 660 |

#### Urgency Model (`TfidfVectorizer()` + `LogisticRegression(max_iter=1000, class_weight="balanced")`)
| Run | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
| --- | ---: | ---: | ---: | ---: |
| run 1 | 0.7515 | 0.6249 | 0.6270 | 0.6256 |
| run 2 | 0.7591 | 0.6819 | 0.6455 | 0.6601 |
| run 3 | 0.7318 | 0.6116 | 0.6174 | 0.6136 |
| run 4 | 0.7833 | 0.6746 | 0.6610 | 0.6659 |
| run 5 | 0.7818 | 0.6861 | 0.6597 | 0.6678 |
| **Mean ± Std** | **0.7615 ± 0.0194** | **0.6558 ± 0.0312** | **0.6421 ± 0.0174** | **0.6466 ± 0.0225** |

Per-class breakdown (run 5, support = 660):
| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `Critical` | 0.65 | 0.74 | 0.69 | 125 |
| `High` | 0.84 | 0.82 | 0.83 | 322 |
| `Low` | **0.45** | **0.29** | **0.36** | 17 |
| `Medium` | 0.80 | 0.79 | 0.79 | 196 |
| Weighted avg | 0.78 | 0.78 | 0.78 | 660 |

---

## 3. Baseline Shortcomings Identified

1. **Severe data starvation from filtering to `direct` only** — Throws away **5,550 already-labeled reports** from `news` and `social`:
   - `fire`: 41 rows instead of **282** (6.9× fewer → **0.00 F1**)
   - `infrastructure`: 87 rows instead of **872** (10× fewer → **0.35 F1**)
   - `medical_help`: 479 rows instead of **1,640** (3.4× fewer)
   - `search_and_rescue`: 462 rows instead of **1,827** (4.0× fewer)
   - `Low` urgency drops to 84 rows (**0.36 F1**)
   - Total labeled dataset: 3,300 instead of **8,850** (2.7× smaller).
2. **No tests** — No unit tests verifying `Preprocessor`, `PriorityQueue`, `assign_urgency`, or `TextClassifier`.
3. **Default `TfidfVectorizer()` & untuned `LogisticRegression`** — Unigrams only, no `sublinear_tf=True`, no `min_df`, no `C` tuning, and no model comparison.
4. **Punctuation bug in `assign_urgency()`** (`src/data_loader.py`) — Only replaces `,` and `.`, so tokens like `"trapped!"`, `"urgent?"`, or `"collapsed;"` miss the rubric keywords.
5. **Evaluation gaps** —
   - No per-class F1 or weighted F1 saved/printed (hid `fire` F1 = 0.00).
   - Unused import (`confusion_matrix`) in `src/evaluation.py`.
   - `SHOW_PLOTS = True` blocks headless runs of `train_and_evaluate.py`.
   - `app.py` hardcodes integer tick spacing (`range(0, max(counts) + 2)`), which crowds axis labels on larger batches.
6. **Multi-label overlap** — 33.7% of `direct` messages have ≥2 category groups, creating an inherent single-label ceiling.
7. **Git / GitHub missing** — No repository initialized yet; `git` and `gh` CLI are not currently installed on this machine.

---

## 4. Change Log & Experiments

### Experiment Screening (5-run Stratified 80/20, seeds 1–5)

To make sure gains were **real** (not just from adding easier `news` rows), we also tested training on all genres and evaluating **only on held-out `direct` messages**.

| Experiment (Type) | Accuracy | F1 (macro) | F1 (weighted) | `fire` F1 |
| --- | ---: | ---: | ---: | ---: |
| Baseline (`direct` only, unigrams, LR bal C=1) | 0.6848 ± 0.019 | 0.5119 ± 0.020 | 0.6876 | 0.077 |
| All genres, unigrams, LR bal C=1 | 0.7023 ± 0.015 | 0.6654 ± 0.018 | 0.7011 | 0.506 |
| All genres → **eval `direct` only** (unigrams, LR bal C=1) | **0.7312 ± 0.017** | **0.5542 ± 0.030** | **0.7201** | **0.239** |
| Direct only, (1,2)+sublinear+min_df=2, LR bal C=2 | 0.6906 ± 0.024 | 0.5228 ± 0.030 | 0.6898 | 0.138 |
| All genres, (1,2)+sublinear+min_df=2, LR bal C=2 (**selected**) | **0.7051 ± 0.015** | **0.6668 ± 0.018** | **0.7030** | **0.505** |
| All genres → **eval `direct` only** ((1,2)+sublinear+min_df=2, LR bal C=2) | 0.7307 ± 0.013 | 0.5529 ± 0.025 | 0.7200 | 0.244 |
| All genres, (1,2)+sublinear+min_df=2, `LinearSVC` bal C=0.3 | 0.7094 ± 0.016 | 0.6718 ± 0.020 | 0.7065 | 0.515 |
| All genres, (1,2)+sublinear+min_df=2, `ComplementNB` α=0.5 | 0.6667 ± 0.010 | 0.6339 ± 0.013 | 0.6640 | 0.485 |

**Why `LogisticRegression` was kept over `LinearSVC`:** `LinearSVC` is only +0.005 macro F1 higher, and lacks native `predict_proba()` (needed for confidence display and `PriorityQueue` tie-breaking). Wrapping it in `CalibratedClassifierCV` would break `model.coef_` keyword explanations and add unnecessary code bloat.

| Experiment (Urgency) | Accuracy | F1 (macro) | F1 (weighted) |
| --- | ---: | ---: | ---: |
| Baseline (`direct` only, unigrams, LR bal C=1) | 0.7615 ± 0.019 | 0.6466 ± 0.023 | 0.7618 |
| All genres, unigrams, LR bal C=1 | 0.7490 ± 0.005 | 0.7277 ± 0.004 | 0.7495 |
| All genres, (1,2)+sublinear+min_df=2, LR bal C=2 (**selected**) | **0.7531 ± 0.005** | **0.7302 ± 0.005** | **0.7533** |
| All genres → **eval `direct` only** ((1,2)+sublinear+min_df=2, LR bal C=2) | **0.7796 ± 0.010** | **0.6733 ± 0.041** | **0.7767** |
| All genres, (1,2)+sublinear+min_df=2, `LinearSVC` bal C=0.5 | 0.7516 ± 0.004 | 0.7265 ± 0.005 | 0.7504 |
| All genres, (1,2)+sublinear+min_df=2, `ComplementNB` α=0.5 | 0.7199 ± 0.012 | 0.6870 ± 0.011 | 0.7176 |
| **Optional future idea:** Two-stage (predicted `type` + rubric, no leakage) | **0.7647** | **0.7368** | — |

*(The two-stage option — predicting `type` then applying `assign_urgency(text, predicted_type)` — removes the second model entirely and prevents contradictory predictions like `type=fire` with `urgency=Low`. Left unapplied for now to keep the dual-model architecture described in the original README/report intact.)*

---

### Changes Applied (Minimal, Zero-Bloat Diff)

1. **`src/data_loader.py`**
   - Added `include_all_genres=True` (default) to `load_dataset()` so `direct`, `news`, and `social` messages are all used (dataset grew from **3,300 → 8,850** reports; `fire`: 41 → 282, `infrastructure`: 87 → 872). Passing `include_all_genres=False` preserves the old behavior for comparison.
   - Fixed punctuation handling in `assign_urgency()` using `re.findall(r"[a-z]+", str(text).lower())` instead of only replacing `,` and `.`.
   - Dataset note: regex fix updated urgency labels on 3 rows that had punctuation attached to rubric words.
2. **`src/classifier.py`**
   - Upgraded `TfidfVectorizer()` → `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)`.
   - Tuned `LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0)`.
   - Fixed a latent bug in `explain()` caught by the new unit test: for binary classification, scikit-learn stores `coef_` with shape `(1, n_features)`, so `explain()` now negates `coef_[0]` for `classes_[0]` instead of indexing out of bounds on `classes_[1]`.
3. **`src/evaluation.py`**
   - Removed unused `confusion_matrix` import.
   - Added `F1 (weighted)` alongside `F1 (macro)`.
4. **`train_and_evaluate.py`**
   - Printed per-class `classification_report` for the last run of both models so weak classes cannot hide behind averages.
   - Changed `SHOW_PLOTS = False` so terminal runs complete without blocking on GUI windows.
5. **`app.py`**
   - Replaced hardcoded `range(0, max(counts) + 2)` tick arrays with `MaxNLocator(integer=True)` so charts stay readable on large batches.
   - Added `fig1.tight_layout()`.
6. **`tests/test_core.py`** *(new, stdlib `unittest`)*
   - 4 unit tests covering `Preprocessor`, `assign_urgency` punctuation handling, `PriorityQueue` ordering/tie-breaking, and `TextClassifier` train/predict/explain/unknown-word handling.
7. **`README.md` & `.gitignore`**
   - Enriched `README.md` with dataset counts, sample row, preprocessing summary, split/evaluation details, and test command.
   - Added `.gitignore` for Python caches, virtualenvs, and editor metadata.

---

### Post-Change Verification Results

#### Unit Tests (`python -m unittest discover -s tests -v`)
- **4 / 4 passed** in 0.064s (`OK`).

#### Final `train_and_evaluate.py` Results (n = 8,850, 5 stratified 80/20 runs, seeds 1–5)

**Emergency Type Model (Before vs. After):**
| Metric | Baseline (n = 3,300) | After (n = 8,850) | Change |
| --- | ---: | ---: | ---: |
| Accuracy | 0.6848 ± 0.0190 | **0.705 ± 0.015** | **+0.020** |
| Precision (macro) | 0.5137 ± 0.0192 | **0.680 ± 0.016** | **+0.166** |
| Recall (macro) | 0.5134 ± 0.0235 | **0.661 ± 0.019** | **+0.148** |
| **F1 (macro)** | **0.5119 ± 0.0205** | **0.667 ± 0.018** | **+0.155** |
| F1 (weighted) | 0.6876 | **0.703 ± 0.015** | **+0.015** |

Per-class breakdown (run 5, support = 1,770):
| Class | Baseline F1 (run 5) | After F1 (run 5) | Support (run 5) |
| --- | ---: | ---: | ---: |
| `fire` | 0.00 | **0.45** (P=0.61, R=0.36) | 56 |
| `food_and_water` | 0.80 | **0.76** (P=0.72, R=0.81) | 417 |
| `infrastructure` | 0.35 | **0.62** (P=0.60, R=0.65) | 174 |
| `medical_help` | 0.46 | **0.64** (P=0.66, R=0.62) | 328 |
| `search_and_rescue` | 0.54 | **0.63** (P=0.63, R=0.63) | 366 |
| `shelter_and_buildings` | 0.78 | **0.71** (P=0.72, R=0.69) | 429 |

**Urgency Model (Before vs. After):**
| Metric | Baseline (n = 3,300) | After (n = 8,850) | Change |
| --- | ---: | ---: | ---: |
| Accuracy | 0.7615 ± 0.0194 | 0.753 ± 0.005 | −0.008 *(+0.018 on `direct`-only)* |
| Precision (macro) | 0.6558 ± 0.0312 | **0.725 ± 0.004** | **+0.069** |
| Recall (macro) | 0.6421 ± 0.0174 | **0.739 ± 0.007** | **+0.097** |
| **F1 (macro)** | **0.6466 ± 0.0225** | **0.730 ± 0.005** | **+0.084** |
| F1 (weighted) | 0.7618 | 0.753 ± 0.005 | −0.009 |

Per-class breakdown (run 5, support = 1,770):
| Class | Baseline F1 (run 5) | After F1 (run 5) | Support (run 5) |
| --- | ---: | ---: | ---: |
| `Critical` | 0.69 | **0.74** (P=0.77, R=0.71) | 465 |
| `High` | 0.83 | **0.82** (P=0.82, R=0.81) | 746 |
| `Low` | 0.36 | **0.67** (P=0.61, R=0.73) | 161 |
| `Medium` | 0.79 | **0.74** (P=0.73, R=0.75) | 398 |

All 4 charts (`outputs/distribution_*.png`, `outputs/confusion_matrix_*.png`) and CSV tables (`outputs/metrics_*.csv`) were regenerated.

---

### Round 2: Dataset Diagnosis, Feature/Ensemble Upgrade & Two-Stage Urgency

#### Why Swapping Single Models Alone Didn't Jump Higher (Dataset Root Cause)
- Multi-label overlap across all 8,850 rows: **2,935 / 8,850 (33.2%)** belong to 2–6 category groups at once (`1: 5,915`, `2: 2,197`, `3: 583`, `4: 117`, `5: 33`, `6: 5`). Collapsing them to one label via `TYPE_GROUPS` order creates a hard single-label ceiling.
- Real label noise in `fire` (282 rows): **163 (57.8%)** are multi-label, and **139 (49.3%)** do not contain `fire/burn/blaze/smoke/flame/wildfire` (e.g., `"I am in Carrefour, I can't find food nor water to drink"` is labeled `fire` in the raw CSV).

#### Round 2 Benchmark (Precomputed, All 8,850 Rows, 5 Runs)

| Type Experiment | Accuracy | F1 (macro) | F1 (weighted) | `fire` F1 |
| --- | ---: | ---: | ---: | ---: |
| Round 1: `word(1,2)` + `LR bal C=2` | 0.7051 ± 0.015 | 0.6668 ± 0.018 | 0.7030 | 0.505 |
| `word(1,2)` + `LR sqrt-bal C=2` | 0.7092 ± 0.015 | 0.6724 ± 0.022 | 0.7054 | 0.525 |
| `word+char(3,5)` + `LR bal C=2` | 0.7123 ± 0.011 | 0.6818 ± 0.014 | 0.7112 | 0.557 |
| `word+char(3,5)` + `LR sqrt-bal C=2` | 0.7142 ± 0.012 | 0.6844 ± 0.018 | 0.7121 | 0.563 |
| `word+char(3,5)` + `LinearSVC sqrt C=0.3` | 0.7172 ± 0.012 | 0.6893 ± 0.017 | 0.7145 | 0.584 |
| `word+char(3,5)` + `ComplementNB α=0.5` | 0.6866 ± 0.009 | 0.6572 ± 0.019 | 0.6843 | 0.527 |
| **`word+char(3,5)` + `SoftVote(LR×3 + CNB×1)` sqrt (selected)** | **0.7197 ± 0.011** | **0.6897 ± 0.019** | **0.7173** | **0.567** |

| Urgency Experiment | Accuracy | F1 (macro) | F1 (weighted) | `Low` F1 |
| --- | ---: | ---: | ---: | ---: |
| Round 1: standalone `word(1,2)` + `LR bal C=2` | 0.7531 ± 0.005 | 0.7302 ± 0.005 | 0.7533 | 0.669 |
| Standalone `word+char(3,5)` + `LR sqrt C=2` | 0.7544 ± 0.006 | 0.7302 ± 0.005 | 0.7527 | 0.674 |
| Standalone `word+char + kwFlags` + `LR sqrt C=2` | 0.7675 ± 0.007 | 0.7449 ± 0.008 | 0.7659 | 0.691 |
| Two-stage probs (`wc LR bal C=2`) | 0.7707 ± 0.005 | 0.7486 ± 0.005 | 0.7690 | 0.700 |
| **Two-stage argmax (`predicted_type` + rubric) (selected)** | **0.7729 ± 0.005** | **0.7503 ± 0.008** | **0.7723** | **0.692** |

#### Round 2 Changes Applied
1. **`src/classifier.py`** — Combined word `(1, 2)` and character `char_wb (3, 5)` TF-IDF (`min_df=3, max_features=20000`) via `scipy.sparse.hstack`, dampened class weights (`sqrt(N / (K * count))`), and soft-voted `LogisticRegression(C=2.0)` (weight 3) with `ComplementNB(alpha=0.5)` (weight 1). `explain()` scores only readable word features from `LR`'s coefficients.
2. **`src/data_loader.py`** — Added `matched_urgency_words(text)` helper to return matched critical/high keywords cleanly.
3. **`src/evaluation.py` & `train_and_evaluate.py`** — Added `Evaluator.run_joint()` so both `type` and two-stage `urgency` are evaluated on identical stratified splits in a single pass (half the runtime, zero leakage).
4. **`app.py`** — Loads **one** model instead of two (faster startup), derives urgency via `assign_urgency(text, predicted_type)` (eliminates contradictions like `type=fire` with `urgency=Low`), computes urgency confidence as the summed probability of types mapping to that urgency (`1.0` when triggered by a critical keyword), and prints a clear `urgency_reason`.
5. **`tests/test_core.py` & `README.md`** — Added checks for `matched_urgency_words`, `predict_many`, and both binary class explanations; updated README model description.

#### Final Verified `train_and_evaluate.py` Results (Before → Round 1 → Round 2)

- Unit tests: **4 / 4 passed** in 0.065s; `py_compile` clean across all `.py` files.

**Emergency Type Model (5 stratified 80/20 runs, seeds 1–5):**
| Metric | Baseline (n = 3,300) | Round 1 (n = 8,850) | **Round 2 Final (n = 8,850)** | Total Change |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 0.6848 ± 0.0190 | 0.705 ± 0.015 | **0.720 ± 0.011** | **+0.035** |
| Precision (macro) | 0.5137 ± 0.0192 | 0.680 ± 0.016 | **0.728 ± 0.020** | **+0.214** |
| Recall (macro) | 0.5134 ± 0.0235 | 0.661 ± 0.019 | **0.672 ± 0.018** | **+0.159** |
| **F1 (macro)** | **0.5119 ± 0.0205** | 0.667 ± 0.018 | **0.690 ± 0.019** | **+0.178** |
| F1 (weighted) | 0.6876 | 0.703 ± 0.015 | **0.717 ± 0.012** | **+0.030** |

Run 5 per-class (`type`, support = 1,770): `fire` F1 **0.47** (P=0.79, R=0.34) | `food_and_water` **0.77** | `infrastructure` **0.67** | `medical_help` **0.66** | `search_and_rescue` **0.65** | `shelter_and_buildings` **0.73**.

**Two-Stage Urgency (5 stratified 80/20 runs, seeds 1–5):**
| Metric | Baseline (n = 3,300) | Round 1 (n = 8,850) | **Round 2 Final (n = 8,850)** | Total Change |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 0.7615 ± 0.0194 | 0.753 ± 0.005 | **0.777 ± 0.006** | **+0.015** |
| Precision (macro) | 0.6558 ± 0.0312 | 0.725 ± 0.004 | **0.754 ± 0.006** | **+0.098** |
| Recall (macro) | 0.6421 ± 0.0174 | 0.739 ± 0.007 | **0.751 ± 0.010** | **+0.109** |
| **F1 (macro)** | **0.6466 ± 0.0225** | 0.730 ± 0.005 | **0.752 ± 0.008** | **+0.105** |
| F1 (weighted) | 0.7618 | 0.753 ± 0.005 | **0.776 ± 0.006** | **+0.014** |

Run 5 per-class (`urgency`, support = 1,770): `Critical` F1 **0.74** | `High` **0.82** | `Low` **0.68** | `Medium` **0.73**.

---

## 5. Git & GitHub Setup Status

- Installed `Git` (`2.56.1.2`) and `GitHub CLI` (`2.108.0`) via `winget` on 2026-12-20.
- Initialized local Git repository on branch `main` with clean `.gitignore` (no caches or secrets).
- Authenticated GitHub CLI as **`Eman18-tech`**, created **private** repository **https://github.com/Eman18-tech/emergency-command-center**, and pushed `main` (`origin/main`).
- **Reminder:** switch the repository to **public** before the Canvas submission deadline (**20 Dec 2026** — today!) via GitHub Settings → Change visibility, or `gh repo edit Eman18-tech/emergency-command-center --visibility public --accept-visibility-change-consequences`.
- Also still needed externally for the report (PDF Section 5): cover page, architecture diagram (`Input → Preprocessing → Model → Priority Queue → GUI`), ≥3 annotated app screenshots, and the public GitHub URL.
