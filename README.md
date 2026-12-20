# AI Emergency Command Center - "Who Needs Help First?"

Reads emergency reports, predicts the report type and the urgency (`Low` / `Medium` / `High` / `Critical`),
ranks the reports with a priority queue, and displays the results with Matplotlib charts in a Streamlit web interface.

## Dataset
- **Source:** "Multilingual Disaster Response Messages" — Figure Eight (now Appen), available in `/data` (`disaster_messages.csv` and `disaster_categories.csv`, 26,248 rows each; 26,180 unique IDs after merge).
- **Features & preprocessing:** Raw English `message` text is cleaned by `Preprocessor` (lowercase, remove URLs and `@mentions`, keep letters only, drop non-emergency stopwords while retaining critical words like `fire`, `no`, `not`, `under`, `out`).
- **Labels:** 36 original binary categories are grouped into 6 report types (`fire`, `search_and_rescue`, `medical_help`, `infrastructure`, `shelter_and_buildings`, `food_and_water`). After filtering to messages with at least one matching category, trimming, and deduplicating by text, the dataset contains **8,850 reports across all 3 genres** (`direct`, `news`, `social`).
- **Sample row:**
  `{"text": "UN reports Leogane 80-90 destroyed. Only Hospital St. Croix functioning. Needs supplies desperately.", "type": "shelter_and_buildings", "urgency": "Medium"}`
- **Model & evaluation:** Word `(1, 2)` + character `char_wb (3, 5)` TF-IDF combined with a soft-voting ensemble (`LogisticRegression` with sqrt-balanced class weights and `C=2.0`, weighted 3:1 with `ComplementNB(alpha=0.5)`). Urgency is predicted in two stages from the predicted type + rubric keywords (eliminating contradictory outputs such as `type=fire` with `urgency=Low`). Evaluated over 5 stratified 80/20 train/test splits (seeds 1–5), reporting mean ± standard deviation for Accuracy, Precision (macro), Recall (macro), F1 (macro), and F1 (weighted), plus per-class metrics and confusion matrices.

## Run
1. `pip install -r requirements.txt`
2. `python -m unittest discover -s tests`  (run unit tests)
3. `python train_and_evaluate.py`           (5-run evaluation; tables & charts saved in `/outputs`)
4. `python -m streamlit run app.py --client.toolbarMode minimal`

## Structure
- `app.py`                  — web interface (Streamlit + Matplotlib)
- `train_and_evaluate.py`   — 5-run evaluation, per-class report, charts & tables → `/outputs`
- `src/preprocessing.py`    — `Preprocessor` class (text cleaning)
- `src/data_loader.py`      — loads dataset (all genres by default), maps types, applies urgency rubric
- `src/classifier.py`       — `TextClassifier` class (TF-IDF + Logistic Regression + keyword explanation)
- `src/priority.py`         — `PriorityQueue` class (`heapq`)
- `src/evaluation.py`       — `Evaluator` class (metrics, confusion matrix, class distribution)
- `tests/test_core.py`      — unit tests (`unittest`, zero extra dependencies)
- `data/`                   — dataset files

## Limitation
The dataset has no native urgency labels. Urgency is derived from a documented rubric in `src/data_loader.py` (base urgency per type + critical/high keyword escalation).
