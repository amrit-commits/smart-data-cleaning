# Smart Data Cleaning & Anomaly Detection System

An automated data quality pipeline that takes a messy tabular dataset and returns a cleaned
version plus an auditable report explaining what it changed and why.

Four stages, each solving a different failure mode of real-world data:

| Stage | Problem | Method |
|---|---|---|
| Duplicate detection | The same record entered twice, sometimes with typos | MD5 row hashing + character n-gram TF-IDF with cosine similarity |
| Missing value imputation | Blank cells that break downstream models | `KNNImputer` on standard-scaled features, mode fill for categoricals |
| Anomaly detection | Corrupted entries and statistical outliers | `IsolationForest` with per-row explanations |
| Quality reporting | "Is this data usable?" has no answer | 0–100 score across four weighted dimensions, exported as JSON + HTML |

Everything is exposed through a CLI and an interactive Streamlit dashboard.

---

## Results on the bundled dataset

Run against `data/raw/messy_customers.csv` — 5,000 rows with deliberately injected
duplicates, missing values and corrupted records. Because the corruption is injected by a
script, an answer key exists and the anomaly detector can be scored honestly.

| Metric | Value |
|---|---|
| Rows in → out | 5,000 → 4,620 |
| Exact duplicates removed | 100 rows |
| Near duplicates removed | 280 rows across 278 clusters |
| Missing cells | 2,530 (3.89%) |
| Cells imputed | 2,350 |
| Imputation quality | scaled MAE 0.55 sd, macro R² 0.376 |
| Anomalies flagged | 93 (2.01%) |
| **Anomaly precision / recall / F1** | **0.892 / 0.912 / 0.902** |
| Overall quality score | 95.6 / 100 |

Reproduce it:

```bash
python scripts/generate_sample_data.py --rows 5000
python main.py --input data/raw/messy_customers.csv \
               --id-columns customer_id \
               --truth-file data/raw/messy_customers_answer_key.csv
```

> The bundled dataset is **synthetic**. It exists so the pipeline can be validated against
> known ground truth, which is not possible with an unlabelled real dataset. Point the CLI
> at any CSV to run it on real data.

---

## Quick start

```bash
git clone <your-repo-url>
cd smart-data-cleaning

python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/generate_sample_data.py --rows 5000   # create the demo dataset
python main.py --input data/raw/messy_customers.csv --id-columns customer_id
streamlit run app.py                                 # interactive dashboard
pytest -q                                            # 25 tests
```

---

## How each stage works

### 1. Duplicate detection — `src/duplicate_detection.py`

**Exact duplicates.** Every row is normalised (lowercased, punctuation stripped, whitespace
collapsed) and hashed. Rows sharing a digest are identical after normalisation, so
`" Delhi "`, `"DELHI"` and `"Delhi"` collapse to the same key. Hashing makes this O(n)
instead of O(n²) pairwise comparison.

**Near duplicates.** `"Rahul Sharma / rahul@gmail.com"` and
`"Rahul Sharmaa / rahul@gmial.com"` hash differently but are obviously the same person. To
catch these, the text columns of each row are concatenated, vectorised with **character
n-gram TF-IDF** (`char_wb`, 2–4 grams) and compared by **cosine similarity**. Character
n-grams are used rather than word tokens because they degrade gracefully under typos — a
single transposed letter changes only a few of the n-grams.

The naive version of this is an n × n similarity matrix, which is 25 million cells at 5,000
rows and unusable beyond that. Instead:

1. A sparse `NearestNeighbors` index with `metric="cosine"` retrieves the top-k most similar
   rows per record — a **blocking** step that reduces the candidate set from n² to n·k.
2. Only those candidate pairs are scored against the similarity threshold.
3. Surviving pairs are merged into clusters with **union-find**, so that A≈B and B≈C place
   A, B and C in one cluster without ever comparing A to C directly.

Rows already caught by hashing are excluded before the fuzzy pass, so the two counts don't
double-report the same records.

### 2. Missing value imputation — `src/imputation.py`

`KNNImputer` finds the k most similar complete rows using nan-aware Euclidean distance and
fills each gap with a distance-weighted mean of those neighbours. Unlike a global mean fill,
this preserves relationships between columns — a high-tenure, high-spend customer gets a
high imputed transaction count.

Because KNN is distance-based, features are standard-scaled before imputation and the
scaling is inverted afterwards so output stays in original units. Integer columns are
rounded back to integers. Columns above 60% missing are dropped rather than fabricated.
Categorical columns get a mode fill.

**Imputation quality is measured, not assumed.** A random 10% of *known* values is masked,
imputed, and scored against the truth. Metrics are reported per column and in standard
deviations, so a rupee column and a 1–10 satisfaction score are comparable. Corrupted rows
(beyond 6 robust SDs) are excluded from the evaluation sample — reconstructing `age = 999`
is the anomaly detector's job, not the imputer's, and scoring it there would be measuring
the wrong thing.

### 3. Anomaly detection — `src/anomaly_detection.py`

`IsolationForest` builds an ensemble of random binary trees. At each node it picks a random
feature and a random split point; points isolated in very few splits are, by construction,
far from the bulk of the data. Average path length across the forest becomes the anomaly
score. No labels needed, no distance matrix, O(n log n).

Two additions on top of raw sklearn output:

- The signed `decision_function` is rescaled to an intuitive **0–100 anomaly score**.
- Every flagged row gets a **reason string** naming the features furthest from the column
  median in robust (median/MAD) z-score units — e.g.
  `monthly_spend (87420.00, z=+41.3); transactions (612, z=+38.9)`. A flag nobody can
  investigate is a flag nobody will act on.

Anomalies are flagged, not deleted, by default. `--remove-anomalies` opts into deletion.

### 4. Quality reporting — `src/quality_report.py`

A single 0–100 score blended from four dimensions:

| Dimension | Weight | Measures |
|---|---|---|
| Completeness | 35% | Share of non-missing cells |
| Uniqueness | 30% | Share of rows that aren't exact or near duplicates |
| Validity | 25% | Share of rows not flagged as anomalous |
| Consistency | 10% | Share of text cells needing no whitespace/casing normalisation |

Consistency is a real measurement, not a dtype count: a cell counts as consistent when it
needs no whitespace clean-up *and* its casing matches the dominant style of its column. This
is what catches `" delhi "`, `"DELHI"` and `"Delhi"` coexisting in one column.

Output goes to a machine-readable JSON report and a standalone HTML report with no external
assets — safe to commit, email, or attach to a ticket.

---

## Usage

### CLI

```bash
python main.py --input data.csv                       # defaults
python main.py --input data.csv --id-columns customer_id email
python main.py --input data.csv --similarity 0.90 --contamination 0.05 --neighbors 7
python main.py --input data.csv --no-drop-fuzzy       # flag near-dupes but keep them
python main.py --input data.csv --remove-anomalies    # drop flagged rows
```

| Flag | Default | Purpose |
|---|---|---|
| `--similarity` | 0.85 | Cosine threshold for near duplicates |
| `--top-k` | 5 | Candidates compared per row in the blocking step |
| `--neighbors` | 5 | k for the KNN imputer |
| `--contamination` | 0.02 | Expected anomaly rate |
| `--n-estimators` | 300 | Trees in the Isolation Forest |
| `--truth-file` | — | CSV with `is_true_anomaly` for precision/recall scoring |

Supports CSV, TSV, Excel, JSON and Parquet input.

### Python API

```python
from src.config import PipelineConfig
from src.pipeline import DataCleaningPipeline

config = PipelineConfig(id_columns=["customer_id"])
config.duplicates.similarity_threshold = 0.90
config.anomaly.contamination = 0.03

pipeline = DataCleaningPipeline(config)
result = pipeline.run("data/raw/messy_customers.csv")

print(result.report["quality_score"])   # {'completeness': 96.1, ..., 'overall': 95.6}
print(result.anomaly_table.head())      # flagged rows, worst first, with reasons
pipeline.save_outputs(result, "reports")
```

### Dashboard

```bash
streamlit run app.py
```

Five tabs: **Column profile** (missing-value chart, formatting consistency),
**Duplicates** (similarity histogram, matched pairs, side-by-side row comparison),
**Missing values** (before/after per column, per-column imputation metrics),
**Anomalies** (interactive scatter, score distribution, flagged rows with reasons),
**Export** (cleaned CSV, JSON and HTML reports).

Thresholds are live controls in the sidebar — moving the similarity slider or the
contamination rate re-runs the pipeline, which makes tuning them a matter of looking rather
than guessing.

---

## Project structure

```
smart-data-cleaning/
├── app.py                            # Streamlit dashboard
├── main.py                           # CLI
├── requirements.txt
├── src/
│   ├── config.py                     # dataclass configs for every stage
│   ├── data_loader.py                # loading, type coercion, profiling
│   ├── duplicate_detection.py        # hashing + TF-IDF cosine + union-find
│   ├── imputation.py                 # KNN imputation + mask-and-score evaluation
│   ├── anomaly_detection.py          # Isolation Forest + explanations
│   ├── quality_report.py             # scoring + JSON/HTML export
│   └── pipeline.py                   # orchestration
├── scripts/
│   └── generate_sample_data.py       # messy dataset generator with answer key
├── tests/
│   └── test_pipeline.py              # 25 tests
├── data/raw/                         # input data (gitignored)
└── reports/                          # generated outputs (gitignored)
```

---

## Design notes

**Why the synthetic data has correlated columns.** The first version of the generator
produced independent random columns. KNN imputation scored **R² = −1.68** on it — worse than
a mean fill. That result was correct: KNN imputation works by exploiting inter-column
correlation, and there was none to exploit. The generator was rebuilt with a latent
"customer value" driver so spend, tenure, transaction count and satisfaction are genuinely
related (observed correlations of 0.75, 0.84 and −0.91 on uncorrupted rows), after which
macro R² rose to **+0.376**. The imputation metric was diagnosing bad *data*, not bad code.

**Why `age` still scores R² = −0.21.** Age is uncorrelated with the other features by
design, so KNN genuinely cannot beat a mean fill for it. The report shows per-column metrics
specifically so this stays visible instead of being averaged away. Knowing which columns an
imputer can't help with is more useful than a single flattering number.

**Why anomalies are flagged rather than dropped.** An outlier is not automatically an error.
A customer spending ₹80,000 a month may be the most valuable account in the table. The
pipeline surfaces and explains; the decision to delete stays with the analyst.

---

## Limitations

- Fuzzy matching compares concatenated text columns, so it works best when a record's
  identity lives in its text fields. Purely numeric tables fall back to all columns.
- Isolation Forest uses numeric features only; categorical anomalies (an impossible
  city/plan combination) are not detected.
- The blocking step means two near-duplicates can be missed if neither appears in the
  other's top-k neighbour list. Raising `--top-k` trades speed for recall.
- `contamination` sets the flagged proportion directly, so it needs tuning per dataset.

## Testing

```bash
pytest -q          # 25 tests
pytest -v          # verbose
```

Coverage includes hashing determinism, union-find transitivity, fuzzy detection on known
typo pairs, the claim that KNN beats mean fill on correlated data, Isolation Forest recall
on injected outliers, quality scoring edge cases, and two end-to-end pipeline runs.

## License

MIT
