# Media Catalog Intelligence

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![rapidfuzz](https://img.shields.io/badge/rapidfuzz-record%20linkage-6250d6)](https://github.com/maxbachmann/RapidFuzz)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**A reproducible data-quality and integration pipeline for two movie sources (TMDB + IMDb) with no
shared identifier, built under the TDQM (Total Data Quality Management) framework.**

The goal is not to "join two CSVs": it is to **integrate them in a defensible, auditable way**,
producing a master catalog (`movie_master`) where every value keeps the trace of which source
provided it, carries a quality score, and is flagged when the sources contradict each other.

**🇬🇧 English (this page) · [🇲🇽 Versión en español](README.md) · [📄 Full technical report (47 pp., Spanish)](docs/Reporte_Final.pdf)**

---

## Results at a glance

| | |
|---|---|
| **970,862** input records (946,460 TMDB + 24,402 IMDb) | **19,862** strong matches · mean `linkage_score` **99.6** |
| **83 %** of IMDb reconstructed **with no shared identifier** | **971** cases isolated for human review (probable + manual) |
| **No imputation** of budget/revenue · outliers flagged, not dropped | Traceability and *Data Quality Score* **at the field level** |
| Models **with no leakage** (5-fold CV): profitability **ROC-AUC 0.93**, revenue **R² 0.93** | **5** business questions answered · **TDQM** framework |

---

## The problem

Streaming platforms, distributors, and studios make financial and marketing decisions on metadata
that lives scattered across different sources. Those sources:

- use **proprietary identifiers** that are not comparable (numeric `tmdb_id` vs. `/title/tt…/` paths),
- name fields differently (`Generes`, `Plot Kyeword`) and with **data-entry errors**,
- store the same attribute in **heterogeneous formats** (`"2 hours 27 minutes"`, `"142"`, `"not-released"`),
- carry systematic issues: **90 % of IMDb years** are stored with a negative sign; the `Run Time`
  field in IMDb is contaminated with budgets and ratings.

A pandas `merge` solves none of this.

---

## The pipeline

```mermaid
flowchart TD
    A["TMDB · 946k records"] --> P
    B["IMDb · 24k records"] --> P
    P["1 · Profiling<br/>per-source quality diagnosis"] --> C
    C["2 · Intra-source cleaning<br/>text · date · runtime · money · genres"] --> F
    F["3 · Record linkage + Golden Record<br/>cascade matching · linkage_score"] --> Q
    Q["4 · Outliers + audit<br/>IQR · Isolation Forest · flags"] --> R
    R["5 · Analysis<br/>models · recommender · rankings"]
    F --> M[("movie_master.csv<br/>traceable master catalog")]
    R --> O["40+ CSVs · 30+ figures"]
```

| Step | Module | Output |
|------|--------|--------|
| 1. **Profiling** and per-source diagnosis | `perfilado.py` | per-column quality report, source-specific diagnostics |
| 2. **Cleaning** per field type (text, date, runtime, money, counts, genres) | `limpieza.py` | `tmdb_clean.csv`, `imdb_clean.csv` |
| 3. Probabilistic **record linkage** + **Golden Record** | `fusion.py` | `movie_master.csv`, match-audit files |
| 4. **Post profiling + outliers + audit** | `analisis_calidad.py` | `movie_master.csv` with flags, `audit_checks.csv` |
| 5. **Analysis**: queries, models, recommender, rankings, conclusions | `analisis.py` + `consultas_*.py` | 40+ CSVs and 30+ figures |

### Cascade record linkage

The heart of the project: reconstructing which IMDb movie maps to which TMDB movie **without a shared
identifier**, in a traceable and conservative way.

```mermaid
flowchart TD
    S["Candidate pairs<br/>blocked by (initial, year)"] --> E1{"Exact match<br/>normalized title + year"}
    E1 -->|yes| G["Composite linkage_score<br/>title 60% · year 25% · runtime 10% · genre 5%"]
    E1 -->|no| E2{"Exact title<br/>year tolerance ±1"}
    E2 -->|yes| G
    E2 -->|no| E3{"Fuzzy matching<br/>rapidfuzz · token_set_ratio"}
    E3 -->|yes| G
    E3 -->|no| X["no match"]
    G --> D{"score ≥ 90?"}
    D -->|strong_match| FU["Greedy 1-to-1 fusion"]
    D -->|probable / manual_review| EV["Persisted as evidence<br/>NOT merged"]
```

Blocking by `(first letter, year)` shrinks the comparison from **~946k × 24k** to something tractable.
The `linkage_score` is renormalized by the available signals and resolved **greedy 1-to-1**.

### Design decisions

- **`budget` and `revenue` are never imputed.** An imputed value would contaminate the models and
  rankings. Rule: *operational accuracy > cosmetic completeness.*
- **A financial zero is treated as missing** (`zero_as_missing`): $0 of budget does not mean the movie
  was free, it means the value was not reported.
- **Outliers are not removed**, they are flagged (univariate IQR + multivariate Isolation Forest).
- **Field-level traceability** (`source_trace`, `source_count`) and **conflict flags** when TMDB and
  IMDb disagree on runtime, rating, year, or genre.
- **Per-record Data Quality Score**: weighted mean of completeness, validity, consistency, uniqueness,
  and traceability.
- **Models with no temporal leakage**: predictors are restricted to pre-release information;
  `popularity` and `vote_count` are dropped as post-release signals (near-proxies of the target) that
  would inflate metrics without supporting a real investment decision.

---

## Results

- **946,460** TMDB records + **24,402** IMDb → unified master catalog.
- **19,862** strong matches (`strong_match`); mean `linkage_score` **99.6**.
- IMDb match rate: **83 %**, reconstructed by similarity with no shared identifier.
- `733` *probable* + `238` *manual review* isolated for human review.
- Predictive models **with no temporal leakage**, trained **only on features available before
  release** (budget, runtime, year) and evaluated with **5-fold cross-validation**:
  - Profitability — RandomForest: **ROC-AUC 0.925 ± 0.001** (accuracy 0.860; baseline 0.500;
    logistic regression 0.589, the signal is non-linear).
  - Revenue (log1p) — RandomForest: **R² 0.931 ± 0.003** (Ridge 0.811; baseline 0.000).

  Budget is the dominant predictor. Adding popularity and vote count (post-release signals) raised
  the figures by only ~0.06 ROC-AUC / ~0.03 R², so they are excluded as data leakage. Figures are
  reproducible via the pipeline in `outputs/model_*_results.csv`.
- Content recommender: TF-IDF (genres + keywords + overview) + cosine NearestNeighbors.
- **5 business questions answered**: profitability prediction, revenue estimation, recommendation,
  strategic genre ranking for investment, and marketing prioritization.

---

## Stack

Python 3.11 · pandas · NumPy · scikit-learn · rapidfuzz · matplotlib

---

## How to run

```bash
pip install -r requirements.txt
python main.py                # full pipeline
python main.py --step 1-3     # profiling → fusion only
python main.py --from 4       # from outliers/audit (assumes previous steps done)
```

The source CSVs are **not included** (`movies.csv` exceeds GitHub's 100 MB limit). Download them and
place them in `data/`; the pipeline detects them by name:

| Source | Accepted names |
|--------|----------------|
| TMDB | `movies.csv` · `tmdb_movies.csv` · `movies_metadata_cleaned_1900_2025.csv` |
| IMDb | `25k IMDb movie Dataset.csv` · `25k_imdb_movie_dataset.csv` · `imdb_movies.csv` |

Results are written to `outputs/` (CSV) and `figures/` (PNG), created automatically.

---

## Structure

```
├── main.py                   # single entry point
├── config.py                 # paths, thresholds, constants
├── utils.py                  # I/O, normalization, and plotting helpers
├── perfilado.py              # step 1
├── limpieza.py               # step 2
├── fusion.py                 # step 3 — record linkage + Golden Record
├── analisis_calidad.py       # step 4 — outliers + audit
├── analisis.py               # step 5 — models, recommender, conclusions
├── consultas_tmdb.py         # 5 TMDB-only queries
├── consultas_imdb.py         # 5 IMDb-only queries
├── consultas_multifuente.py  # 10 integrated queries
└── docs/Reporte_Final.pdf    # full technical report
```

---

## Authorship

Final project — *Data Quality and Preprocessing*, Data Science, UNAM (IIMAS).
Team: Ashley Yael López Espinoza · Denzel Gael Cruz Prieto · Gustavo Mier Basilio ·
Pedro Manuel Cardón Carrillo · Salma Annette Rodríguez Muñoz.

Code under the [MIT](LICENSE) license.
