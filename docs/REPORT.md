NOVA Information Management School

Master in Data Science and Advanced Analytics — Data Science Specialisation

# Predicting online shopper purchase intent: an end-to-end MLOps system

Machine Learning Operations — Academic Year 2025/26

Christian Ozougwu (20250449) · João Cardoso (20240529)

June 2026

## 1. Introduction

E-commerce conversion is rare and costly to influence. In the Online Shoppers Purchasing
Intention dataset [1] (UCI; 12,330 browsing sessions, 17 features), only 15.5% of sessions end
in a purchase. A retailer able to predict, during or just after a session, whether a visitor intends to
buy can act on that prediction with a targeted discount, retargeting spend, or a live-chat
prompt, so the model has a clear owner and a measurable cost of error. The objective of this
project is to simulate the full process of deploying and operating such a model — data
validation, a feature store, experiment tracking with model versioning, explainability,
containerised serving, drift monitoring, and automated tests — delivered as a modular,
reproducible pipeline.

The central difficulty is class imbalance: a model that predicts "no purchase" for every
session is 84.5% accurate yet operationally useless, so accuracy is rejected as the headline
metric. Model selection therefore optimises F1 on the buyer class, which balances catching
buyers against over-flagging under imbalance, while the business-facing metric is recall on
the buyer class, because the costly error is failing to flag a buyer and so missing an
intervention. A success criterion was fixed before any modelling: ROC-AUC ≥ 0.90 and buyer
recall ≥ 0.70; both were met (Section 4.2). The engineering target was equally explicit —
every component is a separately runnable pipeline, the system reproduces identical results from
a pinned environment, and every MLOps component is delivered as a verifiable artifact.

## 2. Project planning

The work was scheduled as seven short sprints under an agile method, sequenced by dependency
so that each sprint produces a verified artifact the next one needs: data quality and the feature store first (nothing downstream is trustworthy without
them), then modelling and tracking, and finally the operational concerns of serving, drift, and
testing, which presuppose a working model.

Table 1: Sprint plan and outcome.

| Sprint | Focus | Outcome |
|---|---|---|
| 0 | Scaffold, raw data, EDA | Kedro project; data in `01_raw`; EDA notebook |
| 1 | Data unit tests, ingestion to Hopsworks | GX gate; 4 feature groups in the Hopsworks store |
| 2 | Clean, split, select, train | MLflow tracking and registry; SHAP |
| 3 | Serving, containers | FastAPI service in a Docker image |
| 4 | Data drift | Evidently seasonal drift report |
| 5 | Tests, orchestration | 39 tests; pipelines registered and runnable |
| 6 | Report, extensions | This report; Optuna and Kubernetes |

Each sprint ran the same loop — implement, run and verify, test, commit — which surfaced
integration faults early; Sprint 5, for instance, revealed that the registry model could not be
loaded standalone, fixed by also exporting a portable on-disk copy. Two scope decisions framed
the architecture: Hopsworks is the single source of truth for features (a free account plus
gitignored credentials let the ingestion pipeline rebuild the store from the committed CSV, so it
is reproduced exactly), and Spark was kept out of scope for a single-machine proof of
concept, with its place in a scaled deployment costed in Section 5.

## 3. Methodology

The system is built as a set of modular Kedro pipelines on the Kedro data-layer convention.
Each runs on its own with `kedro run --pipeline=<name>` or as one chain, and every dataset
passes through the Kedro catalog, so no node carries a hardcoded path; the full catalogue and
the Feature/Training/Inference (FTI) composition are documented in Appendix D.

### 3.1 Data quality and the feature store

Raw data is not trusted implicitly: the `data_unit_tests` pipeline defines a Great Expectations
suite (column presence, the buyer-ratio sanity range, value bounds on every numeric feature —
with the top feature `PageValues` tightened to a realistic ceiling — and the closed value sets
for `Month`, `VisitorType`, and `SpecialDay`), and a gate node halts the pipeline on any
violation. The `ingestion` pipeline then engineers per-row features and promotes them to
Hopsworks as four subject feature groups (page engagement, behaviour rates, context, target;
Figure C.1). A downstream model reads a Feature View — the Gold layer joining the four groups
(Figure C.2). Feature engineering runs per row, before any split, so it cannot leak; it adds
`is_holiday_season`, `total_pages`, `total_duration`, `avg_duration_per_page`, `has_page_value`,
and `product_depth_bin`, all motivated by Section 4.1.

### 3.2 Cleaning, splitting and leakage control

`data_cleaning` reads the Feature View and one-hot encodes all nominal categoricals (`Month`,
`VisitorType`, and the integer-coded `OperatingSystems`/`Browser`/`Region`/`TrafficType`).
`data_split` makes a stratified 80/20 train-test split at a fixed seed, holding the 15.5% buyer
ratio in both folds. Leakage is controlled structurally: the one-hot encoder's only learned
state is the category vocabulary — a closed, GX-validated value set carrying no test-label
information — while the transform that learns from feature *distributions*, the scaler, is
wrapped inside a scikit-learn `Pipeline` with the classifier and so is fitted on the training
fold alone. The test set is evaluated exactly once (Section 4.2), and bundling the scaler inside
the model removes training-serving skew.

### 3.3 Model selection, training and tracking

`model_selection` compares Logistic Regression, Random Forest, and Gradient Boosting by 5-fold
stratified cross-validated F1 on the training set only, cross-validating the same
preprocessing-plus-model pipeline used for the final fit; imbalance is handled with
`class_weight='balanced'`. `model_train` fits the champion, evaluates it once on the test set,
and records parameters, metrics, and the model to MLflow through `kedro-mlflow`. The champion is
registered as `online_shoppers_champion` (each re-run creates a new version), and a quality gate
halts promotion unless the pre-registered targets hold.

## 4. Evaluation and explainability

### 4.1 Data exploration

Two findings from the exploratory analysis (notebook `01_eda.ipynb`) shaped the modelling
(Figure 1). First, conversion is strongly seasonal: the buyer rate climbs from 1.6% in February
to 25.4% in November against a 15.5% average — a recurring shift that grounds a drift study.
Second, `PageValues` separates the classes
cleanly: buyers average 27.26 against 1.98 for non-buyers, a 14-fold gap, making it the
strongest single predictor (foreshadowing Section 4.3); the seasonality is a genuine,
business-attributable source of drift.

![EDA overview](eda_overview.png){ width=5.4in }

Figure 1: (a) Buyer rate by month rises from 1.6% (February) to 25.4% (November); (b)
`PageValues` distribution by outcome (log count) — buyers sit far to the right: a seasonal
target and a single dominant, well-separated feature.

### 4.2 Model performance

Random Forest leads the cross-validated selection (Table 2) and is chosen as champion; its
held-out performance (Table 3) is computed once on the 20% test set.

Table 2: Cross-validated selection (5-fold stratified F1, training only). Table 3: champion test set.

| Candidate | CV F1 | | Metric | Value |
|---|---|---|---|---|
| Logistic Regression | 0.646 | | F1 (buyers) | 0.673 |
| Gradient Boosting | 0.662 | | Recall (buyers) | 0.770 |
| Random Forest (champion) | 0.682 | | ROC-AUC | 0.923 |
| | | | Precision (buyers) | 0.598 |
| | | | Accuracy | 0.884 |

The test F1 (0.67) tracks the cross-validated 0.68 and ROC-AUC is 0.92 — no overfitting. Both
pre-registered targets are met (ROC-AUC ≥ 0.90, recall ≥ 0.70): the model recovers 77% of true
buyers against a 15.5% base rate, at a precision usable for a low-cost intervention.

### 4.3 Explainability and model governance

Because the champion is a Random Forest, which trades a linear model's transparency for
accuracy, interpretability is recovered post-hoc with three complementary views, supporting the
governance triad of accountability, trust, and compliance. Globally, a SHAP [3] `TreeExplainer`
summary (Figure 2) ranks `PageValues` first, with the engineered `has_page_value` and the
seasonal features next; a model-agnostic permutation importance (Appendix B, Figure B.1)
independently confirms this ranking. Locally, a SHAP waterfall for a single high-probability
buyer (Appendix B, Figure B.2) decomposes one prediction from the base rate to its score — the
per-instance view an auditor inspects. The model keys on value-bearing, engagement-rich
sessions, as the EDA predicted, and the engineered features add real signal.

![SHAP summary plot](shap_summary_plot.png){ width=4.0in }

Figure 2: Global SHAP summary (buyer class). `PageValues` dominates buyer probability, with the
engineered `has_page_value` and seasonal features next — confirming the EDA signal.

### 4.4 Data drift monitoring

To test whether a production batch has drifted from the training data, the `data_drift` pipeline
simulates a shift using the dataset's own seasonality: it compares a low-season reference batch
against a holiday-rush current batch with an Evidently `DataDriftPreset` (Wasserstein distance
for numerics, Jensen-Shannon for categoricals). The shift is a covariate shift — P(X) moves
across seasons while P(Y|X) is assumed stable (true concept drift needs fresh labels, left as
future work). It reports 10 of 21 columns drifted (share ≈ 0.48), the
largest shifts in `SpecialDay`, browsing depth/duration, and — most consequentially —
`PageValues`, the model's most important feature. The seasonal distribution diverges exactly
where the model is most sensitive, a clear *risk* of silent degradation (the input shifts even
if the performance hit cannot be measured without fresh labels); the report is
emitted as a versioned MLflow artifact (Appendix B, Figure B.4) ready to drive an automated
retraining trigger. A companion `drift_simulation` pipeline (Appendix D) injects a controlled
shift and confirms the quality gate then blocks promotion (recall collapses to 0.03), closing
the monitoring loop.

## 5. Production readiness, risks and mitigations

The champion is served by a FastAPI application (`/predict`, `/health`, `/ready`) shipped as a
non-root `python:3.12-slim` Docker image, and was verified end to end (batch inference and the
live API return identical scores for the same session — no training-serving skew; Appendix E).
As a proof of concept, several shortcuts were taken deliberately to keep it reproducible; Table
4 states the main risks and their mitigations.

Table 4: Production risks and mitigations.

| Risk | Mitigation |
|---|---|
| Pandas will not scale past single-machine memory | The Kedro catalog abstracts I/O, so swapping `pandas.ParquetDataset` for `spark.SparkDataset` is a config change, not a rewrite |
| Seasonal drift degrades accuracy silently (Section 4.4) | The drift CSV feeds a prototype conditional retraining flow (`flow_retrain_on_drift`, Appendix E) |
| No live monitoring of prediction quality | MLflow-logged production metrics plus a dashboard; the surface already exists |
| Serving API has no authentication or rate limiting | API gateway / token auth on a private network |
| Training-serving skew | One shared feature schema + the scaler bundled inside the model |

## 6. Creative extensions

Several components go beyond the required surface; all are isolated, so the core pipelines
reproduce identical results with or without them (technical detail in Appendix E).

### 6.1 Drift simulation and automated retraining

Beyond detecting seasonal drift (Section 4.4), the `drift_simulation` pipeline injects a
controlled covariate shift and shows the quality gate then blocks promotion — recall collapses
from 0.77 to 0.03, so the degraded model is never shipped. A prototype Prefect flow,
`flow_retrain_on_drift`, sketches a conditional retraining loop: it runs the `data_drift` check
and, when the drifted-column share crosses a threshold (0.40), triggers a full retrain
(`production_full_train_process`) — a conditional that Kedro's static DAG cannot express on its
own. It is a callable flow, not a deployed schedule.

### 6.2 Kubernetes deployment with autoscaling

Three manifests deploy two replicas behind a load-balancing Service with a
HorizontalPodAutoscaler (2→6 replicas at 60% CPU), motivated by the seasonal spikes the drift
study reveals. The HPA was configured and verified reading CPU from metrics-server at two
replicas on Docker Desktop (both pods `Ready`, `/predict` served through NodePort); scale-out
under load was not tested (Appendix E).

### 6.3 Operability

A persisted-encoder batch path removes a real source of serving skew, model selection logs
nested MLflow runs for a navigable comparison, and a Streamlit panel (Appendix G) plus
`docker compose` bring the whole stack (API + MLflow + control panel) up together.

### 6.4 Optuna hyperparameter search

Finally, `model_optimisation` tunes the champion with a seeded TPE search [2] (Appendix B,
Figure B.3), lifting CV F1 from 0.682 to 0.691. The gain is small — the binding constraint is
signal saturation, not hyperparameters — so the champion keeps the fixed CV-selected
configuration; Optuna is a transparent, optional refinement.

## 7. Conclusion

This project delivers an end-to-end MLOps system — data validation, feature store, experiment
tracking, explainability, serving, and drift monitoring — as separately runnable, reproducible
components. The Random Forest champion reaches a test ROC-AUC of 0.923
and recovers 77% of true buyers, meeting both pre-registered targets with no overfitting, and
SHAP confirms `PageValues` as the dominant driver with the engineered features adding real
signal. The seasonal drift study flags 10 of 21 features drifting, including the most important
one, making the *risk* of silent degradation concrete and motivating the gate that blocks a
degraded retrain. The model is served behind FastAPI and Docker and deployed live to Kubernetes
with a configured HPA (metrics verified; scale-out not load-tested), while Optuna points honestly
to signal saturation rather than a tuning deficit. The main limitations — a single static dataset and seed (no confidence intervals), a
drift study over historical slices rather than a live future batch, and autoscaling checked under
synthetic load — define the future work: wiring the drift trigger into CI/CD, load-testing the
autoscaler, migrating feature I/O to Spark, and calibrating the decision threshold to the
retailer's intervention cost.

## References

[1] C. O. Sakar, S. O. Polat, M. Katircioglu, and Y. Kastro, "Real-time prediction of online
shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks,"
*Neural Computing and Applications*, vol. 31, no. 10, pp. 6893–6908, 2019. Dataset: UCI ML
Repository.

[2] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A next-generation
hyperparameter optimization framework," in *Proc. 25th ACM SIGKDD*, 2019, pp. 2623–2631.

[3] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in
*Advances in Neural Information Processing Systems*, vol. 30, 2017.

\newpage

## Appendix A: Data dictionary

### Raw features

UCI Online Shoppers Purchasing Intention [1]; 12,330 sessions. Durations are in seconds;
`BounceRates`/`ExitRates`/`PageValues` are the corresponding Google Analytics metrics for the
pages visited in the session.

| Feature | Type | Description | Range / values |
|---|---|---|---|
| `Administrative` | int | # administrative pages visited | 0–27 |
| `Administrative_Duration` | float (s) | time on administrative pages | 0–3 399 |
| `Informational` | int | # informational pages visited | 0–24 |
| `Informational_Duration` | float (s) | time on informational pages | 0–2 549 |
| `ProductRelated` | int | # product-related pages visited | 0–705 |
| `ProductRelated_Duration` | float (s) | time on product-related pages | 0–63 974 |
| `BounceRates` | float | avg GA bounce rate of pages visited | 0–0.2 |
| `ExitRates` | float | avg GA exit rate of pages visited | 0–0.2 |
| `PageValues` | float | avg GA page value of pages before a transaction | 0–361.8 |
| `SpecialDay` | float | closeness of the visit to a special day (e.g. Mother's Day) | {0, 0.2, 0.4, 0.6, 0.8, 1.0} |
| `Month` | categorical | month of the session | 10 levels (Feb–Dec; no Jan/Apr) |
| `OperatingSystems` | categorical (int-coded) | visitor operating system | 1–8 |
| `Browser` | categorical (int-coded) | visitor browser | 1–13 |
| `Region` | categorical (int-coded) | visitor's geographic region | 1–9 |
| `TrafficType` | categorical (int-coded) | traffic source | 1–20 |
| `VisitorType` | categorical | visitor type | New_Visitor, Returning_Visitor, Other |
| `Weekend` | boolean | session occurred on a weekend | True / False |
| `Revenue` | boolean | target — session ended in a purchase | True / False (15.5% True) |

### Engineered (model-independent) features

Added by the `ingestion` pipeline, before any split (Section 3), so they cannot leak.

| Feature | Type | Definition |
|---|---|---|
| `total_pages` | int | `Administrative + Informational + ProductRelated` |
| `total_duration` | float (s) | sum of the three page-type durations |
| `avg_duration_per_page` | float (s) | `total_duration / total_pages` (0 when no pages) |
| `has_page_value` | binary | 1 if `PageValues > 0`, else 0 |
| `product_depth_bin` | int | binned `ProductRelated` depth (browsing intensity) |
| `is_holiday_season` | binary | 1 if `Month ∈ {Nov, Dec}` — the split key for the seasonal drift study |
| `month_num` | int | numeric month (helper for ordering; dropped before modelling) |

\newpage

## Appendix B: Additional figures

![Permutation importance](permutation_importance_plot.png){ width=4.3in }

Figure B.1: Permutation importance on the test set (mean F1 drop ± std when a feature is
shuffled): a model-agnostic method independently confirms the SHAP ranking — `pagevalues` and
`has_page_value` dominate.

![SHAP local explanation](shap_local_plot.png){ width=4.3in }

Figure B.2: Local SHAP waterfall for one predicted buyer — the per-session "why": high
`pagevalues` and `has_page_value` push this session from the base rate to a confident buyer score.

![Optuna hyperparameter importance](optuna_importance_plot.png){ width=4.1in }

Figure B.3: Optuna hyperparameter importance. Leaf size (`min_samples_leaf`) dominates, ahead of
tree depth — the parameters that control how finely the forest splits the `PageValues` signal
without overfitting.

![Data drift report](data_drift_report.png){ width=5.2in }

Figure B.4: Evidently drift report, low-season reference vs holiday-rush current (Section 4.4).
10 of 21 columns drift, including `PageValues`, so monitoring must gate promotion — which it does.

\newpage

## Appendix C: Hopsworks feature store

The feature store is Hopsworks (free tier): the `ingestion` pipeline writes four subject feature
groups, and a Gold Feature View joins them for model training. The groups are HUDI-backed and
online-enabled, but the serving layer loads the exported model and its feature schema directly
rather than retrieving features from the Hopsworks online store.

![Hopsworks feature groups](hopsworks_feature_groups.png){ width=3.4in }

Figure C.1: The four subject feature groups in the Hopsworks store — `online_shoppers_target`,
`_context`, `_behaviour_rates`, `_page_engagement` — each HUDI-backed and online-enabled (v1).

![Hopsworks Feature View provenance](hopsworks_provenance.png){ width=5.4in }

Figure C.2: Provenance of the Gold `online_shoppers_fv` Feature View: the four feature groups are
joined into the view, which in turn materialises the training dataset.

\newpage

## Appendix D: Pipeline catalogue

The pipelines follow the FTI architecture (the pipeline that *writes* features is separate from
those that *read* them). `kedro run` with no `--pipeline` runs `training_pipeline` (reads the
Feature View; no re-upload); run `feature_pipeline` when the data changes.

| Pipeline | Role |
|---|---|
| `data_unit_tests` | Great Expectations gate; halts on bad data |
| `ingestion` | Engineer features; promote the 4 subject feature groups to Hopsworks |
| `data_cleaning` | Read the Gold Feature View; one-hot all nominal categoricals |
| `data_split` | Stratified train-test split; test set held until final eval |
| `model_selection` | Cross-validated champion selection on F1 |
| `model_train` | Train + quality gate + MLflow registry + SHAP (gated) |
| `model_predict` | Batch inference on the test set |
| `split_data` + `data_drift` | Seasonal windows → Evidently drift report; composite `drift_pipeline` |
| `drift_simulation` | Inject covariate drift → report changes + gate blocks promotion |
| `model_optimisation` | Optuna hyperparameter search (isolated) |
| `preprocessing_batch` | Encode a fresh batch with the persisted encoder |
| `feature_pipeline` / `training_pipeline` / `inference_pipeline` | FTI composites |
| `production_full_train_process` / `..._prediction_process` | Full from-scratch composites |

### Tests

The project is tested with pytest at three levels — node unit tests (cleaning, split, drift,
batch encoding, optimisation, drift-simulation), the serving API through a FastAPI `TestClient`
(health, readiness, predict, and the 422 guards), and a registry test asserting every pipeline
is registered and constructable — `data_drift` consumes `split_data` outputs, so its
self-contained run is the `drift_pipeline` composite — 39 tests in all; `ruff` lints `src/` clean.

\newpage

## Appendix E: Containers, serving and orchestration

### Serving

A FastAPI app loads the portable champion model (no absolute paths, so it runs identically in a
clone or container) and exposes `/predict`, `/health`, `/ready`. Core (continuous/binary)
features are required — a missing one returns HTTP 422 rather than zero-filling into an invalid
prediction; absent one-hot dummies default to 0. Because `PageValues` and `has_page_value` are
required inputs, real-time scoring depends on those session analytics being available first;
otherwise the model runs in batch / near-real-time mode. Notebook `03_inference.ipynb` shows
batch and real-time inference returning identical scores for the same session (no
training-serving skew).

### Containers

`serving/Dockerfile` builds a lean, non-root inference image (818 MB); the multi-stage
`Dockerfile.train` builds the full Kedro stack (a builder stage compiles sdist-only dependencies;
the slim runtime ships no compiler). `docker compose up` brings up three services — `serving`
(API), `streamlit` (control panel), and `mlflow` (tracking UI) — on one network, the Streamlit
page reaching the API by service name.

### Kubernetes

`serving/k8s/` holds a Deployment (2 replicas, liveness/readiness probes, CPU requests), a
NodePort Service, and a HorizontalPodAutoscaler (2→6 replicas at 60% CPU); live validation
evidence is in `serving/k8s/deployment_evidence.txt`.

### Orchestration

Kedro orders nodes within a pipeline; `prefect_flows.py` orchestrates pipelines between each
other, including `flow_retrain_on_drift`, which runs the `data_drift` check and, when the
drifted-column share exceeds 0.40, triggers a full retrain (`production_full_train_process`) —
Kedro's static DAG cannot express this conditional, which is why Prefect owns it. The flow is
callable but not yet deployed on a schedule or worker. Dependencies are pinned in
`pyproject.toml` and locked in `uv.lock` (uv-native); the MLflow model also carries a
`conda.yaml`/`requirements.txt` *manifest* of its environment (scikit-learn 1.5.2 pinned
consistently across model, serving image, and project lock).

\newpage

## Appendix F: Package versions

Reproduce with `uv sync` (or `pip install -r requirements.txt`) `&& kedro run`. A
clean-environment install was verified to reproduce the results exactly (`model_predict` scores
the 1,000-row batch and predicts 203 buyers).

| Package | Version | Package | Version |
|---|---|---|---|
| kedro | 1.3.1 | shap | 0.52.0 |
| kedro-mlflow | 2.0.2 | evidently | 0.7.21 |
| mlflow | 3.11.1 | great-expectations | 1.16.1 |
| scikit-learn | 1.5.2 | optuna | 4.8.0 |
| pandas | 2.3.3 | fastapi | 0.136.0 |
| numpy | 2.3.5 | uvicorn | 0.44.0 |
| prefect | 3.7.6 | kedro-viz | 12.4.0 |
| streamlit | 1.58.0 | hopsworks | 5.0.0 |

\newpage

## Appendix G: Streamlit control panel

A thin Streamlit front-end runs and inspects the project from the browser (the `streamlit`
service under `docker compose`, or `streamlit run streamlit/00_home_page.py`). Its pages browse
the data catalog, embed the MLflow UI and the kedro-viz DAG, run any pipeline, and score a
session live against the serving API.

![Streamlit data catalog](streamlit_data_catalog.png){ width=4.6in }

Figure G.1: The Data Catalog page — the Hopsworks feature store (the four feature groups, read
live from the manifest) above the local Kedro data-layer datasets.

![Streamlit online-prediction page](streamlit_online_prediction.png){ width=4.6in }

Figure G.2: The Online-Prediction page (under `docker compose`): a client of the serving API that
reaches it by service name and scores a single session live from the entered features.

\newpage

## Appendix H: Installation and how to run

```bash
# 1. Clone and create the exact locked environment (uv-native; pip fallback available).
git clone <repo> && cd team-project
uv sync                       # or: pip install -r requirements.txt

# 2. Hopsworks credentials (gitignored) — a free account rebuilds the feature store.
#    conf/local/credentials.yml:
#      hopsworks: {api_key: "<key>", project: "<project>"}

# 3. Run the pipeline. `kedro run` defaults to the training pipeline (reads the store);
#    run the feature pipeline first when the data changes.
kedro run --pipeline=feature_pipeline     # validate + ingest -> Hopsworks
kedro run                                 # = training pipeline (reads the Feature View)

# 4. Tests and lint.
pytest && ruff check src/

# 5. Full stack (prediction API + Streamlit panel + MLflow UI) in containers.
docker compose up --build
#  Streamlit http://localhost:8501 · MLflow http://localhost:5000 · API http://localhost:8000/docs
```
