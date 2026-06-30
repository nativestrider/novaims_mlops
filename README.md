# Online Shoppers Purchasing Intention — MLOps Pipeline

[![Powered by Kedro](https://img.shields.io/badge/powered_by-kedro-ffc900?logo=kedro)](https://kedro.org)

MSc MLOps capstone. An end-to-end, modular, reproducible Kedro pipeline that
predicts whether an e-commerce visitor will make a purchase (`Revenue`), using
the **Online Shoppers Purchasing Intention** dataset (UCI, ~12,330 rows,
~15.5 % buyers — imbalanced, so we report **recall on buyers / F1 / ROC-AUC**,
not accuracy).

## Pipelines (each runs independently or as the full chain)

| Pipeline | Requirement | What it does |
|---|---|---|
| `data_unit_tests` | #1 | Great Expectations gate; halts on bad data |
| `ingestion` | #1 | Per-row MIT features + promotes the **4 subject feature groups** to Hopsworks |
| `data_cleaning` | — | Reads the Gold **Feature View**; one-hot all nominal (encoder persisted) |
| `data_split` | — | Stratified train/test; test sealed until final eval |
| `model_selection` | — | Cross-validated champion selection (**F1**) |
| `model_train` | #2, #3 | Train + **quality gate** + MLflow registry + SHAP (registry/export gated) |
| `model_predict` | — | Batch inference (champion model) |
| `model_optimisation` | — | Optional Optuna HPO (stretch; isolated from the default run) |
| `data_drift` | #5 | Evidently drift report (natural seasonal drift) |
| `drift_simulation` | — | What-if: inject covariate drift → report changes + gate blocks promotion |

The pipelines follow the **FTI** (Feature / Training / Inference) architecture that Hopsworks
recommends — the pipeline that *writes* features to the store is separate from those that
*read* them, so training and inference never re-upload:

- **`feature_pipeline`** = `data_unit_tests + ingestion` — validate → engineer → **write** the 4
  feature groups to Hopsworks. Run only when the data/feature definitions change (the slow part).
- **`training_pipeline`** = `data_cleaning + data_split + model_selection + model_train` —
  **read** the Gold Feature View and train + gate + register. **This is what `kedro run` runs by
  default** (reads the store, no re-upload). Needs the persisted `feature_store_manifest`.
- **`inference_pipeline`** = `preprocessing_batch + model_predict` — score a fresh batch.

`production_full_train_process` (= feature + training) rebuilds everything from scratch incl. the
upload. `model_optimisation` and `data_drift` (with `split_data`) are runnable on their own.

## Quickstart (reproducible — full dataset committed)

The full dataset (`data/01_raw/online_shoppers.csv`, 12,330 rows) is committed
and is what the `online_shoppers_raw` catalog entry reads, so `kedro run`
reproduces the report's results out of the box. A 1,000-row stratified
**sample** (`data/01_raw/online_shoppers_sample.csv`, same ~15.5 % buyer ratio)
is also committed for a quick smoke run (see note below).

```bash
# 1. Install dependencies (uv-native: pyproject.toml + uv.lock are the source of
#    truth). `uv sync` reproduces the exact locked environment + installs the project.
#    Pip fallback: `pip install -r requirements.txt` (auto-generated from uv.lock).
uv sync

# 1b. Feature store: this project uses Hopsworks as the single source of truth for
#     features. Create a (free) account, then conf/local/credentials.yml (gitignored):
#       hopsworks: {api_key: "<key>", project: "<project>"}
#     See conf/README.md. The ingestion pipeline rebuilds the 4 subject feature
#     groups from the committed raw CSV, so a fresh account reproduces the result.

# 2. (First time only) initialise MLflow config — a committed conf/base/mlflow.yml
#    already provides a working default, so this is optional.
kedro mlflow init

# 3. `kedro run` (no --pipeline) runs the TRAINING pipeline by default:
#    data_cleaning -> data_split -> model_selection -> model_train (reads the Feature
#    View; NO re-upload). Run the feature pipeline first when the data changes:
kedro run --pipeline=feature_pipeline   # validate + ingest -> Hopsworks (when data changes)
kedro run                               # = training_pipeline (the default, reads the store)
# Full from-scratch chain (feature + training, incl. the upload):
kedro run --pipeline=production_full_train_process

# 4. Run a single pipeline in isolation (e.g. the data unit tests gate, or drift)
kedro run --pipeline=data_unit_tests
kedro run --pipeline=data_drift

# 5. Inspect experiments / models
mlflow ui            # http://127.0.0.1:5000
```

For a faster smoke run on the sample, point the `online_shoppers_raw` catalog
entry at `online_shoppers_sample.csv` instead (see `conf/base/catalog.yml`).

## Model serving (#4)

A FastAPI app loads the portable champion model (no absolute training paths, so
it runs identically in a clone or a container) and serves predictions.

```bash
# Build and run the container (loads data/06_models/champion_model + schema)
docker build -f serving/Dockerfile -t online-shoppers-serving .
docker run -p 8000:8000 online-shoppers-serving

# Probe it
curl localhost:8000/health           # liveness
curl localhost:8000/ready            # readiness + expected feature schema
# All core (continuous/binary) features are required (names are lowercase, from /ready);
# one-hot dummies (month_*, visitortype_*, ...) default to 0 if omitted.
curl -X POST localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"rows": [{"administrative": 2, "administrative_duration": 80.0,
       "informational": 0, "informational_duration": 0.0,
       "productrelated": 30, "productrelated_duration": 1200.0,
       "total_pages": 32, "total_duration": 1280.0, "avg_duration_per_page": 40.0,
       "product_depth_bin": 3, "bouncerates": 0.01, "exitrates": 0.02,
       "pagevalues": 12.0, "specialday": 0.0, "weekend": 0, "has_page_value": 1}]}'
```

`GET /ready` returns the exact feature columns the model expects. **Core
(continuous/binary) features are required**; a missing one returns 422 (so an
incomplete row never zero-fills into an invalid prediction). Absent **one-hot
dummy** columns default to 0; unknown columns return 422.

## Containerised training (reproducible runs)

`serving/Dockerfile` ships the lean *inference* image; `Dockerfile.train` ships the full
Kedro/MLOps stack to run the **pipeline** reproducibly anywhere (CI, cloud, another machine).
It installs the exact locked environment with `uv sync --frozen` (which fails the build on any
drift from `uv.lock`), so a containerised run reproduces a local one.

```bash
docker build -f Dockerfile.train -t online-shoppers-train .

# Secrets (conf/local) and outputs (data/, mlruns/) are mounted at runtime, never baked
# into the image; the container needs outbound access to Hopsworks (and MLflow, if remote).
docker run --rm \
  -v "$PWD/conf/local:/app/conf/local:ro" \
  -v "$PWD/data:/app/data" -v "$PWD/mlruns:/app/mlruns" \
  online-shoppers-train                              # runs the core training chain
```

## Full stack (Docker Compose)

The single images above are purpose-built (serving = API only; `Dockerfile.train` = a batch
job). To bring up everything needed to *use and inspect* the system at once — prediction API,
Streamlit control panel, and the MLflow UI — use Compose:

```bash
docker compose up --build
#  Streamlit  -> http://localhost:8501   (the Online-Prediction page calls the API by service name)
#  MLflow UI  -> http://localhost:5000
#  API (docs) -> http://localhost:8000/docs
```

It runs three services on the Compose network: `serving` (lean image), and `streamlit` + `mlflow`
(both on the full-stack image, with `data/`, `mlruns/` and `conf/local/` mounted). Stop any host
processes on those ports first — Compose is the containerised alternative to running them by hand.

## Tests (#6)

```bash
pytest              # node + pipeline/orchestration tests with coverage
ruff check src tests # lint (the source tree; notebooks are excluded)
```

Tests (34) cover the data-cleaning/split/drift/preprocessing/optimisation/drift-simulation nodes
plus a registry test that asserts every pipeline is registered and independently
runnable, and that `split_data` feeds the drift windows.

## Orchestration & UI (Week-5 class patterns)

```bash
# Train/batch split: the full training and prediction processes as composites
kedro run --pipeline=production_full_train_process       # fits + persists the encoder
kedro run --pipeline=production_full_prediction_process  # reuses it to score a batch

# Prefect orchestration (wraps the Kedro pipelines as flows)
python prefect_flows.py                                  # full train + inference
python -c "import prefect_flows as f; f.flow_retrain_on_drift()"  # drift-gated retrain

# Streamlit control panel (catalog, MLflow UI, kedro-viz DAG, run pipelines)
streamlit run streamlit/00_home_page.py

# Pipeline DAG on its own
kedro viz run
```

`data_cleaning` fits a `OneHotEncoder` and persists it (`data/06_models/onehot_encoder.pkl`);
`preprocessing_batch` reloads it so a fresh batch is encoded with the identical
training schema (no training-serving skew). `model_selection` logs each candidate as a
nested MLflow run.

## Reproducibility notes

* MLflow config is committed at `conf/base/mlflow.yml` (no secrets); any local
  overrides/credentials stay in `conf/local/` (gitignored).
* Every dataset goes through the Kedro catalog — no hardcoded paths in nodes.
* Dependencies are pinned in `pyproject.toml` and locked in `uv.lock` (uv-native;
  both committed). `requirements.txt` is auto-generated from the lock as a pip
  fallback — edit `pyproject.toml`, then `uv export --no-hashes --no-emit-project
  -o requirements.txt` to refresh it.
* **Verified from a clean environment:** `uv sync` (or `pip install -r
  requirements.txt`) reproduces the pipeline results exactly (e.g. `model_predict`
  scores 2466 rows → 456 predicted buyers).
* **Windows note:** `shap` pulls in `numba`, whose DLL can fail to load under a
  very deep install path (Windows `MAX_PATH` limit). If you hit
  `ImportError: DLL load failed while importing _box`, clone to a short path
  (e.g. `C:\mlops`) or enable Windows long-path support.


## Project dependencies

To see and update the dependency requirements for your project use `requirements.txt`. You can install the project requirements with `pip install -r requirements.txt`.

[Further information about project dependencies](https://docs.kedro.org/en/stable/kedro_project_setup/dependencies.html#project-specific-dependencies)

## How to work with Kedro and notebooks

> Note: Using `kedro jupyter` or `kedro ipython` to run your notebook provides these variables in scope: `context`, 'session', `catalog`, and `pipelines`.
>
> Jupyter, JupyterLab, and IPython are already included in the project requirements by default, so once you have run `pip install -r requirements.txt` you will not need to take any extra steps before you use them.

### Jupyter
To use Jupyter notebooks in your Kedro project, you need to install Jupyter:

```
pip install jupyter
```

After installing Jupyter, you can start a local notebook server:

```
kedro jupyter notebook
```

### JupyterLab
To use JupyterLab, you need to install it:

```
pip install jupyterlab
```

You can also start JupyterLab:

```
kedro jupyter lab
```

### IPython
And if you want to run an IPython session:

```
kedro ipython
```

### How to ignore notebook output cells in `git`
To automatically strip out all output cell contents before committing to `git`, you can use tools like [`nbstripout`](https://github.com/kynan/nbstripout). For example, you can add a hook in `.git/config` with `nbstripout --install`. This will run `nbstripout` before anything is committed to `git`.

> *Note:* Your output cells will be retained locally.

## Package your Kedro project

[Further information about building project documentation and packaging your project](https://docs.kedro.org/en/stable/deploy/package_a_project/#package-an-entire-kedro-project)
