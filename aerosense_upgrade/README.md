# AeroSense — AI-Based Engine Health Monitoring & Predictive Maintenance

A research prototype for time-series telemetry analysis, unsupervised anomaly screening, and remaining useful life (RUL) estimation using NASA C-MAPSS turbofan data. It includes a Streamlit dashboard and an optional FastAPI inference service.

> **Safety boundary:** This is an educational/research demonstrator. NASA C-MAPSS is a simulated turbofan degradation benchmark, not operational aircraft avionics data. Alerts are not certified fault diagnoses and must never be used for flight or maintenance decisions.

## Features

- NASA C-MAPSS 26-column telemetry ingestion and validation.
- Per-engine rolling means, rolling standard deviations, and first differences.
- XGBoost RUL regression training and held-out FD004 evaluation.
- Isolation Forest anomaly screening and sensor deviation indicators.
- Streamlit fleet, engine, anomaly, and history views.
- FastAPI `/health` and `/v1/analyze` endpoints.
- SQLite persistence and automated smoke tests.
- Synthetic telemetry generator for UI/API demonstrations.

## Repository layout

```text
app.py                     Streamlit dashboard
preprocessing.py           Validation, feature engineering, inference, anomalies
backend/api.py             FastAPI service
backend/storage.py         SQLite history
experiments/train_models.py Train XGBoost + Isolation Forest
experiments/evaluate_models.py Held-out RUL evaluation
experiments/simulate_telemetry.py Synthetic demo data
tests/                     Unit and API tests
models/                    Generated model artifacts (not committed)
data/raw/                  Local NASA C-MAPSS files (not committed)
reports/                   Generated metrics and predictions
```

## Setup (Python 3.11 recommended)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train models

Download C-MAPSS and place FD004 files under `data/raw/` as described in `data/README.md`.

```bash
python experiments/train_models.py --data-dir data/raw --subset FD004
```

This creates `models/fd004_rul_model.joblib`, `models/isolation_forest.joblib`, `reports/training_metrics.json`, and `reports/test_predictions.csv`. Training computes metrics from the supplied test labels; do not reuse historical numbers as current results without reproducing the run.

## Run dashboard

```bash
streamlit run app.py
```

You can use the built-in synthetic demonstration data or upload a CSV containing exactly these named fields: `engine_id`, `cycle`, `op_setting_1`, `op_setting_2`, `op_setting_3`, `sensor_1` ... `sensor_21`. A whitespace-delimited 26-column NASA file is also accepted.

## Run API

```bash
uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000/docs`. The `/v1/analyze` request body is `{"rows": [ ... ]}` with at least 10 telemetry rows. Every row must include the 26 fields above.

## Tests

```bash
pytest -q
```

## Deployment

- **Streamlit Community Cloud:** set the main file to `app.py`, use Python 3.11 if configurable, and ensure `requirements.txt` is at repository root. Train locally and provide the model artifact through a permitted deployment mechanism if RUL inference is required. The dashboard can still run anomaly screening without the RUL artifact.
- **API:** deploy the FastAPI service separately using `uvicorn backend.api:app --host 0.0.0.0 --port $PORT`.
- Do not commit secrets, databases, raw datasets, or large generated model files.

## Methodology and limitations

The training script computes capped cycle-based RUL targets (cap 125), engineers rolling features independently within each engine, and trains XGBoost on all training-engine rows. Test evaluation uses the final observed cycle for each test engine and the matching `RUL_FD004.txt` label. Isolation Forest is an unsupervised screening baseline. The current dashboard fits its anomaly detector to the uploaded batch for interactive analysis; this is not a calibrated fleet-wide threshold. For rigorous research, add engine-level validation, threshold calibration on a normal-only validation set, uncertainty estimates, drift monitoring, and ablation studies before claiming generalization.
