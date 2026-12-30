# Financial Fraud Detection and Sovereign Risk Analytics Engine

Production-style fraud decisioning system that trains on a leakage-free feature store, calibrates a hybrid supervised/anomaly score, and serves authorization decisions with cost-sensitive thresholds. The default demo path generates synthetic labeled transactions and does not download public datasets.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        A[ULB / IEEE-CIS local files] --> D[Pydantic validators]
        B[Synthetic stream generator] --> D
        D --> E[(DuckDB warehouse)]
    end
    subgraph Features
        E --> F[Point-in-time SQL]
        F --> G[Sklearn pipeline]
    end
    subgraph Models
        G --> H[LR / XGB / LGBM / RF]
        G --> I[IF + LOF + MLP reconstruction]
        H --> J[Hybrid calibrated score]
        I --> J
        J --> K[Cost-matrix threshold]
        J --> L[Risk engine 0-1000]
    end
    subgraph Serving
        L --> M[FastAPI]
        L --> N[Streamlit command center]
        H --> O[SHAP TreeExplainer]
        O --> M
        O --> N
        M --> P[(SQLite serving store)]
    end
```

A longer design note lives in [docs/architecture.md](docs/architecture.md).

## Repository tree

```
.
├── api/                  FastAPI scoring service and latency probe
├── dashboard/            Streamlit analyst command center
├── data/                 Ingest, Pydantic schemas, validators, warehouse, synthetic stream
├── docs/architecture.md  Design notes and the same system diagram
├── sql/                  Point-in-time analytical SQL
├── src/
│   ├── config.py         Single settings module
│   ├── features/         Sklearn pipelines and online PIT features
│   ├── models/           Supervised zoo, imbalance study, anomaly ensemble, hybrid
│   ├── evaluation/       PR metrics and cost-matrix optimizer
│   ├── explainability/   SHAP TreeExplainer and driver narratives
│   ├── risk_engine/      0-1000 score and decision tiers
│   └── train.py          End-to-end training entrypoint
├── tests/                Leakage, API, cost, and determinism tests
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

## Financial trade-offs

Card fraud prevalence is often below 0.2 percent. Accuracy is the wrong objective in that regime: labeling every payment legitimate already scores above 99.8 percent and still misses every attack. Model selection uses PR-AUC / average precision, recall at 1 percent FPR, and precision in the top-K alert queue.

The operating threshold is not 0.5. Validation search minimizes

`Cost = FN * Transaction_Amount + FP * Customer_Friction_Cost`.

A missed high-ticket fraud is usually more expensive than a step-up challenge, but an aggressive cutoff blocks legitimate volume and creates friction cost. The dashboard slider makes that trade-off visible as saved fraud dollars versus blocked legitimate volume.

Live policy then maps the blended score onto `APPROVE`, `STEP_UP_2FA`, `MANUAL_REVIEW`, and `AUTO_BLOCK`.

## Run instructions

Python 3.11+ is required. From the repository root:

```bash
make venv
source .venv/bin/activate
make train
make test
make api          # http://localhost:8000
make dashboard    # http://localhost:8501
make latency      # records artifacts/latency.json
```

`make train` writes `artifacts/model_bundle.joblib`, `artifacts/metrics.json`, and `artifacts/scored_sample.csv`.

Optional public files, if you already have them locally:

- `data/raw/creditcard.csv` for the ULB schema
- `data/raw/train_transaction.csv` and optional `data/raw/train_identity.csv` for IEEE-CIS

If those files are absent, ingest generates the synthetic ledger.

Docker:

```bash
docker compose up --build
```

The compose stack trains once, then starts the API on port 8000 and the dashboard on port 8501.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/predict` | Score one authorization |
| POST | `/batch-score` | Score up to 500 authorizations |
| GET | `/explain/{tx_id}` | SHAP top-3 drivers for a scored transaction |
| GET | `/health` | Liveness and model load state |
| GET | `/metrics` | Trained metrics and latency percentiles |
