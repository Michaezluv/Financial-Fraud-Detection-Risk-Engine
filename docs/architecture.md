# Architecture

The engine is a batch-trained, online-scored fraud stack. Public ULB or IEEE-CIS files are used only when they already exist under `data/raw`. The default path generates a labeled synthetic ledger, materializes point-in-time features in DuckDB, trains a hybrid model, and serves decisions through FastAPI and a Streamlit command center.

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

## Data plane

`data/loaders.py` maps ULB (`Time`, `V1`-`V28`, `Amount`, `Class`) and IEEE-CIS (`TransactionID`, `TransactionDT`, `TransactionAmt`, card and identity fields) onto a canonical schema. ULB has no customer key, so a documented pseudo-card is hashed from quantized PCA fields. IEEE-CIS uses `card1` as the account proxy.

`data/validators.py` applies typed expectations: column presence, uniqueness, amount ranges, binary labels, timestamp parseability, and plausible prevalence. Failures abort ingest.

`sql/point_in_time_features.sql` computes 1h/6h/24h velocity counts and amounts, historical amount z-scores, and time since last transaction. History joins require a strictly earlier `(event_ts, tx_id)` so the current row cannot leak into its own features.

## Feature and model plane

`src/features/pipeline.py` fits cyclic encodings, smoothed category risk maps, median imputation, standardization, and one-hot encoding on training rows only. SMOTE, ADASYN, and random undersampling are compared inside stratified folds; resamplers never touch the validation fold.

Supervised candidates are class-weighted logistic regression plus Optuna-tuned XGBoost, LightGBM, and random forest. The serving champion is the best tree model so SHAP `TreeExplainer` remains valid. Isolation Forest, Local Outlier Factor, and an sklearn MLP reconstruction autoencoder produce an anomaly rank that is blended with the calibrated fraud probability.

## Decision plane

Offline evaluation selects the hybrid-score threshold that minimizes

`Cost = FN * Transaction_Amount + FP * Customer_Friction_Cost`.

Live authorization maps the blended score onto 0-1000 and the tiers `APPROVE`, `STEP_UP_2FA`, `MANUAL_REVIEW`, and `AUTO_BLOCK`.

Accuracy is retained only as a diagnostic. At prevalence below 0.2 percent, a constant legitimate classifier already exceeds 99.8 percent accuracy while detecting nothing.

## Serving plane

FastAPI exposes `/predict`, `/batch-score`, `/explain/{tx_id}`, `/health`, and `/metrics`. Online features reuse the same strict-history rules as the warehouse SQL. Streamlit loads the same artifact bundle for KPI telemetry, threshold economics, the alert queue, SHAP inspection, and CSV/PDF SAR export.
