"""Feature pipeline determinism and online/SQL consistency."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.ingest import run_ingest
from data.warehouse import Warehouse
from features.online import compute_online_features, features_to_frame
from features.pipeline import build_feature_pipeline


def test_feature_pipeline_is_deterministic() -> None:
    run_ingest()
    features = Warehouse().read_features()
    train = features.iloc[:1500]
    sample = features.iloc[1500:1600]
    pipe_a = build_feature_pipeline()
    pipe_b = build_feature_pipeline()
    xa = pipe_a.fit_transform(train, train["is_fraud"])
    xb = pipe_b.fit_transform(train, train["is_fraud"])
    np.testing.assert_allclose(xa, xb)
    ta = pipe_a.transform(sample)
    tb = pipe_b.transform(sample)
    np.testing.assert_allclose(ta, tb)
    assert pipe_a.feature_names_ == pipe_b.feature_names_


def test_online_velocity_matches_sql_for_sample_user() -> None:
    run_ingest()
    warehouse = Warehouse()
    tx = warehouse.read_transactions()
    pit = warehouse.read_features()
    user_id = pit["user_id"].value_counts().index[0]
    user_pit = pit.loc[pit["user_id"] == user_id].sort_values(["event_ts", "tx_id"])
    if len(user_pit) < 3:
        return
    row = user_pit.iloc[2]
    history = tx.loc[tx["user_id"] == user_id]
    online = compute_online_features(row.to_dict(), history)
    assert online["vel_24h_count"] == int(row["vel_24h_count"])
    assert abs(online["vel_24h_amount"] - float(row["vel_24h_amount"])) < 1e-6
    frame = features_to_frame([online])
    assert list(frame["tx_id"]) == [row["tx_id"]]
