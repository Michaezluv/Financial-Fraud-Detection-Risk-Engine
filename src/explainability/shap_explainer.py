"""SHAP TreeExplainer wrappers and human-readable risk drivers."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap


DRIVER_LEXICON: dict[str, str] = {
    "amount": "Transaction amount is atypical versus the portfolio.",
    "log_amount": "Log-scaled amount is elevated relative to normal spend.",
    "hour_sin": "Time-of-day cycle is consistent with unusual authorization hours.",
    "hour_cos": "Time-of-day cycle is consistent with unusual authorization hours.",
    "dow_sin": "Day-of-week pattern differs from typical customer activity.",
    "dow_cos": "Day-of-week pattern differs from typical customer activity.",
    "is_weekend": "Weekend timing contributes to the risk score.",
    "is_night": "Night-time authorization increases risk.",
    "vel_1h_count": "High one-hour transaction velocity.",
    "vel_1h_amount": "Elevated spend accumulated in the last hour.",
    "vel_6h_count": "High six-hour transaction velocity.",
    "vel_6h_amount": "Elevated spend accumulated in the last six hours.",
    "vel_24h_count": "High twenty-four-hour transaction velocity.",
    "vel_24h_amount": "Elevated spend accumulated in the last twenty-four hours.",
    "amount_zscore": "Amount deviates sharply from the customer's historical baseline.",
    "seconds_since_last_tx": "Unusually short or long gap since the previous transaction.",
    "user_hist_mean": "Customer historical average ticket differs from the current amount.",
    "user_hist_std": "Customer historical spend volatility is informative for this score.",
    "user_hist_count": "Limited or extensive customer history affects confidence.",
    "is_first_tx": "First observed transaction for this customer.",
    "merchant_risk": "Merchant category has a higher historical fraud rate.",
    "channel_risk": "Payment channel has a higher historical fraud rate.",
    "country_risk": "Country corridor has a higher historical fraud rate.",
}


def humanize_driver(feature_name: str, shap_value: float) -> str:
    """Translate a model feature into an analyst-facing sentence."""
    raw = feature_name
    for prefix in ("merchant_category_", "channel_", "country_"):
        if raw.startswith(prefix) or prefix.rstrip("_") in raw:
            pass
    key = raw
    if key.startswith("merchant_category_"):
        category = key.split("merchant_category_", 1)[1]
        base = f"Merchant category '{category}' shifts the fraud odds."
    elif key.startswith("channel_"):
        channel = key.split("channel_", 1)[1]
        base = f"Channel '{channel}' shifts the fraud odds."
    elif key.startswith("country_"):
        country = key.split("country_", 1)[1]
        base = f"Country '{country}' shifts the fraud odds."
    else:
        base = DRIVER_LEXICON.get(key, f"Feature '{key}' contributes to the score.")
    direction = "increases" if shap_value >= 0 else "reduces"
    return f"{base} This {direction} estimated fraud risk."


class FraudExplainer:
    """TreeExplainer facade that returns the top human-readable drivers."""

    def __init__(self, model: Any, feature_names: list[str], background: np.ndarray | None = None) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        self.background = background
        self.explainer = shap.TreeExplainer(model)

    def shap_values(self, X: np.ndarray) -> np.ndarray:
        values = self.explainer.shap_values(np.asarray(X, dtype=float))
        if isinstance(values, list):
            # Binary classifiers sometimes return [class0, class1].
            values = values[1] if len(values) == 2 else values[0]
        array = np.asarray(values)
        if array.ndim == 3:
            array = array[:, :, 1]
        return array

    def explain_row(self, x_row: np.ndarray, top_k: int = 3) -> dict[str, Any]:
        matrix = np.asarray(x_row, dtype=float).reshape(1, -1)
        values = self.shap_values(matrix)[0]
        order = np.argsort(-np.abs(values))[:top_k]
        drivers = []
        for idx in order:
            name = self.feature_names[int(idx)] if int(idx) < len(self.feature_names) else f"f{idx}"
            shap_value = float(values[int(idx)])
            drivers.append(
                {
                    "feature": name,
                    "shap_value": shap_value,
                    "direction": "risk_up" if shap_value >= 0 else "risk_down",
                    "narrative": humanize_driver(name, shap_value),
                }
            )
        base = self.explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base_value = float(np.asarray(base).reshape(-1)[-1])
        else:
            base_value = float(base)
        return {
            "base_value": base_value,
            "shap_values": values.astype(float).tolist(),
            "feature_names": self.feature_names,
            "drivers": drivers,
        }
