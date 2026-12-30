"""Dark-mode Streamlit Analyst Command Center."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import get_settings
from dashboard.metrics import kpi_summary, population_stability_index, threshold_curve
from dashboard.reporting import build_sar_pdf, queue_to_csv
from features.online import compute_online_features, features_to_frame
from models.bundle import load_bundle
from data.warehouse import Warehouse


st.set_page_config(
    page_title="Fraud Analyst Command Center",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _load_runtime() -> tuple[object, pd.DataFrame, dict, pd.DataFrame]:
    settings = get_settings()
    bundle = load_bundle(settings)
    scored = pd.read_csv(settings.scored_sample_path)
    scored["event_ts"] = pd.to_datetime(scored["event_ts"], utc=True)
    metrics = json.loads(settings.metrics_path.read_text(encoding="utf-8"))
    history = Warehouse(settings).read_transactions()
    return bundle, scored, metrics, history


def _waterfall(feature_names: list[str], shap_values: list[float], base_value: float) -> go.Figure:
    order = np.argsort(-np.abs(np.asarray(shap_values)))[:12]
    names = [feature_names[i] for i in order]
    values = [float(shap_values[i]) for i in order]
    fig = go.Figure(
        go.Waterfall(
            name="SHAP",
            orientation="v",
            measure=["relative"] * len(values) + ["total"],
            x=names + ["score"],
            y=values + [base_value + float(np.sum(shap_values))],
            connector={"line": {"color": "#8AA0C2"}},
            increasing={"marker": {"color": "#FF6B6B"}},
            decreasing={"marker": {"color": "#3DDC97"}},
            totals={"marker": {"color": "#7AA2FF"}},
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1220",
        plot_bgcolor="#121A2B",
        title="SHAP waterfall (top absolute contributions)",
        height=420,
        margin=dict(l=20, r=20, t=50, b=80),
    )
    return fig


def main() -> None:
    settings = get_settings()
    if not settings.model_path.exists() or not settings.scored_sample_path.exists():
        st.error("Artifacts missing. Run `make train` before launching the dashboard.")
        st.stop()

    bundle, scored, metrics, history = _load_runtime()
    st.title("Analyst Command Center")
    st.caption("Sovereign fraud detection telemetry, alert queue, and SAR export.")

    default_threshold = float(metrics["cost_optimization_validation"]["optimal_threshold"])
    st.sidebar.header("Decision policy")
    threshold = st.sidebar.slider(
        "Hybrid risk threshold",
        min_value=0.01,
        max_value=0.99,
        value=min(max(default_threshold, 0.01), 0.99),
        step=0.01,
        help="Scores at or above this cutoff enter the intervention queue.",
    )
    st.sidebar.metric("Cost-optimal threshold", f"{default_threshold:.3f}")
    st.sidebar.write(metrics.get("accuracy_misleading_note", ""))

    kpis = kpi_summary(scored, threshold)
    reference = scored["hybrid_score"].to_numpy()
    current = scored.loc[scored["event_ts"] >= scored["event_ts"].quantile(0.7), "hybrid_score"].to_numpy()
    psi = population_stability_index(reference, current)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Fraud prevented ($)", f"{kpis['fraud_prevented_dollars']:,.0f}")
    c2.metric("False positive rate", f"{kpis['fpr']*100:.2f}%")
    c3.metric("Alert queue", f"{kpis['alert_queue']}")
    c4.metric("PSI / drift", f"{psi:.3f}")
    c5.metric("PR-AUC (test)", f"{metrics['test_metrics']['pr_auc']:.3f}")

    curve = threshold_curve(scored, settings.customer_friction_cost)
    selected = curve.iloc[(curve["threshold"] - threshold).abs().argmin()]
    st.subheader("Threshold economics")
    left, right = st.columns(2)
    left.metric("Saved fraud dollars", f"{selected['saved_fraud_dollars']:,.0f}")
    right.metric("Blocked legitimate volume", f"{selected['blocked_legitimate_volume']:,.0f}")
    econ = go.Figure()
    econ.add_trace(
        go.Scatter(
            x=curve["threshold"],
            y=curve["saved_fraud_dollars"],
            name="Saved fraud $",
            line=dict(color="#3DDC97"),
        )
    )
    econ.add_trace(
        go.Scatter(
            x=curve["threshold"],
            y=curve["blocked_legitimate_volume"],
            name="Blocked legitimate $",
            line=dict(color="#FFB020"),
            yaxis="y2",
        )
    )
    econ.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1220",
        plot_bgcolor="#121A2B",
        yaxis=dict(title="Saved fraud dollars"),
        yaxis2=dict(title="Blocked legitimate volume", overlaying="y", side="right"),
        xaxis_title="Hybrid threshold",
        height=380,
        legend=dict(orientation="h"),
    )
    st.plotly_chart(econ, use_container_width=True)

    st.subheader("Suspicious queue")
    queue = scored.loc[scored["hybrid_score"] >= threshold].copy()
    f1, f2, f3, f4 = st.columns(4)
    decisions = ["ALL"] + sorted(queue["decision"].dropna().unique().tolist())
    channels = ["ALL"] + sorted(scored["channel"].dropna().unique().tolist())
    countries = ["ALL"] + sorted(scored["country"].dropna().unique().tolist())
    decision_filter = f1.selectbox("Decision", decisions)
    channel_filter = f2.selectbox("Channel", channels)
    country_filter = f3.selectbox("Country", countries)
    min_amount = f4.number_input("Min amount", min_value=0.0, value=0.0, step=10.0)
    if decision_filter != "ALL":
        queue = queue.loc[queue["decision"] == decision_filter]
    if channel_filter != "ALL":
        queue = queue.loc[queue["channel"] == channel_filter]
    if country_filter != "ALL":
        queue = queue.loc[queue["country"] == country_filter]
    queue = queue.loc[queue["amount"] >= min_amount].sort_values("hybrid_score", ascending=False)
    st.dataframe(queue, use_container_width=True, height=280)
    st.download_button(
        "Export queue CSV",
        data=queue_to_csv(queue),
        file_name="suspicious_queue.csv",
        mime="text/csv",
    )

    st.subheader("Transaction inspector")
    if queue.empty:
        st.info("No transactions match the current filters.")
        return
    tx_id = st.selectbox("Inspect transaction", queue["tx_id"].tolist())
    row = scored.loc[scored["tx_id"] == tx_id].iloc[0].to_dict()
    hist = history.loc[history["user_id"] == row["user_id"]]
    features = compute_online_features(row, hist)
    matrix = bundle.transform(features_to_frame([features]))
    explanation = bundle.explainer().explain_row(matrix[0], top_k=3)

    i1, i2 = st.columns([1.1, 1])
    with i1:
        st.plotly_chart(
            _waterfall(explanation["feature_names"], explanation["shap_values"], explanation["base_value"]),
            use_container_width=True,
        )
    with i2:
        st.markdown(f"**{row['tx_id']}** · {row['decision']} · risk {int(row['risk_score'])}")
        st.write(
            {
                "amount": row["amount"],
                "probability": round(float(row["fraud_probability"]), 4),
                "anomaly": round(float(row["anomaly_score"]), 4),
                "hybrid": round(float(row["hybrid_score"]), 4),
                "label": int(row["is_fraud"]),
            }
        )
        st.markdown("**Plain-language drivers**")
        for driver in explanation["drivers"]:
            st.write(f"- {driver['narrative']}")
        pdf_bytes = build_sar_pdf({**row, **{"decision": row["decision"]}}, explanation["drivers"])
        st.download_button(
            "Export SAR PDF",
            data=pdf_bytes,
            file_name=f"sar_{tx_id}.pdf",
            mime="application/pdf",
        )

    st.subheader("Trend and cohort panels")
    scored = scored.copy()
    scored["event_date"] = scored["event_ts"].dt.floor("D")
    daily = (
        scored.groupby("event_date", as_index=False)
        .agg(volume=("tx_id", "count"), fraud=("is_fraud", "sum"), avg_risk=("risk_score", "mean"))
    )
    t1, t2 = st.columns(2)
    t1.plotly_chart(
        px.line(daily, x="event_date", y=["volume", "fraud"], template="plotly_dark", title="Daily volume and fraud"),
        use_container_width=True,
    )
    cohort = (
        scored.groupby(["channel", "merchant_category"], as_index=False)
        .agg(fraud_rate=("is_fraud", "mean"), avg_amount=("amount", "mean"), n=("tx_id", "count"))
    )
    t2.plotly_chart(
        px.scatter(
            cohort,
            x="avg_amount",
            y="fraud_rate",
            size="n",
            color="channel",
            hover_name="merchant_category",
            template="plotly_dark",
            title="Cohort fraud rate by channel and category",
        ),
        use_container_width=True,
    )
    heat = scored.pivot_table(index="country", columns="channel", values="hybrid_score", aggfunc="mean")
    st.plotly_chart(
        px.imshow(heat, template="plotly_dark", aspect="auto", title="Mean hybrid score by country and channel"),
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
