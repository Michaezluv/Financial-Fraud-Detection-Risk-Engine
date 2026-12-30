"""CSV and PDF SAR export helpers for the analyst dashboard."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


def queue_to_csv(frame: pd.DataFrame) -> bytes:
    """Serialize the filtered alert queue as CSV bytes."""
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def build_sar_pdf(transaction: dict[str, Any], drivers: list[dict[str, Any]]) -> bytes:
    """Render a simple Suspicious Activity Report PDF for one transaction."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    y = height - 0.8 * inch
    pdf.setFont("Times-Bold", 16)
    pdf.drawString(0.8 * inch, y, "Suspicious Activity Report (Demo)")
    y -= 0.3 * inch
    pdf.setFont("Times-Roman", 10)
    pdf.drawString(0.8 * inch, y, f"Generated {datetime.now(timezone.utc).isoformat()} UTC")
    y -= 0.35 * inch
    pdf.setFont("Times-Bold", 12)
    pdf.drawString(0.8 * inch, y, "Transaction")
    y -= 0.22 * inch
    pdf.setFont("Times-Roman", 11)
    fields = [
        ("Transaction ID", transaction.get("tx_id")),
        ("Customer", transaction.get("user_id")),
        ("Timestamp", transaction.get("event_ts")),
        ("Amount", transaction.get("amount")),
        ("Merchant category", transaction.get("merchant_category")),
        ("Channel", transaction.get("channel")),
        ("Country", transaction.get("country")),
        ("Fraud probability", transaction.get("fraud_probability")),
        ("Anomaly score", transaction.get("anomaly_score")),
        ("Risk score", transaction.get("risk_score")),
        ("Decision", transaction.get("decision")),
        ("Label (if known)", transaction.get("is_fraud")),
    ]
    for label, value in fields:
        pdf.drawString(0.9 * inch, y, f"{label}: {value}")
        y -= 0.2 * inch
    y -= 0.1 * inch
    pdf.setFont("Times-Bold", 12)
    pdf.drawString(0.8 * inch, y, "Top risk drivers")
    y -= 0.22 * inch
    pdf.setFont("Times-Roman", 11)
    if not drivers:
        pdf.drawString(0.9 * inch, y, "No SHAP drivers were attached to this record.")
        y -= 0.2 * inch
    for driver in drivers[:3]:
        narrative = str(driver.get("narrative") or driver.get("feature"))
        pdf.drawString(0.9 * inch, y, f"- {narrative[:110]}")
        y -= 0.2 * inch
    y -= 0.2 * inch
    pdf.setFont("Times-Italic", 9)
    pdf.drawString(
        0.8 * inch,
        y,
        "This demo SAR is an analytical export, not a regulatory filing.",
    )
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()
