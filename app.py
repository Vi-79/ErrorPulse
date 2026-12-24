"""Streamlit dashboard for ErrorPulse log analysis and anomaly detection."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
import tempfile

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analyzer import (
    DEFAULT_ERROR_CATEGORIES,
    SEVERITY_ORDER,
    analyze_logs,
    categorize_error,
    detect_error_anomalies,
    normalize_error_message,
)
from parser import ParseResult, parse_file

st.set_page_config(
    page_title="ErrorPulse — Log Analysis & Anomaly Detection",
    page_icon="📉",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _parse_uploaded_bytes(file_name: str, raw_bytes: bytes) -> ParseResult:
    """Parse uploaded log bytes via a temporary file so encoding fallbacks work."""
    suffix = Path(file_name).suffix.lower() or ".log"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        return parse_file(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Attach normalized error signatures and categories for filtering/export."""
    if df.empty:
        return df.copy()

    enriched = df.copy()
    levels = enriched["level"].fillna("UNKNOWN").astype(str).str.upper()
    messages = enriched["message"].fillna("").astype(str)

    enriched["level"] = levels
    enriched["normalized_message"] = messages.map(normalize_error_message)
    enriched["category"] = [
        categorize_error(msg) if lvl == "ERROR" else "N/A (Non-Error)"
        for lvl, msg in zip(levels, messages)
    ]
    return enriched


def _build_severity_chart(severity_counts: dict[str, int]) -> go.Figure:
    ordered = [lvl for lvl in SEVERITY_ORDER if severity_counts.get(lvl, 0) > 0]
    if not ordered:
        ordered = list(SEVERITY_ORDER)
    values = [severity_counts.get(lvl, 0) for lvl in ordered]

    fig = px.bar(
        x=ordered,
        y=values,
        labels={"x": "Severity", "y": "Log Entries"},
        title="Severity Distribution",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=320)
    return fig


def _build_category_chart(category_counts: dict[str, int]) -> go.Figure:
    items = [(k, v) for k, v in category_counts.items() if v > 0]
    if not items:
        fig = go.Figure()
        fig.update_layout(title="Error Categories (No Errors)", height=320)
        return fig

    items.sort(key=lambda pair: pair[1], reverse=True)
    cats = [pair[0] for pair in items]
    counts = [pair[1] for pair in items]

    fig = px.bar(
        x=counts,
        y=cats,
        orientation="h",
        labels={"x": "Error Count", "y": "Category"},
        title="Error Category Breakdown",
    )
    fig.update_layout(
        yaxis=dict(autorange="reversed"),
        margin=dict(l=10, r=10, t=40, b=10),
        height=320,
    )
    return fig


def _build_timeline_chart(timeline: pd.DataFrame, bucket_minutes: int) -> go.Figure:
    fig = go.Figure()
    if timeline.empty:
        fig.update_layout(title="Error Frequency Timeline (No Timestamped Errors)", height=360)
        return fig

    fig.add_trace(
        go.Scatter(
            x=timeline["bucket_start"],
            y=timeline["error_count"],
            mode="lines+markers",
            name=f"Errors / {bucket_minutes}m",
        )
    )

    spikes = timeline[timeline["is_anomaly"]]
    if not spikes.empty:
        fig.add_trace(
            go.Scatter(
                x=spikes["bucket_start"],
                y=spikes["error_count"],
                mode="markers",
                name="Anomaly Spike",
                marker=dict(size=12, symbol="diamond", color="#d62728"),
                text=[f"Z={z}" for z in spikes["z_score"]],
                hovertemplate="%{x}<br>Errors: %{y}<br>%{text}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Error Frequency Timeline & Detected Anomalies",
        xaxis_title="Time Bucket",
        yaxis_title="Error Count",
        margin=dict(l=10, r=10, t=40, b=10),
        height=360,
    )
    return fig


def main() -> None:
    st.title("ErrorPulse")
    st.caption("Intelligent Server Log Analysis and Anomaly Detection Platform")

    with st.sidebar:
        st.header("Upload & Controls")
        uploaded_file = st.file_uploader("Upload .log or .txt file", type=["log", "txt"])

        st.subheader("Anomaly Detection")
        bucket_minutes = st.slider("Time Bucket (minutes)", min_value=1, max_value=60, value=5)
        z_threshold = st.slider("Z-Score Threshold", min_value=1.0, max_value=5.0, value=2.0, step=0.25)

        st.subheader("Filters")
        selected_levels = st.multiselect(
            "Severity Levels",
            options=list(SEVERITY_ORDER),
            default=["INFO", "DEBUG", "WARNING", "ERROR", "UNKNOWN"],
        )
        category_options = list(DEFAULT_ERROR_CATEGORIES.keys()) + ["Unknown Issues", "N/A (Non-Error)"]
        selected_categories = st.multiselect(
            "Error Categories",
            options=category_options,
            default=category_options,
        )
        search_query = st.text_input("Search Message / Raw Line", placeholder="e.g. timeout, deadlock, 503")

    if uploaded_file is None:
        st.info("Upload a `.log` or `.txt` file in the sidebar to analyze logs.")
        return

    parse_result = _parse_uploaded_bytes(uploaded_file.name, uploaded_file.getvalue())
    raw_df = parse_result.to_dataframe()

    # Parse telemetry banner (never silently hide malformed lines)
    p1, p2, p3 = st.columns(3)
    p1.metric("Non-Empty Lines Read", parse_result.total_lines)
    p2.metric("Parsed Entries", parse_result.parsed_lines)
    p3.metric("Malformed Lines", parse_result.malformed_lines)

    if parse_result.malformed_examples:
        with st.expander(f"Malformed Line Samples (showing up to {len(parse_result.malformed_examples)})"):
            malformed_df = pd.DataFrame(
                parse_result.malformed_examples, columns=["line_number", "raw_line"]
            )
            st.dataframe(malformed_df, use_container_width=True, hide_index=True)

    if raw_df.empty:
        st.warning("No valid log entries could be parsed from this file.")
        return

    enriched_df = _enrich_dataframe(raw_df)

    # Apply interactive filters
    filtered_df = enriched_df[enriched_df["level"].isin(selected_levels)]
    filtered_df = filtered_df[filtered_df["category"].isin(selected_categories)]
    if search_query.strip():
        needle = search_query.strip().lower()
        mask = (
            filtered_df["message"].fillna("").str.lower().str.contains(needle, regex=False)
            | filtered_df["raw_line"].fillna("").str.lower().str.contains(needle, regex=False)
        )
        filtered_df = filtered_df[mask]

    summary = analyze_logs(filtered_df)
    anomaly_result = detect_error_anomalies(
        filtered_df,
        bucket_minutes=bucket_minutes,
        z_threshold=z_threshold,
    )

    # Top KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Log Entries", summary.total_entries)
    k2.metric("Total Errors", summary.error_count)
    k3.metric("Total Warnings", summary.warning_count)
    k4.metric("Detected Anomalies", anomaly_result.anomaly_count)

    # Anomaly alerts
    st.subheader("Anomaly Alerts")
    if anomaly_result.insufficient_data or anomaly_result.reason:
        st.caption(anomaly_result.reason or "Insufficient data for anomaly detection.")
    if not anomaly_result.anomalies.empty:
        st.error(f"Detected {anomaly_result.anomaly_count} error spike bucket(s) at Z >= {z_threshold}.")
        st.dataframe(anomaly_result.anomalies, use_container_width=True, hide_index=True)
    elif not anomaly_result.insufficient_data:
        st.success("No abnormal error spikes detected for the current threshold.")

    # Charts row
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(_build_severity_chart(summary.severity_counts), use_container_width=True)
    with c2:
        st.plotly_chart(_build_category_chart(summary.category_counts), use_container_width=True)

    st.plotly_chart(
        _build_timeline_chart(anomaly_result.timeline, bucket_minutes=bucket_minutes),
        use_container_width=True,
    )

    # Top recurring errors table
    st.subheader("Most Frequent Errors")
    if summary.top_errors.empty:
        st.caption("No errors match the current filters.")
    else:
        st.dataframe(summary.top_errors, use_container_width=True, hide_index=True)

    # Filtered log explorer + CSV export
    st.subheader("Log Entries")
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    csv_buffer = StringIO()
    filtered_df.to_csv(csv_buffer, index=False)
    st.download_button(
        label="Export Filtered Analysis as CSV",
        data=csv_buffer.getvalue(),
        file_name=f"errorpulse_{Path(uploaded_file.name).stem}_analyzed.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
