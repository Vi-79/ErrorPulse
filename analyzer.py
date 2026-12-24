"""Log analysis and modular error categorisation for ErrorPulse."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

SEVERITY_ORDER: Tuple[str, ...] = ("INFO", "DEBUG", "WARNING", "ERROR", "UNKNOWN")

# Modular keyword rules: add or update entries without changing classification logic.
DEFAULT_ERROR_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "Database Issues": (
        "database",
        "db ",
        "sql",
        "deadlock",
        "connection pool",
        "query timeout",
        "schema",
        "postgres",
        "mysql",
        "sqlite",
        "replica",
    ),
    "Authentication Issues": (
        "auth",
        "unauthorized",
        "forbidden",
        "invalid token",
        "jwt",
        "session expired",
        "login failed",
        "permission denied",
        "credentials",
        "oauth",
    ),
    "Network Issues": (
        "network",
        "timeout",
        "timed out",
        "connection refused",
        "connection reset",
        "dns",
        "unreachable",
        "socket",
        "502",
        "503",
        "504",
        "gateway",
    ),
    "Memory Issues": (
        "out of memory",
        "oom",
        "heap",
        "memory leak",
        "allocation failed",
        "gc overhead",
        "buffer overflow",
    ),
    "Payment Issues": (
        "payment",
        "billing",
        "invoice",
        "charge declined",
        "stripe",
        "upi",
        "refund",
        "transaction failed",
        "gateway declined",
    ),
}

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
_HEX_ID_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class AnalysisSummary:
    """Aggregated log metrics and error breakdowns derived strictly from parsed logs."""

    total_entries: int = 0
    severity_counts: Dict[str, int] = field(
        default_factory=lambda: {lvl: 0 for lvl in SEVERITY_ORDER}
    )
    severity_percentages: Dict[str, float] = field(
        default_factory=lambda: {lvl: 0.0 for lvl in SEVERITY_ORDER}
    )
    error_count: int = 0
    warning_count: int = 0
    category_counts: Dict[str, int] = field(default_factory=dict)
    category_percentages: Dict[str, float] = field(default_factory=dict)
    top_errors: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            columns=["normalized_message", "sample_message", "category", "count", "percentage"]
        )
    )
    categorized_errors: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            columns=["line_number", "timestamp", "level", "message", "normalized_message", "category"]
        )
    )


def normalize_error_message(message: str) -> str:
    """Normalize dynamic identifiers so identical/similar errors cluster together."""
    text = (message or "").strip().lower()
    if not text:
        return "<empty>"

    text = _UUID_RE.sub("<uuid>", text)
    text = _IPV4_RE.sub("<ip>", text)
    text = _HEX_ID_RE.sub("<hex>", text)
    text = _NUMBER_RE.sub("<num>", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def categorize_error(
    message: str,
    categories: Mapping[str, Sequence[str]] = DEFAULT_ERROR_CATEGORIES,
    fallback_category: str = "Unknown Issues",
) -> str:
    """Classify an error message into a domain category using keyword matching."""
    haystack = f" {(message or '').lower()} "
    haystack = _WHITESPACE_RE.sub(" ", haystack)

    for category_name, keywords in categories.items():
        for keyword in keywords:
            kw = keyword.lower()
            if kw in haystack:
                return category_name

    return fallback_category


def compute_severity_metrics(df: pd.DataFrame) -> Tuple[Dict[str, int], Dict[str, float]]:
    """Compute counts and percentage distributions for all known severity levels."""
    counts = {lvl: 0 for lvl in SEVERITY_ORDER}
    percentages = {lvl: 0.0 for lvl in SEVERITY_ORDER}

    if df.empty or "level" not in df.columns:
        return counts, percentages

    raw_counts = df["level"].fillna("UNKNOWN").astype(str).str.upper().value_counts().to_dict()
    for lvl, cnt in raw_counts.items():
        target = lvl if lvl in counts else "UNKNOWN"
        counts[target] += int(cnt)

    total = sum(counts.values())
    if total > 0:
        for lvl, cnt in counts.items():
            percentages[lvl] = round((cnt / total) * 100.0, 2)

    return counts, percentages


def analyze_logs(
    df: pd.DataFrame,
    categories: Mapping[str, Sequence[str]] = DEFAULT_ERROR_CATEGORIES,
    top_n: int = 10,
    fallback_category: str = "Unknown Issues",
) -> AnalysisSummary:
    """Run full Stage 3 analysis on a parsed logs DataFrame."""
    if df is None or df.empty:
        return AnalysisSummary()

    total_entries = int(len(df))
    severity_counts, severity_percentages = compute_severity_metrics(df)

    levels_series = df["level"].fillna("UNKNOWN").astype(str).str.upper()
    error_df = df[levels_series == "ERROR"].copy()
    warning_count = int((levels_series == "WARNING").sum())
    error_count = int(len(error_df))

    category_names = list(categories.keys()) + [fallback_category]
    category_counts = {name: 0 for name in category_names}
    category_percentages = {name: 0.0 for name in category_names}

    if error_df.empty:
        return AnalysisSummary(
            total_entries=total_entries,
            severity_counts=severity_counts,
            severity_percentages=severity_percentages,
            error_count=0,
            warning_count=warning_count,
            category_counts=category_counts,
            category_percentages=category_percentages,
        )

    messages = error_df["message"].fillna("").astype(str)
    error_df["normalized_message"] = messages.map(normalize_error_message)
    error_df["category"] = messages.map(
        lambda msg: categorize_error(msg, categories=categories, fallback_category=fallback_category)
    )

    cat_series_counts = error_df["category"].value_counts().to_dict()
    for cat, cnt in cat_series_counts.items():
        category_counts[cat] = int(cnt)
        category_percentages[cat] = round((int(cnt) / error_count) * 100.0, 2)

    grouped = (
        error_df.groupby("normalized_message", as_index=False)
        .agg(
            sample_message=("message", "first"),
            category=("category", "first"),
            count=("message", "size"),
        )
        .sort_values(by=["count", "normalized_message"], ascending=[False, True])
        .reset_index(drop=True)
    )
    grouped["percentage"] = (grouped["count"] / error_count * 100.0).round(2)
    top_errors = grouped.head(max(1, top_n))

    keep_cols = [
        col
        for col in ["line_number", "timestamp", "level", "message", "normalized_message", "category"]
        if col in error_df.columns
    ]

    return AnalysisSummary(
        total_entries=total_entries,
        severity_counts=severity_counts,
        severity_percentages=severity_percentages,
        error_count=error_count,
        warning_count=warning_count,
        category_counts=category_counts,
        category_percentages=category_percentages,
        top_errors=top_errors,
        categorized_errors=error_df[keep_cols].reset_index(drop=True),
    )


def merge_category_rules(
    extra_categories: Mapping[str, Iterable[str]],
    base_categories: Mapping[str, Sequence[str]] = DEFAULT_ERROR_CATEGORIES,
) -> Dict[str, Tuple[str, ...]]:
    """Return a new category mapping with custom rules added/overridden safely."""
    merged: Dict[str, Tuple[str, ...]] = {
        k: tuple(v) for k, v in base_categories.items()
    }
    for cat, keywords in extra_categories.items():
        cleaned = tuple(kw.strip() for kw in keywords if kw and kw.strip())
        if cleaned:
            merged[cat] = cleaned
    return merged

@dataclass
class AnomalyResult:
    """Time-bucketed error counts, Z-scores, and flagged spike windows."""

    bucket_minutes: int = 5
    z_threshold: float = 2.0
    total_error_buckets: int = 0
    anomaly_count: int = 0
    mean_errors_per_bucket: float = 0.0
    std_errors_per_bucket: float = 0.0
    insufficient_data: bool = False
    reason: Optional[str] = None
    timeline: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            columns=["bucket_start", "error_count", "z_score", "is_anomaly"]
        )
    )
    anomalies: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            columns=["bucket_start", "error_count", "z_score", "is_anomaly"]
        )
    )


def detect_error_anomalies(
    df: pd.DataFrame,
    bucket_minutes: int = 5,
    z_threshold: float = 2.0,
    min_buckets: int = 3,
    fill_missing_buckets: bool = True,
) -> AnomalyResult:
    """Detect error-rate spikes using time-bucketed Z-score analysis.

    Notes on statistical behavior:
    - Uses population std (ddof=0) on the bucket series so constant non-zero
      series evaluate to std=0.0 (no spike) rather than NaN.
    - When `fill_missing_buckets=True`, reindexes across the observed min-to-max
      time span so quiet intervals count as 0 errors instead of disappearing.
    """
    if bucket_minutes <= 0:
        raise ValueError("bucket_minutes must be positive.")
    if min_buckets < 1:
        raise ValueError("min_buckets must be at least 1.")

    empty_result = AnomalyResult(bucket_minutes=bucket_minutes, z_threshold=z_threshold)
    if df is None or df.empty or "timestamp" not in df.columns or "level" not in df.columns:
        empty_result.insufficient_data = True
        empty_result.reason = "No log data or missing timestamp/level columns."
        return empty_result

    levels = df["level"].fillna("UNKNOWN").astype(str).str.upper()
    timestamps = pd.to_datetime(df["timestamp"], errors="coerce")
    error_ts = timestamps[(levels == "ERROR") & timestamps.notna()]

    if error_ts.empty:
        empty_result.insufficient_data = True
        empty_result.reason = "No timestamped ERROR entries available for anomaly detection."
        return empty_result

    freq = f"{bucket_minutes}min"
    bucketed = error_ts.dt.floor(freq)
    counts = bucketed.value_counts().sort_index()

    if fill_missing_buckets and len(counts) > 1:
        full_index = pd.date_range(start=counts.index.min(), end=counts.index.max(), freq=freq)
        counts = counts.reindex(full_index, fill_value=0)

    values = counts.to_numpy(dtype=float)
    bucket_count = len(values)

    timeline = pd.DataFrame(
        {
            "bucket_start": counts.index,
            "error_count": values.astype(int),
            "z_score": 0.0,
            "is_anomaly": False,
        }
    )

    if bucket_count < min_buckets:
        return AnomalyResult(
            bucket_minutes=bucket_minutes,
            z_threshold=z_threshold,
            total_error_buckets=bucket_count,
            anomaly_count=0,
            mean_errors_per_bucket=round(float(values.mean()), 2),
            std_errors_per_bucket=round(float(values.std(ddof=0)), 2),
            insufficient_data=True,
            reason=f"Need at least {min_buckets} time buckets; found {bucket_count}.",
            timeline=timeline,
        )

    mean_val = float(values.mean())
    std_val = float(values.std(ddof=0))

    if std_val == 0.0:
        # Flat error rate (all buckets equal): zero variance means no relative spike.
        return AnomalyResult(
            bucket_minutes=bucket_minutes,
            z_threshold=z_threshold,
            total_error_buckets=bucket_count,
            anomaly_count=0,
            mean_errors_per_bucket=round(mean_val, 2),
            std_errors_per_bucket=0.0,
            insufficient_data=False,
            reason="Zero variance across time buckets; no spikes flagged.",
            timeline=timeline,
        )

    z_scores = (values - mean_val) / std_val
    is_anomaly = (z_scores >= z_threshold) & (values > mean_val)

    timeline["z_score"] = np.round(z_scores, 2)
    timeline["is_anomaly"] = is_anomaly

    anomalies_df = timeline[timeline["is_anomaly"]].reset_index(drop=True)

    return AnomalyResult(
        bucket_minutes=bucket_minutes,
        z_threshold=z_threshold,
        total_error_buckets=bucket_count,
        anomaly_count=int(len(anomalies_df)),
        mean_errors_per_bucket=round(mean_val, 2),
        std_errors_per_bucket=round(std_val, 2),
        insufficient_data=False,
        reason=None,
        timeline=timeline,
        anomalies=anomalies_df,
    )
