import inspect
import pandas as pd
import analyzer


def _df_from_rows(rows):
    return pd.DataFrame(rows, columns=["timestamp", "level", "message"])


def _call_detect_anomalies(df):
    sig = inspect.signature(analyzer.detect_error_anomalies)
    params = list(sig.parameters.values())
    if not params:
        return analyzer.detect_error_anomalies()

    kwargs = {}
    for param in params[1:]:
        if param.default is not inspect.Parameter.empty:
            continue
        name = param.name.lower()
        if "bucket" in name or "window" in name or "minute" in name:
            kwargs[param.name] = 5
        elif "z" in name or "thresh" in name:
            kwargs[param.name] = 2.0
        elif "min" in name:
            kwargs[param.name] = 2
    return analyzer.detect_error_anomalies(df, **kwargs)


def test_analyze_logs_empty_dataframe():
    summary = analyzer.analyze_logs(_df_from_rows([]))
    assert isinstance(summary, analyzer.AnalysisSummary)


def test_compute_severity_metrics_counts():
    df = _df_from_rows([
        (pd.Timestamp("2026-12-24 14:00:00"), "INFO", "Request ok"),
        (pd.Timestamp("2026-12-24 14:01:00"), "WARNING", "Slow response"),
        (pd.Timestamp("2026-12-24 14:02:00"), "ERROR", "SQL deadlock on 10.0.1.12:5432"),
        (pd.Timestamp("2026-12-24 14:03:00"), "ERROR", "503 gateway timeout"),
    ])
    metrics = analyzer.compute_severity_metrics(df)
    assert metrics is not None


def test_normalize_and_categorize_error():
    msg = "SQL deadlock on 10.0.1.12:5432 for tx 91002"
    normalized = analyzer.normalize_error_message(msg)
    assert isinstance(normalized, str)
    assert "91002" not in normalized
    assert analyzer.categorize_error(msg) == "Database Issues"


def test_merge_category_rules_preserves_defaults():
    merged = analyzer.merge_category_rules({"Custom Issues": ("custom_panic",)})
    assert "Custom Issues" in merged
    for default_cat in analyzer.DEFAULT_ERROR_CATEGORIES:
        assert default_cat in merged


def test_detect_error_anomalies_zero_variance_no_crash():
    df = _df_from_rows([
        (pd.Timestamp("2026-12-24 14:00:00"), "ERROR", "db timeout"),
        (pd.Timestamp("2026-12-24 14:05:00"), "ERROR", "db timeout"),
        (pd.Timestamp("2026-12-24 14:10:00"), "ERROR", "db timeout"),
    ])
    result = _call_detect_anomalies(df)
    assert isinstance(result, analyzer.AnomalyResult)

    indices = getattr(result, "anomaly_indices", None)
    if indices is not None:
        assert len(indices) == 0

    anomaly_type = getattr(result, "anomaly_type", None)
    if anomaly_type is not None:
        label = getattr(anomaly_type, "name", str(anomaly_type)).upper()
        assert label in {"NONE", "NORMAL", "INSUFFICIENT_DATA", "ZERO_VARIANCE", "NO_ANOMALY"}


def test_detect_error_anomalies_spike_returns_result():
    rows = [
        (pd.Timestamp(f"2026-12-24 14:{m:02d}:00"), "ERROR", "503 gateway timeout")
        for m in (0, 5, 10, 20, 25)
    ] + [
        (pd.Timestamp(f"2026-12-24 14:15:{s:02d}"), "ERROR", "503 gateway timeout")
        for s in range(0, 50, 2)
    ]
    result = _call_detect_anomalies(_df_from_rows(rows))
    assert isinstance(result, analyzer.AnomalyResult)
