"""End-to-end integration tests using ErrorPulse sample logs."""

from pathlib import Path

from analyzer import analyze_logs, detect_error_anomalies
from parser import parse_file

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_logs"


def test_normal_activity_log_has_no_errors_or_anomalies() -> None:
    parsed = parse_file(SAMPLE_DIR / "normal_activity.log")
    df = parsed.to_dataframe()
    summary = analyze_logs(df)
    anomaly = detect_error_anomalies(df, bucket_minutes=5, z_threshold=2.0)

    assert parsed.malformed_lines == 0
    assert summary.total_entries == 10
    assert summary.error_count == 0
    assert anomaly.insufficient_data is True
    assert anomaly.anomaly_count == 0


def test_db_errors_log_clusters_and_categorizes() -> None:
    parsed = parse_file(SAMPLE_DIR / "db_errors.log")
    df = parsed.to_dataframe()
    summary = analyze_logs(df)

    assert parsed.malformed_lines == 0
    assert summary.error_count == 7
    assert summary.category_counts["Database Issues"] == 7
    assert summary.top_errors.iloc[0]["count"] >= 3


def test_auth_network_errors_surfaces_malformed_line() -> None:
    parsed = parse_file(SAMPLE_DIR / "auth_network_errors.log")
    df = parsed.to_dataframe()
    summary = analyze_logs(df)

    assert parsed.malformed_lines == 1
    assert parsed.malformed_examples[0][0] == 6
    assert summary.category_counts["Authentication Issues"] >= 2
    assert summary.category_counts["Network Issues"] >= 2
    assert summary.category_counts["Payment Issues"] >= 2


def test_spike_incident_log_detects_1420_bucket() -> None:
    parsed = parse_file(SAMPLE_DIR / "spike_incident.log")
    df = parsed.to_dataframe()
    summary = analyze_logs(df)
    anomaly = detect_error_anomalies(df, bucket_minutes=5, z_threshold=2.0)

    assert parsed.malformed_lines == 0
    assert summary.error_count == 20
    assert anomaly.anomaly_count >= 1
    flagged_buckets = set(anomaly.anomalies["bucket_start"].astype(str))
    assert "2026-12-24 14:20:00" in flagged_buckets
