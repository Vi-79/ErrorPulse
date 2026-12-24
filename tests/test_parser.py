"""Unit tests for ErrorPulse log parser."""

from pathlib import Path

import pandas as pd
import pytest

from parser import normalize_level, parse_file, parse_line, parse_lines


def test_parse_iso_and_alias_levels() -> None:
    lines = [
        "2026-12-24 10:00:00,100 INFO Server started",
        "2026-12-24T10:01:00Z | WARN | Slow response",
        "2026-12-24 10:02:00 [ERR] DB connection failed",
        "2026-12-24 10:03:00 DEBUG Cache hit",
    ]
    result = parse_lines(lines)

    assert result.total_lines == 4
    assert result.parsed_lines == 4
    assert result.malformed_lines == 0
    assert [e.level for e in result.entries] == ["INFO", "WARNING", "ERROR", "DEBUG"]
    assert result.entries[2].message == "DB connection failed"


def test_parse_bracketed_timestamp_format() -> None:
    entry = parse_line("[2026-12-24 12:30:45] [ERROR] Out of memory", line_number=7)
    assert entry is not None
    assert entry.line_number == 7
    assert entry.level == "ERROR"
    assert entry.message == "Out of memory"
    assert entry.timestamp == pd.Timestamp("2026-12-24 12:30:45")


def test_malformed_lines_do_not_crash_and_are_counted() -> None:
    lines = [
        "2026-12-24 10:00:00 INFO Healthy",
        "not a valid log line at all",
        "   ",
        "***CORRUPT***",
    ]
    result = parse_lines(lines, max_malformed_examples=1)

    assert result.total_lines == 3
    assert result.parsed_lines == 1
    assert result.malformed_lines == 2
    assert result.malformed_examples == [(2, "not a valid log line at all")]


def test_empty_input_returns_empty_result_and_dataframe() -> None:
    result = parse_lines([])
    df = result.to_dataframe()

    assert result.total_lines == 0
    assert result.parsed_lines == 0
    assert result.malformed_lines == 0
    assert df.empty
    assert list(df.columns) == ["line_number", "timestamp", "level", "message", "raw_line"]


def test_parse_file_reads_txt_and_log(tmp_path: Path) -> None:
    log_file = tmp_path / "server.log"
    log_file.write_text(
        "2026-12-24 08:00:00 INFO Booting\nBAD LINE\n2026-12-24 08:05:00 ERROR Timeout\n",
        encoding="utf-8",
    )

    result = parse_file(log_file)
    assert result.parsed_lines == 2
    assert result.malformed_lines == 1


def test_parse_file_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_file(tmp_path / "missing.log")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("info", "INFO"),
        ("WARN", "WARNING"),
        ("err", "ERROR"),
        ("critical", "ERROR"),
        ("weird", "UNKNOWN"),
        (None, "UNKNOWN"),
    ],
)
def test_normalize_level(raw: str | None, expected: str) -> None:
    assert normalize_level(raw) == expected

from analyzer import detect_error_anomalies


def test_detect_error_anomalies_flags_spike() -> None:
    rows = []
    base = pd.Timestamp("2026-12-24 10:00:00")
    # 5 quiet buckets (1 error each), then 1 huge spike (25 errors)
    for bucket in range(5):
        ts = base + pd.Timedelta(minutes=5 * bucket)
        rows.append({"line_number": len(rows) + 1, "timestamp": ts, "level": "ERROR", "message": "DB timeout"})
    spike_ts = base + pd.Timedelta(minutes=25)
    for _ in range(25):
        rows.append({"line_number": len(rows) + 1, "timestamp": spike_ts, "level": "ERROR", "message": "DB timeout"})

    result = detect_error_anomalies(pd.DataFrame(rows), bucket_minutes=5, z_threshold=2.0)

    assert not result.insufficient_data
    assert result.total_error_buckets == 6
    assert result.anomaly_count == 1
    assert result.anomalies.iloc[0]["bucket_start"] == spike_ts
    assert result.anomalies.iloc[0]["error_count"] == 25


def test_detect_error_anomalies_handles_zero_std_and_insufficient_data() -> None:
    flat_df = pd.DataFrame(
        [
            {"line_number": 1, "timestamp": pd.Timestamp("2026-12-24 10:00:00"), "level": "ERROR", "message": "Err"},
            {"line_number": 2, "timestamp": pd.Timestamp("2026-12-24 10:05:00"), "level": "ERROR", "message": "Err"},
            {"line_number": 3, "timestamp": pd.Timestamp("2026-12-24 10:10:00"), "level": "ERROR", "message": "Err"},
        ]
    )
    flat_res = detect_error_anomalies(flat_df, bucket_minutes=5, z_threshold=2.0)
    assert flat_res.std_errors_per_bucket == 0.0
    assert flat_res.anomaly_count == 0

    short_df = flat_df.iloc[:2]
    short_res = detect_error_anomalies(short_df, bucket_minutes=5, min_buckets=3)
    assert short_res.insufficient_data is True
    assert short_res.anomaly_count == 0


def test_detect_error_anomalies_no_errors_or_missing_timestamps() -> None:
    no_err = pd.DataFrame(
        [{"line_number": 1, "timestamp": pd.Timestamp("2026-12-24 10:00:00"), "level": "INFO", "message": "OK"}]
    )
    res = detect_error_anomalies(no_err)
    assert res.insufficient_data is True
    assert res.anomaly_count == 0
