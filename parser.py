"""Fault-tolerant log parser for ErrorPulse."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Iterable, List, Optional, Tuple

import pandas as pd

VALID_LEVELS = {"INFO", "DEBUG", "WARNING", "ERROR", "UNKNOWN"}

LEVEL_ALIASES = {
    "INFO": "INFO",
    "INFORMATION": "INFO",
    "DEBUG": "DEBUG",
    "TRACE": "DEBUG",
    "WARN": "WARNING",
    "WARNING": "WARNING",
    "ERR": "ERROR",
    "ERROR": "ERROR",
    "FATAL": "ERROR",
    "CRITICAL": "ERROR",
    "CRIT": "ERROR",
}


@dataclass(frozen=True)
class LogEntry:
    """Represents a single parsed log line."""

    line_number: int
    timestamp: Optional[pd.Timestamp]
    level: str
    message: str
    raw_line: str


@dataclass
class ParseResult:
    """Holds parsed entries along with transparent parsing telemetry."""

    entries: List[LogEntry] = field(default_factory=list)
    total_lines: int = 0
    parsed_lines: int = 0
    malformed_lines: int = 0
    malformed_examples: List[Tuple[int, str]] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert parsed entries into a Pandas DataFrame for analysis."""
        if not self.entries:
            return pd.DataFrame(
                columns=["line_number", "timestamp", "level", "message", "raw_line"]
            )
        return pd.DataFrame(
            [
                {
                    "line_number": entry.line_number,
                    "timestamp": entry.timestamp,
                    "level": entry.level,
                    "message": entry.message,
                    "raw_line": entry.raw_line,
                }
                for entry in self.entries
            ]
        )


# Ordered from most specific to more permissive.
LOG_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # Example: 2026-12-24 19:24:00,123 ERROR [auth] Failed login
    # Example: 2026-12-24T19:24:00Z | WARNING | DB timeout
    re.compile(
        r"^\s*(?P<ts>\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)"
        r"(?:\s*[\-|]\s*|\s+)"
        r"\[?(?P<level>[A-Za-z]+)\]?"
        r"(?:\s*[:\-|]\s*|\s+)"
        r"(?P<msg>.+?)\s*$"
    ),
    # Example: [2026-12-24 19:24:00] [ERROR] Connection refused
    re.compile(
        r"^\s*\[(?P<ts>[^\]]+)\]\s*\[?(?P<level>[A-Za-z]+)\]?\s*[:\-|]?\s*(?P<msg>.+?)\s*$"
    ),
    # Example: Dec 24 19:24:00 app ERROR: Disk full
    re.compile(
        r"^\s*(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})"
        r"(?:\s+\S+)?\s+"
        r"\[?(?P<level>[A-Za-z]+)\]?\s*[:\-|]?\s*(?P<msg>.+?)\s*$"
    ),
)


def normalize_level(raw_level: Optional[str]) -> str:
    """Normalize severity strings into canonical ErrorPulse levels."""
    if not raw_level:
        return "UNKNOWN"
    cleaned = raw_level.strip().upper()
    return LEVEL_ALIASES.get(cleaned, "UNKNOWN")


def parse_timestamp(raw_ts: Optional[str]) -> Optional[pd.Timestamp]:
    """Parse a timestamp string safely; return None if unparseable."""
    if not raw_ts:
        return None
    ts = pd.to_datetime(raw_ts.strip(), errors="coerce", utc=False)
    if pd.isna(ts):
        return None
    # Strip timezone awareness so mixed logs can be compared cleanly in local analysis.
    if getattr(ts, "tzinfo", None) is not None:
        ts = ts.tz_convert(None) if hasattr(ts, "tz_convert") else ts.tz_localize(None)
    return ts


def parse_line(line: str, line_number: int = 1) -> Optional[LogEntry]:
    """Parse a single log line. Returns None for blank/malformed lines."""
    stripped = line.rstrip("\r\n")
    if not stripped.strip():
        return None

    for pattern in LOG_PATTERNS:
        match = pattern.match(stripped)
        if match:
            timestamp = parse_timestamp(match.groupdict().get("ts"))
            level = normalize_level(match.groupdict().get("level"))
            message = (match.groupdict().get("msg") or "").strip()
            if not message:
                return None
            return LogEntry(
                line_number=line_number,
                timestamp=timestamp,
                level=level,
                message=message,
                raw_line=stripped,
            )

    return None


def parse_lines(lines: Iterable[str], max_malformed_examples: int = 10) -> ParseResult:
    """Parse an iterable of log lines and record malformed line statistics."""
    result = ParseResult()

    for line_number, line in enumerate(lines, start=1):
        cleaned = line.rstrip("\r\n")
        if not cleaned.strip():
            # Blank lines are skipped rather than counted as corrupted entries.
            continue

        result.total_lines += 1
        entry = parse_line(cleaned, line_number=line_number)
        if entry is not None:
            result.entries.append(entry)
            result.parsed_lines += 1
        else:
            result.malformed_lines += 1
            if len(result.malformed_examples) < max_malformed_examples:
                result.malformed_examples.append((line_number, cleaned))

    return result


def parse_file(file_path: str | Path, max_malformed_examples: int = 10) -> ParseResult:
    """Read and parse a .log or .txt file with UTF-8 and fallback decoding."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, got directory: {path}")

    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = path.read_text(encoding=encoding)
            return parse_lines(text.splitlines(), max_malformed_examples=max_malformed_examples)
        except UnicodeDecodeError as exc:
            last_error = exc

    raise ValueError(f"Unable to decode log file {path}: {last_error}")
