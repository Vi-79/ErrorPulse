# ErrorPulse

**Intelligent Server Log Analysis and Anomaly Detection Platform**

A local Python + Streamlit application for parsing `.log` and `.txt` files, normalizing and categorizing errors, detecting time-bucketed error spikes via Z-score analysis, inspecting logs interactively, and exporting filtered results as CSV.

## Features

- **Fault-tolerant parsing (`parser.py`):** Supports multiple common timestamp/severity formats, normalizes severity aliases (`WARN`, `ERR`, `CRITICAL`), falls back across encodings (`utf-8-sig`, `utf-8`, `cp1252`, `latin-1`), and reports malformed lines without crashing.
- **Analysis & categorisation (`analyzer.py`):** Computes severity counts and percentages, clusters similar error messages by masking dynamic tokens (UUIDs, IPs, hex IDs, numbers), and classifies errors using modular keyword rules (`Database Issues`, `Authentication Issues`, `Network Issues`, `Memory Issues`, `Payment Issues`, `Unknown Issues`).
- **Statistical anomaly detection (`analyzer.py`):** Groups timestamped `ERROR` entries into configurable time buckets (default `5min`), optionally zero-fills missing intervals, and flags spikes using Z-scores with guards for insufficient buckets and zero standard deviation.
- **Interactive dashboard (`app.py`):** Streamlit UI with file upload, sidebar filters, parse telemetry, Plotly charts, anomaly alerts, top-errors table, and CSV export.

## Project Structure

```text
ErrorPulse/
├── app.py
├── parser.py
├── analyzer.py
├── requirements.txt
├── README.md
├── sample_logs/
│   ├── normal_activity.log
│   ├── db_errors.log
│   ├── auth_network_errors.log
│   └── spike_incident.log
└── tests/
    ├── __init__.py
    ├── test_parser.py
    ├── test_analyzer.py
    └── test_integration.py
