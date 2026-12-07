"""Shared paths and small helpers used by every Part of the Copilot."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:                      # lets src/ scripts import the root-level mock_llm.py
    sys.path.insert(0, ROOT)

RAW = os.path.join(ROOT, "data", "raw")
CLEAN = os.path.join(ROOT, "data", "clean")
POLICIES = os.path.join(ROOT, "data", "policies")
DB_PATH = os.path.join(ROOT, "data", "tataplay.db")
SQL_PATH = os.path.join(ROOT, "sql", "queries.sql")
OUT = os.path.join(ROOT, "outputs")
METRICS = os.path.join(OUT, "metrics")
SNAPSHOT = "2026-03-31"                       # end of the observation window

for _d in (CLEAN, OUT, METRICS):
    os.makedirs(_d, exist_ok=True)


def save_metrics(name, obj):
    """Write a JSON summary of a Part's reported numbers to outputs/metrics/<name>.json."""
    with open(os.path.join(METRICS, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def header(title):
    """Print a section header so the console log is easy to read."""
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
