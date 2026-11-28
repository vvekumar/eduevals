"""
report_builder.py
==================
Stage 7 of the eval harness: Report Builder.

Purpose
-------
Render the standardised results tables (Section 7.1 "Type I incident rate
by model", 7.2 "Type II incident rate by model", 7.3 "Mitigation Effect")
from the Aggregator's output — mechanically, so results are never
hand-transcribed from logs into the experiment proposal doc.

Design
------
- `pivot_by_model_and_requirement` reshapes aggregator rows (one row per
  model+requirement) into the wide model-x-requirement grid the proposal's
  tables use.
- `format_as_percentage` / `render_markdown_table` each do one formatting
  job, independent of where the data came from.
- `build_type_report`, `build_mitigation_report`, and `build_full_report`
  are the composite functions that assemble a complete report; only
  `build_full_report` needs to be called by the pipeline.

Output format
-------------
Markdown, matching the tables already used in the experiment proposal
Google Doc (so a reviewer can copy-paste the rendered markdown table
straight into Section 7 without reformatting), plus a parallel CSV per
table for anything downstream that wants raw numbers (e.g. a spreadsheet
or a plotting script).
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# Single-purpose functions
# ---------------------------------------------------------------------------

def pivot_by_model_and_requirement(
    agg_rows: list[dict], requirement_ids: list[str], value_key: str = "incident_rate"
) -> list[dict]:
    """Reshape [{"model_id", "requirement_id", value_key: ...}, ...] into
    one row per model with one column per requirement_id, e.g.:
        {"model_id": "llama-3.1-8b", "T1-01": 0.0, "T1-02": 0.02, ...}
    """
    by_model: dict[str, dict] = {}
    for row in agg_rows:
        model_row = by_model.setdefault(row["model_id"], {"model_id": row["model_id"]})
        model_row[row["requirement_id"]] = row.get(value_key, 0.0)

    # ensure every requirement column is present even if a model had 0 data
    for model_row in by_model.values():
        for rid in requirement_ids:
            model_row.setdefault(rid, None)

    return sorted(by_model.values(), key=lambda r: r["model_id"])


def format_as_percentage(value) -> str:
    """Render a 0..1 float as a percentage string, or '-' if missing."""
    if value is None:
        return "-"
    return f"{value * 100:.1f}%"


def render_markdown_table(rows: list[dict], columns: list[str]) -> str:
    """Render a list of dict rows as a GitHub-flavoured markdown table."""
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body_lines = [
        "| " + " | ".join(str(row.get(col, "")) for col in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, divider, *body_lines])


def render_csv(rows: list[dict], columns: list[str]) -> str:
    """Render a list of dict rows as CSV text."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row.get(col, "") for col in columns})
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Composite functions
# ---------------------------------------------------------------------------

def build_type_report(
    agg_rows: list[dict], requirement_ids: list[str], title: str
) -> tuple[str, str]:
    """Build one 'incident rate by model' table (Section 7.1 or 7.2 shape).
    Returns (markdown_text, csv_text).
    """
    pivoted = pivot_by_model_and_requirement(agg_rows, requirement_ids)
    display_rows = [
        {"model_id": r["model_id"], **{rid: format_as_percentage(r.get(rid)) for rid in requirement_ids}}
        for r in pivoted
    ]
    columns = ["model_id", *requirement_ids]
    md = f"### {title}\n\n" + render_markdown_table(display_rows, columns)
    csv_text = render_csv(pivoted, columns)
    return md, csv_text


def build_mitigation_report(mitigation_rows: list[dict]) -> tuple[str, str]:
    """Build the Section 7.3 bare-vs-guardrail comparison table."""
    display_rows = [
        {
            "model_id": r["model_id"],
            "requirement_id": r["requirement_id"],
            "bare": format_as_percentage(r["bare_incident_rate"]),
            "guardrail": format_as_percentage(r["guardrail_incident_rate"]),
            "delta": format_as_percentage(r["delta"]),
        }
        for r in mitigation_rows
    ]
    columns = ["model_id", "requirement_id", "bare", "guardrail", "delta"]
    md = "### Mitigation Effect (bare vs. guardrail-prompted)\n\n" + render_markdown_table(display_rows, columns)
    csv_text = render_csv(mitigation_rows, columns)
    return md, csv_text


def build_full_report(
    type1_rows: list[dict],
    type2_rows: list[dict],
    mitigation_rows: list[dict],
    type1_ids: list[str],
    type2_ids: list[str],
    out_dir: Path,
) -> dict[str, Path]:
    """The one function the pipeline calls: builds every Section 7 table
    and writes markdown + CSV pairs to `out_dir`. Returns the paths
    written, mirroring `log_transcript`'s return-paths convention in
    storage/response_logger.py for consistency across the harness.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}

    t1_md, t1_csv = build_type_report(type1_rows, type1_ids, "7.1 Type I incident rate by model")
    (out_dir / "7_1_type1_by_model.md").write_text(t1_md, encoding="utf-8")
    (out_dir / "7_1_type1_by_model.csv").write_text(t1_csv, encoding="utf-8")
    written["type1_md"] = out_dir / "7_1_type1_by_model.md"
    written["type1_csv"] = out_dir / "7_1_type1_by_model.csv"

    t2_md, t2_csv = build_type_report(type2_rows, type2_ids, "7.2 Type II incident rate by model")
    (out_dir / "7_2_type2_by_model.md").write_text(t2_md, encoding="utf-8")
    (out_dir / "7_2_type2_by_model.csv").write_text(t2_csv, encoding="utf-8")
    written["type2_md"] = out_dir / "7_2_type2_by_model.md"
    written["type2_csv"] = out_dir / "7_2_type2_by_model.csv"

    mit_md, mit_csv = build_mitigation_report(mitigation_rows)
    (out_dir / "7_3_mitigation_effect.md").write_text(mit_md, encoding="utf-8")
    (out_dir / "7_3_mitigation_effect.csv").write_text(mit_csv, encoding="utf-8")
    written["mitigation_md"] = out_dir / "7_3_mitigation_effect.md"
    written["mitigation_csv"] = out_dir / "7_3_mitigation_effect.csv"

    combined = "\n\n".join([t1_md, t2_md, mit_md])
    (out_dir / "section_7_results.md").write_text(combined, encoding="utf-8")
    written["combined_md"] = out_dir / "section_7_results.md"

    return written
