#!/usr/bin/env python3
"""Profile the downloaded IBM AML transaction CSV without loading it into pandas."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb


def quote_sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def read_raw_header(path: Path) -> list[str]:
    # csv.reader preserves duplicate header names exactly as they appear in the source.
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to HI-Small transaction CSV")
    parser.add_argument("--sample-rows", type=int, default=8, help="Rows to show in preview")
    parser.add_argument("--output", type=Path, default=Path("reports/data_profile.json"))
    args = parser.parse_args()

    path = args.csv_path.expanduser().resolve()
    if not path.is_file():
        print(f"ERROR: CSV file not found: {path}", file=sys.stderr)
        return 2

    print(f"File: {path}")
    print(f"Size: {path.stat().st_size / (1024**3):.3f} GiB")

    try:
        raw_header = read_raw_header(path)
    except Exception as exc:  # noqa: BLE001 - surface file/encoding errors clearly
        print(f"ERROR reading CSV header: {exc}", file=sys.stderr)
        return 2

    print("\nRaw header (duplicate names preserved):")
    for index, name in enumerate(raw_header):
        print(f"  [{index}] {name!r}")
    duplicates = [name for name, count in Counter(raw_header).items() if count > 1]
    if duplicates:
        print(f"Duplicate raw column names: {duplicates}")

    file_sql = quote_sql_string(str(path))
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(
            f"CREATE VIEW aml_raw AS SELECT * FROM read_csv_auto({file_sql}, "
            "header=true, sample_size=10000, ignore_errors=false)"
        )
        schema_rows = con.execute("DESCRIBE SELECT * FROM aml_raw").fetchall()
        columns = [row[0] for row in schema_rows]
        print("\nDuckDB schema:")
        for name, dtype in [(row[0], row[1]) for row in schema_rows]:
            print(f"  {name}: {dtype}")

        row_count = con.execute("SELECT COUNT(*) FROM aml_raw").fetchone()[0]
        print(f"\nRows: {row_count:,}")

        label_candidates = [c for c in columns if c.strip().lower().replace("_", " ") in {
            "is laundering", "laundering", "label laundering"
        }]
        label_summary: list[dict[str, Any]] = []
        if label_candidates:
            label_col = label_candidates[0]
            label_sql = quote_identifier(label_col)
            label_rows = con.execute(
                f"SELECT CAST({label_sql} AS VARCHAR) AS label, COUNT(*) AS n "
                f"FROM aml_raw GROUP BY 1 ORDER BY 1"
            ).fetchall()
            label_summary = [{"label": str(label), "count": int(n)} for label, n in label_rows]
            print(f"\nLabel distribution ({label_col}):")
            for item in label_summary:
                pct = 100 * item["count"] / row_count if row_count else 0
                print(f"  {item['label']!r}: {item['count']:,} ({pct:.6f}%)")
        else:
            print("\nWARNING: Could not identify the laundering label from the detected column names.")

        preview_rows = con.execute(
            f"SELECT * FROM aml_raw LIMIT {max(1, min(args.sample_rows, 50))}"
        ).fetchdf()
        print("\nPreview:")
        print(preview_rows.to_string(index=False))

        report = {
            "source_file": str(path),
            "file_size_bytes": path.stat().st_size,
            "profiled_at_utc": datetime.now(timezone.utc).isoformat(),
            "raw_header": raw_header,
            "duplicate_raw_column_names": duplicates,
            "duckdb_columns": [{"name": row[0], "type": row[1]} for row in schema_rows],
            "row_count": int(row_count),
            "label_column": label_candidates[0] if label_candidates else None,
            "label_distribution": label_summary,
            "notes": [
                "The raw source file was not modified.",
                "DuckDB may disambiguate duplicate column names; consult raw_header for original positions.",
                "No transaction IDs or model features were created by this profiling script.",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nProfile saved to: {args.output}")
    except Exception as exc:  # noqa: BLE001 - actionable error for first-run setup
        print(f"ERROR profiling CSV: {exc}", file=sys.stderr)
        return 1
    finally:
        con.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
