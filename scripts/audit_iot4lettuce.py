"""Stream a profile of the IoT4Lettuce dataset without loading large files.

Only standard-library modules are used. The script reports file inventory and
profiles the small, documented climate and OpenSILEX tables as streamed rows.
It never modifies or copies source data.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def iter_files(root: Path):
    """Yield file paths and sizes using scandir to avoid a large path list."""
    stack = [root]
    while stack:
        folder = stack.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            yield Path(entry.path), entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue


def profile_csv(path: Path) -> dict[str, Any]:
    """Profile CSV schema, nulls, parseable date/time fields and duplicate keys."""
    rows = 0
    nulls: Counter[str] = Counter()
    nonempty: Counter[str] = Counter()
    first: dict[str, str] = {}
    last: dict[str, str] = {}
    numeric_min: dict[str, float] = {}
    numeric_max: dict[str, float] = {}
    duplicate_timestamp_count = 0
    timestamp_counts: Counter[str] = Counter()
    timestamp_col = None
    timestamp_formats = ("%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S")

    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        lower = {c.lower(): c for c in columns}
        if "timestamp" in lower and "date" in lower:
            timestamp_col = "__combined__"
        elif "timestamp" in lower:
            timestamp_col = lower["timestamp"]
        elif "date" in lower:
            timestamp_col = lower["date"]

        for record in reader:
            rows += 1
            for col in columns:
                value = (record.get(col) or "").strip()
                if not value:
                    nulls[col] += 1
                    continue
                nonempty[col] += 1
                first.setdefault(col, value)
                last[col] = value
                try:
                    number = float(value)
                    numeric_min[col] = min(numeric_min.get(col, number), number)
                    numeric_max[col] = max(numeric_max.get(col, number), number)
                except ValueError:
                    pass

            if timestamp_col:
                if timestamp_col == "__combined__":
                    stamp = f"{record.get(lower['date'], '').strip()} {record.get(lower['timestamp'], '').strip()}"
                else:
                    stamp = (record.get(timestamp_col) or "").strip()
                parsed = None
                for fmt in timestamp_formats:
                    try:
                        parsed = datetime.strptime(stamp, fmt)
                        break
                    except ValueError:
                        continue
                if parsed is None:
                    try:
                        parsed = datetime.fromisoformat(stamp)
                    except ValueError:
                        continue
                station = (record.get(lower["station"], "").strip()
                           if "station" in lower else "")
                timestamp_counts[f"{parsed.isoformat()}|{station}"] += 1

    duplicate_timestamp_count = sum(count - 1 for count in timestamp_counts.values() if count > 1)

    return {
        "path": str(path), "rows": rows, "columns": columns,
        "missing_by_column": {c: nulls[c] for c in columns},
        "first_nonempty": first, "last_nonempty": last,
        "numeric_min": numeric_min, "numeric_max": numeric_max,
        "duplicate_timestamp_station_keys": duplicate_timestamp_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/IoT4Lettuce/IoT4Lettuce"))
    parser.add_argument("--output", type=Path, default=Path("data/audit/iot4lettuce_profile.json"))
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {root}")

    by_ext: dict[str, dict[str, int]] = defaultdict(lambda: {"files": 0, "bytes": 0})
    by_top: dict[str, dict[str, int]] = defaultdict(lambda: {"files": 0, "bytes": 0})
    file_count = total_bytes = 0
    for path, size in iter_files(root):
        ext = path.suffix.lower() or "[no extension]"
        rel_parts = path.relative_to(root).parts
        top = rel_parts[0] if rel_parts else "."
        by_ext[ext]["files"] += 1
        by_ext[ext]["bytes"] += size
        by_top[top]["files"] += 1
        by_top[top]["bytes"] += size
        file_count += 1
        total_bytes += size

    csv_paths = sorted(path for path, _ in iter_files(root) if path.suffix.lower() == ".csv")
    tables = [profile_csv(path) for path in csv_paths]
    report = {
        "dataset_root": str(root), "file_count": file_count,
        "total_bytes": total_bytes, "total_gib": round(total_bytes / 1024**3, 3),
        "by_extension": dict(sorted(by_ext.items())),
        "by_top_level_directory": dict(sorted(by_top.items())),
        "csv_file_count_profiled": len(tables),
        "profiled_tables": tables,
        "important_scope_note": (
            "This is a plant-phenotyping dataset. A profile of available tables does not imply that nutrient sensor targets exist."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audited {file_count:,} files ({report['total_gib']:.3f} GiB): {root}")
    print(f"Profile written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
