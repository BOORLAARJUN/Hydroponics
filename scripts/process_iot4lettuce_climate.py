"""Resumably convert IoT4Lettuce climate CSVs to small Parquet partitions.

Raw source files are never changed. Each CSV chunk is written atomically to a
separate Parquet part so interrupted runs can resume without rewriting prior
chunks. A resumed run still streams past source chunks to reach its checkpoint.
No resampling or imputation is performed by this ingestion step.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd


SOURCES = {
    "inside": ("03_Climate/inside.csv", "station"),
    "outside": ("03_Climate/outside.csv", None),
    "par": ("03_Climate/PAR.csv", None),
}


def source_identity(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def transform(frame: pd.DataFrame, source_name: str, station_col: str | None) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    date_col = next((c for c in frame if c.lower() == "date"), None)
    time_col = next((c for c in frame if c.lower() == "timestamp"), None)
    if date_col is None or time_col is None:
        raise ValueError(f"Expected date and timestamp columns in {source_name}: {list(frame.columns)}")

    result = pd.DataFrame()
    result["timestamp"] = pd.to_datetime(
        frame[date_col].astype("string").str.strip() + " " + frame[time_col].astype("string").str.strip(),
        format="%d/%m/%Y %H:%M:%S", errors="coerce", dayfirst=True,
    )
    result["source"] = source_name
    result["station"] = frame[station_col].astype("string") if station_col else pd.NA
    result["temperature_c"] = pd.NA
    result["humidity_pct"] = pd.NA
    result["par_umol_m2_s"] = pd.NA
    for col in frame.columns:
        lower = col.casefold()
        if "temperature" in lower:
            result["temperature_c"] = pd.to_numeric(frame[col], errors="coerce")
        elif "humidity" in lower:
            result["humidity_pct"] = pd.to_numeric(frame[col], errors="coerce")
        elif lower == "par (micromoles*m-2*s-1)":
            result["par_umol_m2_s"] = pd.to_numeric(frame[col], errors="coerce")
    result = result.dropna(subset=["timestamp"])
    return result.sort_values("timestamp", kind="stable").reset_index(drop=True)


def process_source(source_path: Path, source_name: str, station_col: str | None,
                   output_dir: Path, chunk_rows: int) -> dict[str, object]:
    source_meta = source_identity(source_path)
    source_out = output_dir / source_name
    source_out.mkdir(parents=True, exist_ok=True)
    manifest_path = source_out / "manifest.json"
    manifest = {"source": str(source_path), **source_meta, "chunk_rows": chunk_rows,
                "completed_chunks": [], "status": "running"}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("source") == str(source_path) and old.get("size_bytes") == source_meta["size_bytes"] \
                and old.get("mtime_ns") == source_meta["mtime_ns"] and old.get("chunk_rows") == chunk_rows:
            manifest = old
        else:
            raise RuntimeError(f"Source or chunk configuration changed after partial processing: {source_out}")

    completed = set(manifest.get("completed_chunks", []))
    for index, chunk in enumerate(pd.read_csv(source_path, chunksize=chunk_rows)):
        part_name = f"part-{index:06d}.parquet"
        if index in completed and (source_out / part_name).is_file():
            continue
        out = transform(chunk, source_name, station_col)
        tmp_path = source_out / (part_name + ".tmp")
        out.to_parquet(tmp_path, index=False, engine="pyarrow", compression="zstd")
        os.replace(tmp_path, source_out / part_name)
        completed.add(index)
        manifest["completed_chunks"] = sorted(completed)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    manifest["status"] = "complete"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"source": source_name, "parts": len(completed), "status": manifest["status"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/IoT4Lettuce/IoT4Lettuce"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/iot4lettuce/climate"))
    parser.add_argument("--chunk-rows", type=int, default=25_000)
    args = parser.parse_args()
    if args.chunk_rows < 1:
        parser.error("--chunk-rows must be positive")
    for key, (relative_path, station_col) in SOURCES.items():
        path = args.root / relative_path
        if not path.is_file():
            raise SystemExit(f"Required source is missing: {path}")
        print(process_source(path, key, station_col, args.output, args.chunk_rows))


if __name__ == "__main__":
    main()
