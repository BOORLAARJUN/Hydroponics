import json

import pandas as pd

from scripts.audit_iot4lettuce import profile_csv
from scripts.process_iot4lettuce_climate import process_source, transform


def test_climate_transform_keeps_only_verified_measurements():
    frame = pd.DataFrame(
        {
            "station": ["1", "2"],
            "date": ["22/08/2024", "22/08/2024"],
            "timestamp": ["00:02:04", "00:02:04"],
            "temperature (°C)": ["18.8", "19.1"],
            "humidity (%)": ["61.4", "60.0"],
        }
    )
    result = transform(frame, "inside", "station")
    assert len(result) == 2
    assert result["station"].tolist() == ["1", "2"]
    assert result["temperature_c"].tolist() == [18.8, 19.1]
    assert result["par_umol_m2_s"].isna().all()


def test_audit_counts_duplicate_timestamps_per_station(tmp_path):
    path = tmp_path / "inside.csv"
    path.write_text(
        "station,date,timestamp,temperature (°C)\n"
        "1,22/08/2024,00:02:04,18.8\n"
        "2,22/08/2024,00:02:04,19.1\n"
        "1,22/08/2024,00:02:04,18.9\n",
        encoding="utf-8",
    )
    profile = profile_csv(path)
    assert profile["rows"] == 3
    assert profile["duplicate_timestamp_station_keys"] == 1


def test_parquet_ingestion_is_resumable(tmp_path):
    source = tmp_path / "inside.csv"
    source.write_text(
        "station,date,timestamp,temperature (°C),humidity (%)\n"
        "1,22/08/2024,00:02:04,18.8,61.4\n"
        "2,22/08/2024,00:57:24,18.2,66.1\n",
        encoding="utf-8",
    )
    out = tmp_path / "processed"
    result = process_source(source, "inside", "station", out, 1)
    assert result == {"source": "inside", "parts": 2, "status": "complete"}
    manifest = json.loads((out / "inside" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["completed_chunks"] == [0, 1]
    again = process_source(source, "inside", "station", out, 1)
    assert again == result
    parts = sorted((out / "inside").glob("*.parquet"))
    assert len(parts) == 2
    assert sum(len(pd.read_parquet(path)) for path in parts) == 2
