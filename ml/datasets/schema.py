"""Canonical feature schema and dataset provenance registry."""

from dataclasses import dataclass
from typing import Dict, List

# Canonical sensor feature ordering shared across all federated clients
CANONICAL_FEATURES: List[str] = [
    "tds_ppm",       # Total Dissolved Solids (ppm)
    "ph",            # Water pH (0-14)
    "ec_ms_cm",      # Electrical Conductivity (mS/cm)
    "water_temp_c",  # Water temperature (°C)
    "air_temp_c",    # Ambient air temperature (°C)
    "humidity_pct",  # Relative humidity (%)
    "light_lux",     # Light intensity (Lux)
    "co2_ppm",       # Ambient CO2 concentration (ppm)
    "plant_green_fraction",       # Vision-derived green pixels / image pixels (0..1)
    "plant_foreground_fraction",  # Vision-derived plant foreground / image pixels (0..1)
]

# Explicit binary availability masks (1.0 = genuinely observed, 0.0 = unavailable/missing)
MASK_FEATURES: List[str] = [
    "has_tds",
    "has_ph",
    "has_ec",
    "has_water_temp",
    "has_air_temp",
    "has_humidity",
    "has_light",
    "has_co2",
    "has_plant_green_fraction",
    "has_plant_foreground_fraction",
]

MODEL_INPUT_COLUMNS: List[str] = CANONICAL_FEATURES + MASK_FEATURES

# Multi-output forecasting targets (subset of canonical features)
TARGET_FEATURES: List[str] = ["tds_ppm", "ph", "ec_ms_cm"]
TARGET_MASKS: List[str] = ["has_tds", "has_ph", "has_ec"]

FEATURE_TO_MASK: Dict[str, str] = dict(zip(CANONICAL_FEATURES, MASK_FEATURES))
TARGET_TO_MASK: Dict[str, str] = dict(zip(TARGET_FEATURES, TARGET_MASKS))

# Physical validity bounds for cleaning sensor glitches
VALID_BOUNDS: Dict[str, tuple[float, float]] = {
    "tds_ppm": (0.0, 5000.0),
    "ph": (0.0, 14.0),
    "ec_ms_cm": (0.0, 10.0),
    "water_temp_c": (0.0, 50.0),
    "air_temp_c": (-10.0, 60.0),
    "humidity_pct": (0.0, 100.0),
    "light_lux": (0.0, 200000.0),
    "co2_ppm": (200.0, 5000.0),
    "plant_green_fraction": (0.0, 1.0),
    "plant_foreground_fraction": (0.0, 1.0),
}


@dataclass(frozen=True)
class DatasetProvenance:
    key: str
    name: str
    mendeley_id: str
    version: str
    doi: str
    url: str
    license_name: str
    license_url: str
    target_filename: str
    local_filename: str
    available_features: List[str]
    sampling_notes: str
    limitations: str


DATASET_REGISTRY: Dict[str, DatasetProvenance] = {
    "aquaponic_lettuce": DatasetProvenance(
        key="aquaponic_lettuce",
        name="Water Quality Parameters for Lettuce Aquaponic System using IoT Sensors",
        mendeley_id="447dppnf9h",
        version="1",
        doi="10.17632/447dppnf9h.1",
        url="https://data.mendeley.com/datasets/447dppnf9h/1",
        license_name="CC BY 4.0",
        license_url="http://creativecommons.org/licenses/by/4.0",
        target_filename="aquaponic_letuce_dataset_.csv",
        local_filename="aquaponic_lettuce_447dppnf9h.csv",
        available_features=["tds_ppm", "ph", "water_temp_c"],
        sampling_notes="118,286 IoT records (2023-01-26 to 2023-03-22) at irregular sub-minute/minute intervals.",
        limitations="Aquaponic system (lower TDS 241-498 ppm than pure hydroponics); lacks EC, ambient temp, humidity, light, and CO2.",
    ),
    "hydroponic_tds": DatasetProvenance(
        key="hydroponic_tds",
        name="Hydroponic Lettuce TDS Time-Series Dataset",
        mendeley_id="kjkpy2zv7m",
        version="1",
        doi="10.17632/kjkpy2zv7m.1",
        url="https://data.mendeley.com/datasets/kjkpy2zv7m/1",
        license_name="CC BY 4.0",
        license_url="http://creativecommons.org/licenses/by/4.0",
        target_filename="Data IoT LSTM.xlsx",
        local_filename="hydroponic_tds_kjkpy2zv7m.xlsx",
        available_features=["tds_ppm"],
        sampling_notes="4,320 uniform 5-minute records (2026-01-17 to 2026-01-31).",
        limitations="Contains only TDS (550-961 ppm); pH, EC, water temp, and ambient sensors are absent and explicitly masked.",
    ),
    "hydrogrownet": DatasetProvenance(
        key="hydrogrownet",
        name="HydroGrowNet of Batavia Dataset",
        mendeley_id="g6cm3v3wdp",
        version="5",
        doi="10.17632/g6cm3v3wdp.5",
        url="https://data.mendeley.com/datasets/g6cm3v3wdp/5",
        license_name="CC BY 4.0",
        license_url="http://creativecommons.org/licenses/by/4.0",
        target_filename="all_months_sensory_data.zip",
        local_filename="hydrogrownet_g6cm3v3wdp.zip",
        available_features=[
            "tds_ppm",
            "ph",
            "ec_ms_cm",
            "water_temp_c",
            "air_temp_c",
            "humidity_pct",
            "light_lux",
            "co2_ppm",
        ],
        sampling_notes="Three 30-day Batavia lettuce NFT experiments: hourly air sensors + twice-daily (10:00 & 14:00) portable water/light logs.",
        limitations="Water quality parameters (pH, EC, TDS, water_temp) are measured twice daily rather than continuously; TDS converted from ppt to ppm (*1000).",
    ),
}
