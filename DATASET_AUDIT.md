# Dataset audit: IoT4Lettuce

## Scope and provenance

The requested dataset is present at `data/raw/IoT4Lettuce/IoT4Lettuce`. The enclosing folder is named `IoT4Lettuce`; its total observed size is **53,108,392,630 bytes (49.46 GiB)** across **20,353 files**. This is larger than the approximately 36 GB estimate. The raw folder is retained as the source of record.

The included characterization describes 14 modules: LiDAR, two RGB camera collections, climate, 3D camera, multispectral, three spectrometer/spectral collections, SPECIM FX17 hyperspectral, SPAD, fluorometer, manual measurements, and utilities/OpenSILEX metadata. The characterization inventory has 20,352 files (the report itself is an additional file). It reports 5,245 PNGs, 2,202 CSVs, 1,340 PLY point clouds, 270 HDR files and 216 each of RAW/XML files, among other formats. The hyperspectral and image files account for a substantial part of storage; they are not appropriate inputs to the current numeric time-series GRU without a separately specified image/spectral feature extraction and linkage study.

The embedded OpenSILEX metadata identifies the experiment as `IoT4Lettuce`, dates it **2024-08-22 through 2024-10-03**, and states an objective of phenotyping a sensing network and calibrating a crop growth model. Scientific objects include lettuce plants and samples, including Grand Rapids germplasm. The factor metadata describes irrigation treatments at 50% and 75% ETc and nutrient solution treatments at 100, 200, and 300 ppm N. These are treatment labels, not measured water nutrient time series.

The source folder contains no clear license text or Zenodo DOI/record manifest. OpenSILEX `experiment.json` also says `is_public: false`; this may be a metadata field from the source system, but it prevents this repository from asserting public reuse rights. Confirm the Zenodo record and license before redistributing the data or derived artifacts. No protected source files were copied or modified during this audit.

## Verified candidate variables

| Source | Observed fields | Units / interpretation | Time coverage and cadence |
|---|---|---|---|
| `03_Climate/inside.csv` | station, date, timestamp, temperature, humidity | °C; % RH | 1,638 rows, 2024-08-22 00:02:04 to 2024-10-03 15:02:28; median chronological gap about 55.3 min across both stations |
| `03_Climate/outside.csv` | date, timestamp, temperature, humidity | °C; % RH | 1,010 rows, 2024-08-22 00:47:06 to 2024-10-03 23:00:30; median gap about 60.0 min |
| `03_Climate/PAR.csv` | date, timestamp, PAR | µmol·m⁻²·s⁻¹ | 421 rows, 2024-09-02 19:17:54 to 2024-09-20 09:56:06; median gap 60 min |
| `13_Manual_measurements/full_db.csv` | sample, date, leaf_n, diam, height, thickness, bbch | count; centimeters; BBCH phenology code | Discrete plant measurements, not a regular sensor stream |
| `11_SPAD`, `12_Fluorometer`, spectral and imaging modules | plant/sensor-specific measurements and files | Varies by instrument and table; inspect each schema and instrument documentation before use | Sparse observations and/or image acquisition times; no established common sampling interval |

The dataset does **not** provide verified pH, EC, TDS, nutrient-ion concentration, water temperature, or water-level observation columns in the documented climate tables. The treatment factor “100/200/300 ppm N” is not a substitute for a measured time series. The existing app's current target schema (`tds_ppm`, `ph`, `ec_ms_cm`) cannot be populated from these data without fabricating targets. Therefore no nutrient-target training or nutrient optimization result can be claimed from IoT4Lettuce.

Temperature, humidity, and PAR are reasonable candidate targets for an explicitly scoped **greenhouse environmental forecasting** task. Plant morphology, SPAD and fluorometer values could support separate growth/phenotyping analyses only after verifying identifiers, timestamp alignment, treatment mapping, units and missingness. Combining measurements sampled at different cadences requires explicit as-of joins and leakage checks; it must not be treated as a single regularly sampled sensor stream by default.

## Data quality and partition findings

The checked climate schemas use `date` plus `timestamp`, not a ready-made ISO timestamp. No empty climate measurement cells were found in the three climate tables. No repeated timestamp within a station key was found; inside stations have overlapping timestamps and must remain distinct. Observed value ranges are: inside temperature 13.08–41.8 °C, inside humidity 7.3–88.8%, outside temperature 10.9–128.9 °C, outside humidity 18.2–100%, and PAR 0–412.1 µmol·m⁻²·s⁻¹. The 128.9 °C outside value is physically implausible and should be flagged for review rather than silently replaced. Resampling/filling would also hide long gaps, so the ingestion path preserves the original irregular time points.

The exact raw inventory by file size is dominated by `.dat` (54 files, 22.066 GiB), `.raw` (216 files, 20.042 GiB), `.png` (5,245 files, 6.182 GiB), and `.ply` (1,340 files, 1.036 GiB). These format labels include instrument acquisition payloads; do not infer one semantic type from an extension alone. The CSV total is 0.094 GiB. Exact distributions and continuity statistics for documented tables are also generated by `scripts/audit_iot4lettuce.py` into `data/audit/iot4lettuce_profile.json`. That script uses bounded-memory streaming and leaves source data untouched.

OpenSILEX metadata describes one facility, one experiment, one lettuce season, and treatment arms with plant-level replication. It does not establish three independent farms. Treatment arms or chronological segments can be used as clearly labelled *simulated* clients only after defining local datasets and proving no cross-client leakage. Repeated measurements of plants in one greenhouse do not become independent farms by relabelling them.

## Storage and processing decision

The source is approximately 49.46 GiB. Do not load or copy the whole directory into RAM, an image, or a derived directory. The initial usable scope should be the small climate and linked tabular tables; leave large binary image/point-cloud/hyperspectral files in place. Convert only selected tables to compressed Parquet after profiling and documenting schemas. For larger CSV inputs use `chunksize`; for raw binary/image collections use file metadata and documented extraction pipelines rather than recursively decoding everything in the audit.

The nutrient application pipeline still trains on three Mendeley datasets; the nutrient targets and optimizer are not supported by IoT4Lettuce. A separate masked GRU environmental task now uses the documented inside, outside, and PAR climate CSVs as four simulated streams (inside stations 1 and 2, outside, and PAR). Its saved model and held-out metrics are in `models/environmental/iot4lettuce_gru/` and `data/reports/iot4lettuce_environmental_results.json`, respectively. These are climate forecasting results, not nutrient forecasting results. The large image, spectral, point-cloud, and instrument payloads remain outside this GRU task.

## Reproducible profiling

Run from the repository root:

```powershell
python scripts/audit_iot4lettuce.py
python scripts/process_iot4lettuce_climate.py
```

The audit command writes a JSON inventory and profiles every CSV table as streamed rows without changing the original download. The Parquet command ingests only the three climate CSVs into independent, resumable chunks under `data/processed/iot4lettuce/climate/`. The trained GRU runner is `python -m scripts.train_iot4lettuce_environmental_gru`; it independently parses and hourly-aggregates only the climate inputs, masks out-of-range values, and does not impute missing observations. The experiment and its limitations are documented in `RESEARCH_PAPER.md`. A complete nutrient forecasting rebuild still requires measured nutrient target observations and sufficiently independent client partitions.
