# Federated AI-Based Adaptive Hydroponic Nutrient Optimization System

> **Dataset status:** IoT4Lettuce is about 49.46 GiB and has been used to train a separate environmental GRU for hourly temperature, humidity, and PAR forecasting. It has no verified pH, EC, or TDS time series, so it does not train or validate nutrient forecasts. The nutrient model remains based on the Mendeley pipeline. See [DATASET_AUDIT.md](DATASET_AUDIT.md), [FEDERATED_LEARNING.md](FEDERATED_LEARNING.md), and [RESEARCH_PAPER.md](RESEARCH_PAPER.md) for scope and measured results.

> **Research manuscript:** [RESEARCH_PAPER.md](RESEARCH_PAPER.md) covers only the three-client nutrient federated-learning experiment, including its architecture, saved test metrics, and limitations. It excludes the separate climate GRU feature.

A full-stack research prototype for hydroponic monitoring and forecasting. It includes a Mendeley-based nutrient GRU and a separate IoT4Lettuce climate GRU, with simulated federated training workflows.

> **Simulation Notice:** Clients are software partitions, not real farms. Nutrient clients use Mendeley datasets; environmental clients use streams from one IoT4Lettuce greenhouse experiment. Training runs locally in one process and does not establish a deployed privacy guarantee or real-world multi-farm validation.

---

## Architecture

```
                         +-----------------------------+
                         |     Nginx Reverse Proxy     |
                         |   / -> React   /api -> API  |
                         +--------------+--------------+
                                        |
              +-------------------------+-------------------------+
              |                                                   |
+-------------v-------------+                       +-------------v-------------+
|   Frontend (React + TS)   |                       |   Backend (FastAPI + PG)    |
|  Tailwind CSS + Recharts  |                       |  Auth, Forecasting, Opt,    |
| 11 Dashboard Sections     |                       |  Harvest Feedback, FL, Opt  |
+---------------------------+                       +-------------+---------------+
                                                                  |
                                                    +-------------v-------------+
                                                    |   ML & Federated Layer    |
                                                    | Nutrient GRU + Climate GRU|
                                                    | Simulated FedProx Training|
                                                    | Dataset Client Partitions |
                                                    +---------------------------+
```

---

## Public Datasets & Provenance

The nutrient forecast workflow below uses three Mendeley dataset-level clients. IoT4Lettuce has a separate climate-forecast task and is not used by the nutrient model. The earlier four-client nutrient checkpoints are historical runs; the latest global model uses one client per Mendeley dataset.

The nutrient GRU training and evaluation data come from the three public Mendeley datasets below (CC BY 4.0):

| # | Dataset Name | DOI & URL | License | Records | Observed Parameters | Sampling & Limitations |
|---|---|---|---|---|---|---|
| 1 | **Water Quality Parameters for Lettuce Aquaponic System using IoT Sensors** | `10.17632/447dppnf9h.1` ([Mendeley](https://data.mendeley.com/datasets/447dppnf9h/1)) | CC BY 4.0 | 118,286 | `water_pH` (6.5–8.5), `TDS` (241–498 ppm), `water_temp` (24.0–26.19 °C) | Irregular sub-minute/minute IoT logs (2023-01-26 to 2023-03-22). No EC, ambient temp, humidity, or light. |
| 2 | **Hydroponic Lettuce TDS Time-Series Dataset** | `10.17632/kjkpy2zv7m.1` ([Mendeley](https://data.mendeley.com/datasets/kjkpy2zv7m/1)) | CC BY 4.0 | 4,320 | `TDS` (550–961 ppm) | Uniform 5-minute intervals (2026-01-17 to 2026-01-31). Single nutrient variable (`TDS`); pH, EC, and water temp are unavailable and masked. |
| 3 | **HydroGrowNet of Batavia Dataset** | `10.17632/g6cm3v3wdp.5` ([Mendeley](https://data.mendeley.com/datasets/g6cm3v3wdp/5)) | CC BY 4.0 | ~2,071 hourly air + twice-daily portable water logs; 5,012 sampled image segments used for derived features | `pH`, `EC` (mS/cm), `TDS` (converted from ppt to ppm), `water_temp`, `air_temp`, `humidity` (RH%), `light_lux`, `co2_ppm`, green-pixel and foreground fractions | Three 30-day Batavia lettuce experiments (EXP.1–EXP.3). Water parameters measured twice daily (10:00 & 14:00) via portable meter; air telemetry logged hourly. Image metrics are relative proxies, not stage labels or calibrated leaf area. |

### Missing-Feature & Schema Harmonization Policy
- **No synthetic fabrication:** Missing sensors in any dataset are **never** fabricated or imputed as real observations.
- **Common Feature Schema:** All clients map available columns into a canonical schema of eight sensor fields plus two optional image-derived fields (`plant_green_fraction`, `plant_foreground_fraction`), paired with explicit availability masks. The current nutrient GRU therefore has 20 input channels. Missing variables are masked rather than fabricated.
- **Masked Multi-Output Loss:** During GRU training and evaluation, loss and metrics (MAE, RMSE, R²) are computed **strictly** on target variables actually present in that client's dataset.

---

## Quick Start (Docker Compose)

1. Copy environment configuration:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   docker compose up --build -d
   ```
3. Initialize the database, download the Mendeley sources if needed, and prepare the three nutrient dataset clients:
   ```bash
   docker compose exec -T backend python scripts/init_system.py --skip-train
   ```
   This prepares the nutrient datasets and database without training. With the HydroGrowNet Month ZIP archives available under `data/raw/HydroGrowNet of Batavia Dataset/`, extract the sampled plant image proxies before retraining:
   ```bash
   python -m scripts.extract_hydrogrownet_vision_features --max-images-per-day-camera 50
   ```
   Then train the three-client global nutrient GRU and save per-client results:
   ```bash
   docker compose exec -T backend python -m scripts.run_three_dataset_federated_experiment
   ```
4. Open the dashboard at `http://localhost` (API docs at `http://localhost/api/docs`).
5. Shutdown:
   ```bash
   docker compose down
   ```

## IoT4Lettuce climate forecast model

The environmental model uses only the documented climate CSVs. Four simulated local streams are used: inside station 1, inside station 2, outside, and PAR. Each stream is split chronologically; missing measurements stay masked and no values are imputed. Run the GRU/FedProx simulation, validation-round selection, three-seed held-out evaluation, and model bundle export with:

```bash
python -m scripts.train_iot4lettuce_environmental_gru
```

The command writes the trained bundle to `models/environmental/iot4lettuce_gru/` and detailed per-client/per-seed metrics to `data/reports/iot4lettuce_environmental_results.json`. After login, the dashboard's **Climate Forecast** section replays the latest available IoT4Lettuce stream through the saved model; `GET /api/environmental/forecast?stream=inside_station_1` serves the same forecast. Supported stream names are `inside_station_1`, `inside_station_2`, `outside`, and `par`.

The climate forecasts are separate from nutrient forecasts and are not passed to the nutrient optimizer. The source is one lettuce greenhouse experiment, so it cannot establish cross-farm or future-year generalization. The older nutrient training workflow still uses the Mendeley sources and must not be described as IoT4Lettuce nutrient training.

---

## Crop stage, nutrient targets, and harvest feedback

The **Crop Cycle & Yield** dashboard section supports software-only crop-cycle records, plant photo review, stage confirmation, editable stage-aware nutrient target bands, and post-harvest yield/quality/duration feedback. New cycles start with starter stage ranges derived from the configured crop range; review those assumptions for the cultivar and growing method before use. A photo produces a low-confidence HSV green-pixel stage suggestion. The operator confirms the stage before the cycle-specific optimizer uses its target band.

Harvest records score the cycle using target-yield attainment, quality, and duration. After three same-client, same-crop harvests, future cycle recommendations blend the configured stage band with historical bands weighted by that outcome score, bounded around the configured crop profile. The operator can also log each nutrient or pH adjustment, stock/concentration, amount, reservoir volume, pre/post readings, and wait interval against a crop cycle. This creates an auditable intervention/outcome record for future dose-response modeling; the current model does not learn a dosing policy from these records, and logging never actuates equipment. Photo analysis is a low-confidence green-pixel heuristic with operator-confirmed stage, not a trained vision stage classifier. Hardware ingestion remains an interface only; there is no live sensor connection.

### Implemented nutrient model scope

The current global GRU predicts future TDS, pH, and EC from recent sensor history and optional image proxy inputs. The image proxies are available only on the HydroGrowNet client. Crop type and operator-confirmed growth stage currently affect configured optimizer target bands; they are not inputs to the trained GRU. The optimizer is rule-constrained and does not estimate a validated nutrient recipe or dose response. The three training clients are dataset simulations, and held-out HydroGrowNet pH and EC results are weak (negative R²). See the research paper and result JSON for per-client metrics. The PLOS `S6_Table.csv` `ML` column is a legacy predicted mL field rather than verified applied-dose ground truth, so that dataset is not used as a nutrient dose label.

Crop-cycle API routes: `GET/POST /api/crop-cycles`, `POST /api/crop-cycles/{id}/photos`, `POST /api/crop-cycles/{id}/stage`, `POST /api/crop-cycles/{id}/harvest`, and `GET /api/optimize/{client_id}?cycle_id={id}`.

## Key API Endpoints

- `GET /api/health` — Backend, PostgreSQL, and global model training status.
- `POST /api/auth/login` — JWT authentication (`admin` / `operator` roles).
- `GET /api/datasets`, `POST /api/datasets/prepare`, `POST /api/datasets/import` — Dataset provenance, acquisition, and manual CSV/XLSX import.
- `GET /api/clients`, `GET /api/clients/{client_id}/readings`, `POST /api/clients/{client_id}/personalize` — Simulated client status, historical telemetry replay, and local fine-tuning.
- `POST /api/federated/train`, `GET /api/federated/status`, `GET /api/federated/rounds`, `GET /api/federated/models` — Flower + FedProx orchestration and model versioning.
- `GET /api/forecast/{client_id}`, `GET /api/optimize/{client_id}` — Multi-horizon GRU forecasts and rule-constrained nutrient optimization.
- `GET/POST /api/crop-cycles`, `POST /api/crop-cycles/{id}/photos`, `/stage`, `/harvest` — Stage review, photo heuristic, and harvest outcome capture; pass `cycle_id` to nutrient optimization for stage-aware targets.
- `GET/POST /api/nutrient-actions` — Operator-only action history and nutrient/pH intervention logging with pre/post readings; records are not pump commands.
- `GET /api/environmental/forecast?stream=inside_station_1` — Four-hour IoT4Lettuce climate replay forecast; streams are `inside_station_1`, `inside_station_2`, `outside`, and `par`.
- `POST /api/sensors/ingest` — Hardware sensor ingestion interface for future physical sensors.
- `GET /api/feedback`, `POST /api/feedback` — Prediction-vs-actual feedback recording and local buffer updates.
- `GET /api/analytics`, `GET/PUT /api/settings` — MAE/RMSE/R² analytics and crop target/FL configuration.

---

## Project Structure

- `ml/datasets/`: Mendeley Data downloader, manual CSV/XLSX importer, schema normalizer, chronological splitter.
- `ml/models/`: PyTorch Multi-Output GRU, preprocessing pipeline persistence, model registry.
- `ml/federated/`: Flower `NumPyClient` with FedProx proximal regularization, Flower server orchestration, client isolation, local personalization.
- `ml/models/environmental_gru.py`, `scripts/train_iot4lettuce_environmental_gru.py`: masked environmental GRU and IoT4Lettuce four-client FedProx simulation.
- `scripts/run_three_dataset_federated_experiment.py`: three-client Mendeley nutrient GRU training, global checkpoint export, and per-seed/per-client test metrics.
- `ml/optimization/`: Rule-constrained reactive & proactive nutrient optimizer with safety bounds and feedback tracking.
- `backend/`: FastAPI application, SQLAlchemy models, Alembic migrations, JWT + RBAC authentication.
- `frontend/`: React + TypeScript + Tailwind CSS + Recharts dashboard (11 sections).
- `nginx/`: Reverse proxy configuration.
- `scripts/`: End-to-end initialization and dataset/model bootstrap scripts.
- `tests/`: Automated unit, integration, and federated isolation test suite.
