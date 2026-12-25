# Federated AI-Based Adaptive Hydroponic Nutrient Optimization System

A production-oriented, full-stack hydroponic monitoring, forecasting, and nutrient optimization platform powered by **Federated Machine Learning (Flower + FedProx)** and **PyTorch GRU** time-series forecasting.

> **Simulation Notice:** All federated clients in this platform are **simulated independent hydroponic systems** partitioned from genuine, publicly available Mendeley Data datasets. Raw local datasets remain strictly isolated within each client's local storage directory (`data/clients/<client_id>/`); only model weight updates and evaluation metrics are exchanged with the central federated server. This system does not claim real-world multi-farm hardware deployment.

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
|  9 Dashboard Sections     |                       |  Feedback, FL Orchestration |
+---------------------------+                       +-------------+---------------+
                                                                  |
                                                    +-------------v-------------+
                                                    |   ML & Federated Layer    |
                                                    |  PyTorch Multi-Output GRU |
                                                    |  Flower + FedProx Server  |
                                                    |  Isolated Client Partitions|
                                                    +---------------------------+
```

---

## Public Datasets & Provenance

All training and evaluation data come from verified public datasets on Mendeley Data (CC BY 4.0):

| # | Dataset Name | DOI & URL | License | Records | Observed Parameters | Sampling & Limitations |
|---|---|---|---|---|---|---|
| 1 | **Water Quality Parameters for Lettuce Aquaponic System using IoT Sensors** | `10.17632/447dppnf9h.1` ([Mendeley](https://data.mendeley.com/datasets/447dppnf9h/1)) | CC BY 4.0 | 118,286 | `water_pH` (6.5–8.5), `TDS` (241–498 ppm), `water_temp` (24.0–26.19 °C) | Irregular sub-minute/minute IoT logs (2023-01-26 to 2023-03-22). No EC, ambient temp, humidity, or light. |
| 2 | **Hydroponic Lettuce TDS Time-Series Dataset** | `10.17632/kjkpy2zv7m.1` ([Mendeley](https://data.mendeley.com/datasets/kjkpy2zv7m/1)) | CC BY 4.0 | 4,320 | `TDS` (550–961 ppm) | Uniform 5-minute intervals (2026-01-17 to 2026-01-31). Single nutrient variable (`TDS`); pH, EC, and water temp are unavailable and masked. |
| 3 | **HydroGrowNet of Batavia Dataset** | `10.17632/g6cm3v3wdp.5` ([Mendeley](https://data.mendeley.com/datasets/g6cm3v3wdp/5)) | CC BY 4.0 | ~2,071 hourly air + twice-daily portable water logs | `pH`, `EC` (mS/cm), `TDS` (converted from ppt to ppm), `water_temp`, `air_temp`, `humidity` (RH%), `light_lux`, `co2_ppm` | Three 30-day Batavia lettuce experiments (EXP.1–EXP.3). Water parameters measured twice daily (10:00 & 14:00) via portable meter; air telemetry logged hourly. |

### Missing-Feature & Schema Harmonization Policy
- **No synthetic fabrication:** Missing sensors in any dataset are **never** fabricated or imputed as real observations.
- **Common Feature Schema:** All clients map their available columns into a canonical schema (`tds_ppm`, `ph`, `ec_ms_cm`, `water_temp_c`, `air_temp_c`, `humidity_pct`, `light_lux`, `co2_ppm`) paired with explicit binary availability masks (`has_tds`, `has_ph`, `has_ec`, `has_water_temp`, `has_air_temp`, `has_humidity`, `has_light`, `has_co2`).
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
3. Initialize database, download datasets, prepare isolated client partitions, and train the initial global federated model:
   ```bash
   docker compose exec -T backend python scripts/init_system.py --rounds 5 --epochs 3
   ```
4. Open the dashboard at `http://localhost` (API docs at `http://localhost/api/docs`).
5. Shutdown:
   ```bash
   docker compose down
   ```

---

## Key API Endpoints

- `GET /api/health` — Backend, PostgreSQL, and global model training status.
- `POST /api/auth/login` — JWT authentication (`admin` / `operator` roles).
- `GET /api/datasets`, `POST /api/datasets/prepare`, `POST /api/datasets/import` — Dataset provenance, acquisition, and manual CSV/XLSX import.
- `GET /api/clients`, `GET /api/clients/{client_id}/readings`, `POST /api/clients/{client_id}/personalize` — Simulated client status, historical telemetry replay, and local fine-tuning.
- `POST /api/federated/train`, `GET /api/federated/status`, `GET /api/federated/rounds`, `GET /api/federated/models` — Flower + FedProx orchestration and model versioning.
- `GET /api/forecast/{client_id}`, `GET /api/optimize/{client_id}` — Multi-horizon GRU forecasts and rule-constrained nutrient optimization.
- `POST /api/sensors/ingest` — Hardware sensor ingestion interface for future physical sensors.
- `GET /api/feedback`, `POST /api/feedback` — Prediction-vs-actual feedback recording and local buffer updates.
- `GET /api/analytics`, `GET/PUT /api/settings` — MAE/RMSE/R² analytics and crop target/FL configuration.

---

## Project Structure

- `ml/datasets/`: Mendeley Data downloader, manual CSV/XLSX importer, schema normalizer, chronological splitter.
- `ml/models/`: PyTorch Multi-Output GRU, preprocessing pipeline persistence, model registry.
- `ml/federated/`: Flower `NumPyClient` with FedProx proximal regularization, Flower server orchestration, client isolation, local personalization.
- `ml/optimization/`: Rule-constrained reactive & proactive nutrient optimizer with safety bounds and feedback tracking.
- `backend/`: FastAPI application, SQLAlchemy models, Alembic migrations, JWT + RBAC authentication.
- `frontend/`: React + TypeScript + Tailwind CSS + Recharts dashboard (9 sections).
- `nginx/`: Reverse proxy configuration.
- `scripts/`: End-to-end initialization and dataset/model bootstrap scripts.
- `tests/`: Automated unit, integration, and federated isolation test suite.
