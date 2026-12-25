"""Tests for nutrient optimization, feedback recording, FastAPI endpoints, and RBAC."""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ml.optimization.feedback import append_feedback_to_client_buffer, compute_prediction_error
from ml.optimization.optimizer import CROP_TARGET_DEFAULTS, NutrientOptimizer


def test_nutrient_optimizer_reactive_proactive_and_safety():
    opt = NutrientOptimizer(targets=CROP_TARGET_DEFAULTS["Lettuce (Hydroponic)"])
    res = opt.evaluate(
        current={"tds_ppm": 400.0, "ph": 6.0, "ec_ms_cm": None},
        predicted={"tds_ppm": 380.0, "ph": 6.9, "ec_ms_cm": None},
    )
    by_param = {r.parameter: r for r in res.recommendations}
    assert by_param["TDS"].action == "ADD_NUTRIENTS"
    assert by_param["TDS"].trigger_mode == "reactive"
    assert by_param["pH"].action == "PH_DOWN"
    assert by_param["pH"].trigger_mode == "proactive"
    assert "EC" not in by_param  # Unavailable parameter must not generate fake recommendation
    assert "intentionally omitted" in by_param["TDS"].dosing_note


def test_feedback_error_and_buffer(tmp_path: Path):
    errs = compute_prediction_error({"tds_ppm": 700.0, "ph": 6.2}, {"tds_ppm": 680.0, "ph": 6.2})
    assert errs["tds_ppm"]["abs_error"] == 20.0
    assert errs["ph"]["signed_error"] == 0.0
    fb_path = append_feedback_to_client_buffer(tmp_path, "2025-01-01T00:00:00", {"tds_ppm": 680.0, "ph": 6.2})
    assert fb_path.exists()


def test_fastapi_endpoints_and_rbac(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "test_api.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))

    # Reload config & database for isolated test DB
    from backend.app.config import Settings
    import backend.app.config as cfg_mod
    import backend.app.database as db_mod
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    cfg_mod.settings = Settings(
        DATABASE_URL=f"sqlite:///{db_path}",
        DATA_DIR=tmp_path / "data",
        MODELS_DIR=tmp_path / "models",
    )
    db_mod.engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    db_mod.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=db_mod.engine)

    import backend.app.main as main_mod
    main_mod.engine = db_mod.engine
    main_mod.SessionLocal = db_mod.SessionLocal

    with TestClient(main_mod.app) as client:
        # 1. Health check works unauthenticated and reports global_model_trained=False
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["global_model_trained"] is False

        # 2. Protected endpoint rejects unauthenticated
        assert client.get("/api/clients").status_code == 401

        # 3. Login as operator & verify RBAC on admin-only endpoint
        op_tok = client.post(
            "/api/auth/login",
            data={"username": "operator", "password": "operator123_change_me"},
        ).json()["access_token"]
        assert (
            client.post("/api/datasets/prepare", headers={"Authorization": f"Bearer {op_tok}"}).status_code
            == 403
        )

        # 4. Login as admin & test sensor ingest + feedback + settings
        adm_tok = client.post(
            "/api/auth/login",
            data={"username": "admin", "password": "admin123_change_me"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {adm_tok}"}

        ing = client.post(
            "/api/sensors/ingest",
            headers=headers,
            json={"client_id": "test_unit", "timestamp": "2025-03-01T12:00:00Z", "tds_ppm": 650.0, "ph": 6.1},
        )
        assert ing.status_code == 200

        fb = client.post(
            "/api/feedback",
            headers=headers,
            json={
                "client_id": "test_unit",
                "timestamp": "2025-03-01T12:15:00Z",
                "predicted": {"tds_ppm": 660.0},
                "actual": {"tds_ppm": 650.0},
                "intervention_taken": "NONE",
                "notes": "Test feedback",
            },
        )
        assert fb.status_code == 200
        assert fb.json()["errors"]["tds_ppm"]["abs_error"] == 10.0

        st = client.get("/api/settings", headers=headers)
        assert st.status_code == 200
        assert "crop_targets" in st.json()
