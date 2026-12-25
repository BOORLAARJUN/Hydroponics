"""Initialize DB, download public datasets, prepare client partitions, and train initial global model."""

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure repo root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.auth import ensure_default_users
from backend.app.config import settings
from backend.app.database import Base, SessionLocal, engine
from backend.app.models.db_models import TrainingRun
from backend.app.services.ml_service import execute_dataset_pipeline, run_federated_job_sync

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("init_system")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap FedHydro database, datasets, and global model.")
    parser.add_argument("--rounds", type=int, default=settings.FL_NUM_ROUNDS, help="Number of FL rounds")
    parser.add_argument("--epochs", type=int, default=settings.FL_LOCAL_EPOCHS, help="Local epochs per round")
    parser.add_argument("--skip-train", action="store_true", help="Skip initial federated training")
    args = parser.parse_args()

    logger.info("1/3 Creating database tables and seeding default users...")
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        ensure_default_users(db)

        logger.info("2/3 Acquiring public Mendeley datasets and preparing isolated client partitions...")
        summary = execute_dataset_pipeline(db, force_download=False)
        logger.info("Prepared %d simulated federated clients.", len(summary))

        if not args.skip_train:
            run_id = datetime.now(timezone.utc).strftime("init_%Y%m%d_%H%M%S")
            db.add(
                TrainingRun(
                    run_id=run_id,
                    status="running",
                    num_rounds=args.rounds,
                    current_round=0,
                    local_epochs=args.epochs,
                    batch_size=settings.FL_BATCH_SIZE,
                    learning_rate=settings.FL_LEARNING_RATE,
                    proximal_mu=settings.FEDPROX_MU,
                    fraction_fit=1.0,
                )
            )
            db.commit()
            logger.info("3/3 Running initial Flower FedProx training (%d rounds)...", args.rounds)
            run_federated_job_sync(
                run_id=run_id,
                num_rounds=args.rounds,
                local_epochs=args.epochs,
                batch_size=settings.FL_BATCH_SIZE,
                learning_rate=settings.FL_LEARNING_RATE,
                proximal_mu=settings.FEDPROX_MU,
                fraction_fit=1.0,
            )
            logger.info("Initialization complete!")
    finally:
        db.close()


if __name__ == "__main__":
    main()
