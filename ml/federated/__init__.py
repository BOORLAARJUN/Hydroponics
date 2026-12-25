"""Flower-based Federated Learning with FedProx, client isolation, and local personalization."""

from ml.federated.client import HydroponicFlowerClient, personalize_local_model
from ml.federated.server import run_federated_training

__all__ = [
    "HydroponicFlowerClient",
    "personalize_local_model",
    "run_federated_training",
]
