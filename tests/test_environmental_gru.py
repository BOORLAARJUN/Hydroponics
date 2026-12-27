import numpy as np
import pandas as pd
import torch

from ml.models.environmental_gru import EnvironmentalGRU, masked_mse
from scripts.train_iot4lettuce_environmental_gru import make_sequences, split_streams


def test_environmental_sequences_keep_missing_target_masks():
    index = pd.date_range("2024-01-01", periods=40, freq="h")
    frame = pd.DataFrame(
        {
            "temperature_c": np.linspace(18, 24, 40),
            "humidity_pct": np.linspace(50, 70, 40),
            "par_umol_m2_s": np.nan,
        },
        index=index,
    )
    frame.iloc[20, 0] = np.nan
    x, y, mask = make_sequences(frame, np.array([20, 60, 100]), np.array([5, 20, 100]))
    assert x.shape[1:] == (12, 6)
    assert y.shape[1:] == (4, 3)
    assert mask[:, :, 2].sum() == 0
    assert x[:, :, 3:].sum() > 0


def test_iot4lettuce_client_splits_are_chronological_with_gap():
    index = pd.date_range("2024-01-01", periods=200, freq="h")
    frame = pd.DataFrame(
        {"temperature_c": np.arange(200), "humidity_pct": 50.0, "par_umol_m2_s": np.nan},
        index=index,
    )
    parts, _ = split_streams({"inside": frame})
    train = parts["inside"]["train"]
    val = parts["inside"]["val"]
    test = parts["inside"]["test"]
    assert train.index.max() < val.index.min()
    assert (val.index.min() - train.index.max()).total_seconds() / 3600 >= 16
    assert test.index.min() > val.index.max()


def test_environmental_gru_outputs_four_steps_for_three_targets():
    model = EnvironmentalGRU()
    result = model(torch.zeros(2, 12, 6))
    assert tuple(result.shape) == (2, 4, 3)
