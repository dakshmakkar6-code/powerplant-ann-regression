"""Utility functions: loading data, preprocessing, metrics, seeding."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class SplitData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler


def set_seed(seed: int) -> None:
    """Set RNG seed for `random`, `numpy`, and `torch`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # safe even if no GPU


def load_dataframe(data_path: str) -> pd.DataFrame:
    """Load CSV dataset from `data_path` into a DataFrame."""
    return pd.read_csv(data_path)


def make_splits(
    df: pd.DataFrame,
    target_col: str = "PE",
    test_size: float = 0.2,
    seed: int = 42,
) -> SplitData:
    """Split data, fit scaler on train, transform both splits."""
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return SplitData(
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train.to_numpy(dtype=np.float32),
        y_test=y_test.to_numpy(dtype=np.float32),
        scaler=scaler,
    )


def mse(pred: np.ndarray, true: np.ndarray) -> float:
    """Compute mean squared error."""
    pred = pred.reshape(-1)
    true = true.reshape(-1)
    return float(np.mean((pred - true) ** 2))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return regression metrics."""
    return {
        "mse": mse(y_pred, y_true),
        "r2": float(r2_score(y_true.reshape(-1), y_pred.reshape(-1))),
    }


def save_json(obj: dict, path: str) -> None:
    """Save `obj` as pretty JSON to `path` (creates parent dirs)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
