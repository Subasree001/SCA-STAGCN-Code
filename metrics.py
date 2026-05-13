"""
Forecasting evaluation metrics used in SCA-STAGCN.

All functions operate on dense numpy arrays in the *original* (un-normalized)
scale. Standard practice in the traffic forecasting literature is to compute
MAPE on entries whose ground-truth flow is above a small threshold (here 5)
to avoid numerical issues from near-zero values; both ``masked_mape_np``
(null-value masking) and ``masked_mape_threshold`` (magnitude masking)
are provided.
"""

from __future__ import annotations

import numpy as np


def MAE(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def RMSE(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def MSE(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error."""
    return float(np.mean((y_true - y_pred) ** 2))


def masked_mape_np(y_true: np.ndarray, y_pred: np.ndarray, null_val: float = np.nan) -> float:
    """Masked Mean Absolute Percentage Error (in %)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            mask = np.not_equal(y_true, null_val)
        mask = mask.astype("float32")
        mask /= np.mean(mask)
        mape = np.abs(np.divide(np.subtract(y_pred, y_true).astype("float32"), y_true))
        mape = np.nan_to_num(mask * mape)
        return float(np.mean(mape) * 100)


def masked_mape_threshold(
    y_true: np.ndarray, y_pred: np.ndarray, min_target: float = 5.0
) -> float:
    """
    MAPE computed only on samples with ``|y_true| >= min_target``.

    Returns a percentage. Standard threshold in PEMS papers is 5.
    """
    y_true = y_true.astype("float32")
    y_pred = y_pred.astype("float32")
    mask = (y_true >= min_target).astype("float32")
    if mask.mean() == 0:
        return float("nan")
    mask /= mask.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.abs((y_pred - y_true) / np.clip(np.abs(y_true), a_min=1e-6, a_max=None))
        mape = np.nan_to_num(mask * mape)
        return float(np.mean(mape) * 100.0)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE in percentage; stable near zero."""
    y_true = y_true.astype("float32")
    y_pred = y_pred.astype("float32")
    denom = np.abs(y_true) + np.abs(y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = 2.0 * np.abs(y_pred - y_true) / np.clip(denom, a_min=1e-6, a_max=None)
        val = np.nan_to_num(val)
        return float(np.mean(val) * 100.0)
