"""
Dataset loading and sequence generation utilities for SCA-STAGCN.

Supported datasets
------------------
- PEMS03     : `<data_dir>/PEMS03.npz`
- PEMS04     : `<data_dir>/PEMS04.npz` (or `pems04.npz`)
- PEMS07     : `<data_dir>/PEMS07.npz`
- PEMS-BAY   : `<data_dir>/PEMS-BAY.npz`  (or METR-LA-style `metr_la.npz`)

All loaders return a 4-tuple ``(A, X, means, stds)`` where:
- ``A``     : adjacency matrix of shape [N, N]
- ``X``     : normalized data tensor of shape [N, F, T]
- ``means`` : np.ndarray of shape [1, 1, 1] used for de-normalization
- ``stds``  : np.ndarray of shape [1, 1, 1] used for de-normalization
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch


def _load_npz_data(npz_path: str) -> np.ndarray:
    """Load a PEMS-style .npz file expected to have key 'data' with shape [T, N, F]."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"Dataset file not found: {npz_path}. "
            "See datasets/README.md for download instructions."
        )
    data_npz = np.load(npz_path)
    if "data" not in data_npz:
        raise KeyError(f"Expected key 'data' in {npz_path}")
    data = data_npz["data"].astype(np.float32)
    if data.ndim != 3:
        raise ValueError(
            f"Expected data with 3 dims (T, N, F), got {data.shape}"
        )
    return data


def _build_outputs(
    data: np.ndarray, num_nodes: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply global z-score normalization and return (A, X, means, stds)."""
    mean = float(data.mean())
    std = float(data.std() + 1e-6)
    data_norm = (data - mean) / std
    X = np.transpose(data_norm, (1, 2, 0)).astype(np.float32)
    A = np.eye(num_nodes, dtype=np.float32)
    means = np.array([[[mean]]], dtype=np.float32)
    stds = np.array([[[std]]], dtype=np.float32)
    return A, X, means, stds


def load_pems03_data(data_dir: str = "datasets") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and normalize the PEMS03 dataset."""
    data = _load_npz_data(os.path.join(data_dir, "PEMS03.npz"))
    return _build_outputs(data, num_nodes=data.shape[1])


def load_pems04_data(data_dir: str = "datasets") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and normalize the PEMS04 dataset."""
    path = os.path.join(data_dir, "PEMS04.npz")
    if not os.path.exists(path):
        path = os.path.join(data_dir, "pems04.npz")
    data = _load_npz_data(path)
    return _build_outputs(data, num_nodes=data.shape[1])


def load_pems07_data(data_dir: str = "datasets") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and normalize the PEMS07 dataset."""
    data = _load_npz_data(os.path.join(data_dir, "PEMS07.npz"))
    return _build_outputs(data, num_nodes=data.shape[1])


def load_pems_bay_data(data_dir: str = "datasets") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and normalize the PEMS-BAY dataset.

    Falls back to ``metr_la.npz`` in the same folder if ``PEMS-BAY.npz`` is
    not available (the two share the same loader interface in this project).
    """
    candidates = [
        os.path.join(data_dir, "PEMS-BAY.npz"),
        os.path.join(data_dir, "pems_bay.npz"),
        os.path.join(data_dir, "metr_la.npz"),
        os.path.join(data_dir, "METR-LA.npz"),
    ]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        raise FileNotFoundError(
            "Could not find PEMS-BAY data. Looked for: " + ", ".join(candidates)
        )
    data = _load_npz_data(path)
    return _build_outputs(data, num_nodes=data.shape[1])


def load_dataset(name: str, data_dir: str = "datasets"):
    """Convenience dispatcher used by the unified training/evaluation scripts."""
    name = name.lower().strip()
    loaders = {
        "pems03": load_pems03_data,
        "pems04": load_pems04_data,
        "pems07": load_pems07_data,
        "pems_bay": load_pems_bay_data,
        "pemsbay": load_pems_bay_data,
    }
    if name not in loaders:
        raise ValueError(
            f"Unknown dataset '{name}'. Supported: {sorted(loaders.keys())}"
        )
    return loaders[name](data_dir=data_dir)


def generate_dataset(
    original_data: np.ndarray,
    num_timesteps_input: int,
    num_timesteps_output: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate sliding-window input/target sequences for spatio-temporal forecasting.

    Parameters
    ----------
    original_data : np.ndarray
        Array of shape [N, F, T] (nodes, features, timesteps).
    num_timesteps_input : int
        Length of the input window.
    num_timesteps_output : int
        Forecast horizon (number of future time steps to predict).

    Returns
    -------
    inputs : torch.Tensor
        Tensor of shape [B, F, T_in, N] (model-ready layout).
    targets : torch.Tensor
        Tensor of shape [B, N, T_out] (per-node multi-step targets).
    """
    if original_data.ndim != 3:
        raise ValueError(
            f"Expected original_data with shape [N, F, T], got {original_data.shape}"
        )

    num_nodes, num_features, num_timesteps = original_data.shape
    T_in, T_out = num_timesteps_input, num_timesteps_output

    if num_timesteps < T_in + T_out:
        raise ValueError(
            f"Not enough timesteps ({num_timesteps}) for "
            f"T_in={T_in} and T_out={T_out}"
        )

    input_list, target_list = [], []
    for t in range(num_timesteps - T_in - T_out + 1):
        x_slice = original_data[:, :, t : t + T_in]
        y_slice = original_data[:, 0, t + T_in : t + T_in + T_out]
        input_list.append(x_slice)
        target_list.append(y_slice)

    inputs_np = np.stack(input_list, axis=0)
    targets_np = np.stack(target_list, axis=0)
    inputs_np = np.transpose(inputs_np, (0, 2, 3, 1))

    inputs = torch.from_numpy(inputs_np.astype(np.float32))
    targets = torch.from_numpy(targets_np.astype(np.float32))
    return inputs, targets
