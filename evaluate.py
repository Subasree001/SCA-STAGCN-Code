"""
Unified multi-step evaluation script for SCA-STAGCN.

Loads a checkpoint produced by ``train.py`` and reports the MAE / RMSE / MAPE
metrics at the forecast horizons of 15, 30 and 60 minutes (i.e. the 3rd, 6th
and 12th predicted steps for the standard 5-minute PEMS sampling rate).

Example
-------
    python evaluate.py --dataset pems04 \
                       --checkpoint checkpoints/pems04_sca_stagcn.pkl \
                       --alpha 0.3
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import torch
from torch.cuda.amp import autocast
from tqdm import tqdm

from data_loader import generate_dataset, load_dataset
from metrics import MAE, RMSE, masked_mape_threshold
from stagcn_wavelet import STAGCN_DWT_ATT_SCA


KS, KT = 3, 3
BLOCKS = [[1, 32, 64], [64, 32, 128]]
N_DAYS = 288
NUM_TIMESTEPS_INPUT = 12
NUM_TIMESTEPS_OUTPUT = 12

DEFAULT_ALPHA = {"pems03": 0.4, "pems04": 0.3, "pems07": 0.3, "pems_bay": 0.3}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-step evaluation for SCA-STAGCN.")
    p.add_argument("--dataset", required=True,
                   choices=["pems03", "pems04", "pems07", "pems_bay"])
    p.add_argument("--checkpoint", required=True,
                   help="Path to a .pkl state_dict checkpoint produced by train.py")
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--levels", type=int, default=2)
    p.add_argument("--alpha", type=float, default=None,
                   help="Blend coefficient used at training time "
                        "(default: dataset-specific).")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--enable-cuda", action="store_true")
    p.add_argument("--seed", type=int, default=66)
    p.add_argument("--save-predictions", type=str, default=None,
                   help="Optional .npz path; saves predictions and ground truth.")
    return p.parse_args()


def run_inference(
    net, test_input: torch.Tensor, batch_size: int, device: torch.device,
) -> torch.Tensor:
    net.eval()
    out_full = None
    with torch.no_grad():
        for i in tqdm(
            range(0, test_input.shape[0] - batch_size + 1, batch_size),
            desc="[eval]", ncols=100, leave=False,
        ):
            batch = test_input[i : i + batch_size].to(device)
            with autocast(enabled=torch.cuda.is_available()):
                out = net(batch)
            out_full = out if out_full is None else torch.cat([out_full, out], dim=0)
    return out_full


def report_horizon_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, horizons=(3, 6, 12)
) -> list:
    """y_*: shape [B, N, T]. Returns list of dict per horizon."""
    rows = []
    for k in horizons:
        idx = k - 1
        yt = y_true[..., idx]
        yp = y_pred[..., idx]
        rows.append({
            "horizon": k,
            "minutes": k * 5,
            "mae": MAE(yt, yp),
            "rmse": RMSE(yt, yp),
            "mape": masked_mape_threshold(yt, yp, min_target=5.0),
        })
    return rows


def main() -> None:
    args = parse_args()
    if args.alpha is None:
        args.alpha = DEFAULT_ALPHA.get(args.dataset, 0.3)
    device = torch.device(
        "cuda" if args.enable_cuda and torch.cuda.is_available() else "cpu"
    )

    print("=" * 80)
    print(f" SCA-STAGCN multi-step evaluation - {args.dataset.upper()}")
    print(f" checkpoint = {args.checkpoint}")
    print(f" alpha = {args.alpha}, levels = {args.levels}")
    print("=" * 80)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    A, X, means, stds = load_dataset(args.dataset, data_dir=args.data_dir)
    split1 = int(X.shape[2] * 0.6)
    split2 = int(X.shape[2] * 0.8)
    test_raw = X[:, :, split2:]
    test_input, test_target = generate_dataset(
        test_raw, NUM_TIMESTEPS_INPUT, NUM_TIMESTEPS_OUTPUT,
    )
    print(f"[INFO] Test samples: {test_input.shape[0]}")

    net = STAGCN_DWT_ATT_SCA(
        KS, KT, BLOCKS,
        NUM_TIMESTEPS_INPUT, X.shape[0], args.dropout, NUM_TIMESTEPS_OUTPUT,
        test_input.shape[1], A, N_DAYS,
        use_wavelet=True, levels=args.levels,
        blend_alpha=args.alpha, adaptive_scale=True,
    ).to(device)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    net.load_state_dict(torch.load(args.checkpoint, map_location=device))

    out_full = run_inference(net, test_input, args.batch_size, device)
    used = (test_input.shape[0] // args.batch_size) * args.batch_size

    pred = out_full.detach().cpu().numpy() * stds[0, 0, 0] + means[0, 0, 0]
    true = test_target[:used].detach().cpu().numpy() * stds[0, 0, 0] + means[0, 0, 0]

    mae_all = MAE(true, pred)
    rmse_all = RMSE(true, pred)
    mape_all = masked_mape_threshold(true, pred, min_target=5.0)
    print("\nAverage over all 12 horizons:")
    print(f"  MAE  : {mae_all:.4f}")
    print(f"  RMSE : {rmse_all:.4f}")
    print(f"  MAPE : {mape_all:.4f}%")

    rows = report_horizon_metrics(true, pred, horizons=(3, 6, 12))
    print("\nPer-horizon metrics:")
    print(f"  {'horizon':<10}{'minutes':<10}{'MAE':<10}{'RMSE':<10}{'MAPE':<10}")
    for r in rows:
        print(f"  {r['horizon']:<10}{r['minutes']:<10}{r['mae']:<10.4f}"
              f"{r['rmse']:<10.4f}{r['mape']:<10.4f}")

    if args.save_predictions:
        os.makedirs(os.path.dirname(args.save_predictions) or ".", exist_ok=True)
        np.savez(args.save_predictions, predictions=pred, targets=true)
        print(f"\n[INFO] Predictions saved to {args.save_predictions}")


if __name__ == "__main__":
    main()
