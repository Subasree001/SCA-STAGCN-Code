"""
Unified training script for SCA-STAGCN on PEMS03, PEMS04, PEMS07 and PEMS-BAY.

This script reproduces every main result reported in:

    "Wavelet-Attentive SCA-STAGCN: A Scale-Conditioned Adaptive
     Spatio-Temporal Graph Convolutional Network for Traffic Forecasting"

Examples
--------
    # Reproduce PEMS04 main result (alpha = 0.3, levels = 2)
    python train.py --dataset pems04 --alpha 0.3 --levels 2 --epochs 100

    # Reproduce PEMS03 main result (alpha = 0.4)
    python train.py --dataset pems03 --alpha 0.4 --levels 2 --epochs 100

    # Train on GPU
    python train.py --dataset pems04 --enable-cuda

Configuration files matching each reported result are provided under
``configs/`` and can be passed via ``--config configs/pems04.yaml``.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from data_loader import generate_dataset, load_dataset
from metrics import MAE, RMSE, masked_mape_threshold
from stagcn_wavelet import STAGCN_DWT_ATT_SCA


# ------------------------- Fixed architecture hyperparameters -------------------------
KS, KT = 3, 3
BLOCKS = [[1, 32, 64], [64, 32, 128]]
N_DAYS = 288             # 5-min samples per 24h
NUM_TIMESTEPS_INPUT = 12
NUM_TIMESTEPS_OUTPUT = 12

# Dataset-specific optimal blend alpha (from the paper)
DEFAULT_ALPHA = {
    "pems03": 0.4,
    "pems04": 0.3,
    "pems07": 0.3,
    "pems_bay": 0.3,
}


def load_yaml_config(path: str) -> dict:
    """Lightweight YAML loader (no PyYAML dependency)."""
    cfg: dict = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip().split("#", 1)[0].strip()
            if value.lower() in ("true", "false"):
                cfg[key] = value.lower() == "true"
            else:
                try:
                    if "." in value or "e" in value.lower():
                        cfg[key] = float(value)
                    else:
                        cfg[key] = int(value)
                except ValueError:
                    cfg[key] = value.strip().strip('"').strip("'")
    return cfg


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SCA-STAGCN: Wavelet-Attentive Scale-Conditioned Adaptive STAGCN",
    )
    p.add_argument("--config", type=str, default=None,
                   help="Optional YAML config to load defaults from "
                        "(CLI flags still override).")
    p.add_argument("--dataset", type=str, default="pems04",
                   choices=["pems03", "pems04", "pems07", "pems_bay"],
                   help="Which dataset to train on.")
    p.add_argument("--data-dir", type=str, default="datasets",
                   help="Directory containing the .npz dataset file(s).")
    p.add_argument("--levels", type=int, default=2,
                   help="DWT decomposition levels (default: 2).")
    p.add_argument("--alpha", type=float, default=None,
                   help="Blend coefficient between base and scale adjacencies "
                        "(default: dataset-specific).")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--mae-weight", type=float, default=0.05,
                   help="Weight on MAE term in MSE+w*MAE training loss.")
    p.add_argument("--lambda-sc", type=float, default=0.0,
                   help="Scale-consistency regularization weight "
                        "(0.0 disables the auxiliary loss).")
    p.add_argument("--seed", type=int, default=66)
    p.add_argument("--enable-cuda", action="store_true",
                   help="Use CUDA if available.")
    p.add_argument("--save-dir", type=str, default="checkpoints",
                   help="Directory to save the best checkpoint.")
    p.add_argument("--filename", type=str, default=None,
                   help="Checkpoint base name (default: <dataset>_sca_stagcn).")
    return p


def apply_config(args: argparse.Namespace) -> argparse.Namespace:
    """Merge a YAML config into args (CLI flags win)."""
    if args.config is None:
        return args
    cfg = load_yaml_config(args.config)
    defaults = build_argparser().parse_args([])
    for key, value in cfg.items():
        attr = key.replace("-", "_")
        if hasattr(args, attr):
            if getattr(args, attr) == getattr(defaults, attr, None):
                setattr(args, attr, value)
    return args


def train_one_epoch(
    net, training_input, training_target, optimizer, loss_criterion,
    scaler, args, epoch_num: int,
) -> float:
    permutation = torch.randperm(training_input.shape[0])
    epoch_losses = []
    pbar = tqdm(
        range(0, training_input.shape[0] - args.batch_size + 1, args.batch_size),
        desc=f"Epoch {epoch_num}/{args.epochs} [train]",
        ncols=100,
        leave=False,
    )
    for i in pbar:
        net.train()
        optimizer.zero_grad(set_to_none=True)
        indices = permutation[i : i + args.batch_size]
        X_batch = training_input[indices].to(args.device)
        y_batch = training_target[indices].to(args.device)

        with autocast(enabled=torch.cuda.is_available()):
            if args.lambda_sc > 0.0:
                pred_final, pred_scales = net(X_batch, return_scales=True)
                loss_main = torch.mean(torch.abs(pred_final - y_batch))
                if pred_scales:
                    loss_sc = sum(
                        torch.mean(torch.abs(p - pred_final.detach()))
                        for p in pred_scales
                    ) / float(len(pred_scales))
                else:
                    loss_sc = torch.zeros((), device=y_batch.device)
                loss = loss_main + args.lambda_sc * loss_sc
            else:
                pred_final = net(X_batch)
                mse_loss = loss_criterion(pred_final, y_batch)
                mae_loss = torch.mean(torch.abs(pred_final - y_batch))
                loss = mse_loss + args.mae_weight * mae_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        epoch_losses.append(float(loss.detach().cpu().numpy()))
        pbar.set_postfix({"loss": f"{epoch_losses[-1]:.4f}"})

    return float(np.mean(epoch_losses)) if epoch_losses else float("inf")


def evaluate_split(
    net, X_data, Y_data, args, means, stds,
) -> tuple:
    """Evaluate a held-out split; return (loss, un-normalized predictions, targets)."""
    net.eval()
    loss_criterion = nn.MSELoss()
    losses = []
    out_full: Optional[torch.Tensor] = None
    with torch.no_grad():
        for i in range(0, X_data.shape[0] - args.batch_size + 1, args.batch_size):
            X_b = X_data[i : i + args.batch_size].to(args.device)
            y_b = Y_data[i : i + args.batch_size].to(args.device)
            with autocast(enabled=torch.cuda.is_available()):
                out = net(X_b)
                losses.append(loss_criterion(out, y_b).item())
            out_full = out if out_full is None else torch.cat([out_full, out], dim=0)
    used = (X_data.shape[0] // args.batch_size) * args.batch_size
    pred = out_full.detach().cpu().numpy() * stds[0, 0, 0] + means[0, 0, 0]
    true = Y_data[:used].detach().cpu().numpy() * stds[0, 0, 0] + means[0, 0, 0]
    return float(np.mean(losses)) if losses else float("inf"), pred, true


def main() -> None:
    args = build_argparser().parse_args()
    args = apply_config(args)

    if args.alpha is None:
        args.alpha = DEFAULT_ALPHA.get(args.dataset, 0.3)
    if args.filename is None:
        args.filename = f"{args.dataset}_sca_stagcn"

    args.device = torch.device(
        "cuda" if args.enable_cuda and torch.cuda.is_available() else "cpu"
    )

    print("=" * 80)
    print(" SCA-STAGCN training")
    print("=" * 80)
    print(json.dumps(
        {k: (str(v) if not isinstance(v, (int, float, bool, str)) else v)
         for k, v in vars(args).items()},
        indent=2,
    ))

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"\n[INFO] Loading dataset: {args.dataset}")
    A, X, means, stds = load_dataset(args.dataset, data_dir=args.data_dir)
    print(f"[INFO] Dataset loaded: {X.shape[0]} nodes, {X.shape[2]} time steps")

    n_route = X.shape[0]
    split1 = int(X.shape[2] * 0.6)
    split2 = int(X.shape[2] * 0.8)
    train_raw = X[:, :, :split1]
    val_raw = X[:, :, split1:split2]
    test_raw = X[:, :, split2:]

    train_input, train_target = generate_dataset(
        train_raw, NUM_TIMESTEPS_INPUT, NUM_TIMESTEPS_OUTPUT,
    )
    val_input, val_target = generate_dataset(
        val_raw, NUM_TIMESTEPS_INPUT, NUM_TIMESTEPS_OUTPUT,
    )
    test_input, test_target = generate_dataset(
        test_raw, NUM_TIMESTEPS_INPUT, NUM_TIMESTEPS_OUTPUT,
    )
    print(
        f"[INFO] #samples  train={train_input.shape[0]}  "
        f"val={val_input.shape[0]}  test={test_input.shape[0]}"
    )

    print(f"\n[INFO] Building SCA-STAGCN (alpha={args.alpha}, levels={args.levels})")
    net = STAGCN_DWT_ATT_SCA(
        KS, KT, BLOCKS,
        NUM_TIMESTEPS_INPUT, n_route, args.dropout, NUM_TIMESTEPS_OUTPUT,
        train_input.shape[1], A, N_DAYS,
        use_wavelet=True,
        levels=args.levels,
        blend_alpha=args.alpha,
        adaptive_scale=True,
    ).to(args.device)

    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"[INFO] Total parameters     : {total:,}")
    print(f"[INFO] Trainable parameters : {trainable:,}")
    print(f"[INFO] Device               : {args.device}")

    optimizer = torch.optim.Adam(
        net.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.7, patience=5, min_lr=1e-5, threshold=1e-3,
    )
    loss_criterion = nn.MSELoss()
    scaler = GradScaler(enabled=torch.cuda.is_available())

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"{args.filename}.pkl")

    best_val_mae = float("inf")
    train_history: list = []
    val_history: list = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            net, train_input, train_target, optimizer,
            loss_criterion, scaler, args, epoch_num=epoch,
        )
        train_history.append(train_loss)

        val_loss, val_pred, val_true = evaluate_split(
            net, val_input, val_target, args, means, stds,
        )
        val_history.append(val_loss)
        val_mae = MAE(val_true, val_pred)
        scheduler.step(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(net.state_dict(), ckpt_path)
            print(f"  [Epoch {epoch:3d}]  train={train_loss:.4f}  "
                  f"val={val_loss:.4f}  val_MAE={val_mae:.4f}  *** new best ***")
        else:
            print(f"  [Epoch {epoch:3d}]  train={train_loss:.4f}  "
                  f"val={val_loss:.4f}  val_MAE={val_mae:.4f}")

    np.save(os.path.join(args.save_dir, f"{args.filename}_train_losses.npy"),
            np.array(train_history))
    np.save(os.path.join(args.save_dir, f"{args.filename}_val_losses.npy"),
            np.array(val_history))

    print("\n" + "=" * 80)
    print(" FINAL TEST")
    print("=" * 80)
    net.load_state_dict(torch.load(ckpt_path, map_location=args.device))
    test_loss, test_pred, test_true = evaluate_split(
        net, test_input, test_target, args, means, stds,
    )
    mae = MAE(test_true, test_pred)
    rmse = RMSE(test_true, test_pred)
    mape = masked_mape_threshold(test_true, test_pred, min_target=5.0)
    print(f"Test loss : {test_loss:.4f}")
    print(f"Test MAE  : {mae:.4f}")
    print(f"Test RMSE : {rmse:.4f}")
    print(f"Test MAPE : {mape:.4f}%")

    results_path = os.path.join(args.save_dir, f"{args.filename}_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(f"SCA-STAGCN results on {args.dataset.upper()}\n")
        f.write(f"alpha={args.alpha}  levels={args.levels}  "
                f"dropout={args.dropout}  lr={args.lr}\n")
        f.write(f"Total params: {total:,}\n")
        f.write(f"Test MAE  : {mae:.4f}\n")
        f.write(f"Test RMSE : {rmse:.4f}\n")
        f.write(f"Test MAPE : {mape:.4f}%\n")
    print(f"\n[INFO] Results written to {results_path}")
    print(f"[INFO] Best checkpoint saved at {ckpt_path}")


if __name__ == "__main__":
    main()
