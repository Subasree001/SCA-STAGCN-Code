"""
Ablation training script for SCA-STAGCN.

Reproduces every ablation variant reported in the paper. The set of
variants is defined in ``VARIANTS`` below:

    baseline           - STAGCN backbone, no wavelet, no SCA
    wavelet_only       - + DWT temporal decomposition, no SCA
    sca_no_wavelet     - + Scale-Conditioned Adjacency, no wavelet
    wavelet_fixed_sca  - DWT + SCA, fixed (non-adaptive) scale fusion
    full_model         - Full SCA-STAGCN (proposed)
    levels_{1,3}       - Sensitivity to DWT levels
    alpha_{0.0..1.0}   - Sensitivity to graph blend coefficient

Examples
--------
    # Run all variants on PEMS04
    python train_ablation.py --dataset pems04 --variant all

    # Run just the proposed model on PEMS-BAY
    python train_ablation.py --dataset pems_bay --variant full_model

    # Sweep over alpha values on PEMS03
    python train_ablation.py --dataset pems03 --variant alpha_0.3
    python train_ablation.py --dataset pems03 --variant alpha_0.5
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from data_loader import generate_dataset, load_dataset
from metrics import MAE, RMSE, masked_mape_threshold
from stagcn_wavelet import STAGCN_DWT_ATT, STAGCN_DWT_ATT_SCA


KS, KT = 3, 3
BLOCKS = [[1, 32, 64], [64, 32, 128]]
DROP_PROB = 0.1
N_DAYS = 288
NUM_TIMESTEPS_INPUT = 12
NUM_TIMESTEPS_OUTPUT = 12
BATCH_SIZE = 32
EPOCHS = 100

DATASET_ALPHAS = {
    "pems03": 0.4,
    "pems04": 0.3,
    "pems07": 0.3,
    "pems_bay": 0.3,
}

VARIANTS = {
    "baseline":          {"use_wavelet": False, "use_sca": False, "adaptive_scale": False,
                          "levels": 0, "blend_alpha": 0.0,
                          "description": "Baseline STAGCN (no wavelet, no SCA)"},
    "wavelet_only":      {"use_wavelet": True,  "use_sca": False, "adaptive_scale": False,
                          "levels": 2, "blend_alpha": 0.0,
                          "description": "STAGCN + Wavelet (DWT only, no SCA)"},
    "sca_no_wavelet":    {"use_wavelet": False, "use_sca": True,  "adaptive_scale": False,
                          "levels": 1, "blend_alpha": 0.4,
                          "description": "STAGCN + SCA (no wavelet decomposition)"},
    "wavelet_fixed_sca": {"use_wavelet": True,  "use_sca": True,  "adaptive_scale": False,
                          "levels": 2, "blend_alpha": 0.4,
                          "description": "STAGCN + Wavelet + Fixed SCA (no adaptive fusion)"},
    "full_model":        {"use_wavelet": True,  "use_sca": True,  "adaptive_scale": True,
                          "levels": 2, "blend_alpha": 0.4,
                          "description": "Full SCA-STAGCN (proposed)"},
    "levels_1":          {"use_wavelet": True,  "use_sca": True,  "adaptive_scale": True,
                          "levels": 1, "blend_alpha": 0.4,
                          "description": "SCA-STAGCN with 1-level wavelet"},
    "levels_3":          {"use_wavelet": True,  "use_sca": True,  "adaptive_scale": True,
                          "levels": 3, "blend_alpha": 0.4,
                          "description": "SCA-STAGCN with 3-level wavelet"},
    "alpha_0.0":         {"use_wavelet": True,  "use_sca": True,  "adaptive_scale": True,
                          "levels": 2, "blend_alpha": 0.0,
                          "description": "SCA-STAGCN with alpha=0.0 (only SCA adjacency)"},
    "alpha_0.3":         {"use_wavelet": True,  "use_sca": True,  "adaptive_scale": True,
                          "levels": 2, "blend_alpha": 0.3,
                          "description": "SCA-STAGCN with alpha=0.3"},
    "alpha_0.5":         {"use_wavelet": True,  "use_sca": True,  "adaptive_scale": True,
                          "levels": 2, "blend_alpha": 0.5,
                          "description": "SCA-STAGCN with alpha=0.5"},
    "alpha_0.7":         {"use_wavelet": True,  "use_sca": True,  "adaptive_scale": True,
                          "levels": 2, "blend_alpha": 0.7,
                          "description": "SCA-STAGCN with alpha=0.7"},
    "alpha_1.0":         {"use_wavelet": True,  "use_sca": True,  "adaptive_scale": True,
                          "levels": 2, "blend_alpha": 1.0,
                          "description": "SCA-STAGCN with alpha=1.0 (only base adjacency)"},
}


def get_dataset_alpha(dataset_name: str, variant_cfg: dict) -> float:
    """Use dataset-specific alpha when the variant enables SCA."""
    if variant_cfg.get("use_sca", False):
        return DATASET_ALPHAS.get(dataset_name, 0.4)
    return variant_cfg.get("blend_alpha", 0.0)


def train_epoch(net, training_input, training_target, optimizer, loss_criterion,
                scaler, device, epoch_num: int, epochs: int) -> float:
    permutation = torch.randperm(training_input.shape[0])
    losses = []
    pbar = tqdm(
        range(0, training_input.shape[0] - BATCH_SIZE + 1, BATCH_SIZE),
        desc=f"Epoch {epoch_num}/{epochs} [train]", ncols=100, leave=False,
    )
    for i in pbar:
        net.train()
        optimizer.zero_grad(set_to_none=True)
        indices = permutation[i : i + BATCH_SIZE]
        X_batch = training_input[indices].to(device)
        y_batch = training_target[indices].to(device)
        with autocast(enabled=torch.cuda.is_available()):
            out = net(X_batch)
            loss = loss_criterion(out, y_batch)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach().cpu().numpy()))
        pbar.set_postfix({"loss": f"{losses[-1]:.4f}"})
    return float(np.mean(losses)) if losses else float("inf")


def validate(net, val_input, val_target, loss_criterion, device):
    net.eval()
    losses = []
    out_full = None
    with torch.no_grad():
        for i in range(0, val_input.shape[0] - BATCH_SIZE + 1, BATCH_SIZE):
            X_b = val_input[i : i + BATCH_SIZE].to(device)
            y_b = val_target[i : i + BATCH_SIZE].to(device)
            with autocast(enabled=torch.cuda.is_available()):
                out = net(X_b)
                losses.append(loss_criterion(out, y_b).item())
            out_full = out if out_full is None else torch.cat([out_full, out], dim=0)
    used = (val_input.shape[0] // BATCH_SIZE) * BATCH_SIZE
    return float(np.mean(losses)) if losses else float("inf"), out_full, val_target[:used]


def train_variant(variant_name: str, variant_cfg: dict, dataset_name: str,
                  epochs: int, seed: int, save_dir: str) -> dict:
    print(f"\n{'='*80}\n {variant_cfg['description']}\n"
          f" variant={variant_name}  dataset={dataset_name.upper()}\n{'='*80}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    A, X, means, stds = load_dataset(dataset_name)
    n_route = X.shape[0]
    split1 = int(X.shape[2] * 0.6)
    split2 = int(X.shape[2] * 0.8)
    train_input, train_target = generate_dataset(
        X[:, :, :split1], NUM_TIMESTEPS_INPUT, NUM_TIMESTEPS_OUTPUT,
    )
    val_input, val_target = generate_dataset(
        X[:, :, split1:split2], NUM_TIMESTEPS_INPUT, NUM_TIMESTEPS_OUTPUT,
    )
    test_input, test_target = generate_dataset(
        X[:, :, split2:], NUM_TIMESTEPS_INPUT, NUM_TIMESTEPS_OUTPUT,
    )

    alpha = get_dataset_alpha(dataset_name, variant_cfg)

    if variant_cfg["use_sca"] or variant_cfg["use_wavelet"]:
        net = STAGCN_DWT_ATT_SCA(
            KS, KT, BLOCKS, NUM_TIMESTEPS_INPUT, n_route, DROP_PROB,
            NUM_TIMESTEPS_OUTPUT, train_input.shape[1], A, N_DAYS,
            use_wavelet=variant_cfg["use_wavelet"],
            levels=variant_cfg["levels"],
            blend_alpha=alpha,
            adaptive_scale=variant_cfg["adaptive_scale"],
            enable_math_verification=False,
        ).to(device)
    else:
        net = STAGCN_DWT_ATT(
            KS, KT, BLOCKS, NUM_TIMESTEPS_INPUT, n_route, DROP_PROB,
            NUM_TIMESTEPS_OUTPUT, train_input.shape[1], A, N_DAYS,
            use_wavelet=False,
        ).to(device)

    total = sum(p.numel() for p in net.parameters())
    print(f"[INFO] Parameters: {total:,}")

    optimizer = torch.optim.Adam(net.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-5,
    )
    loss_criterion = nn.MSELoss()
    scaler = GradScaler() if torch.cuda.is_available() else None

    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, f"{dataset_name}_{variant_name}.pkl")

    best_val_mae = float("inf")
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(
            net, train_input, train_target, optimizer, loss_criterion,
            scaler, device, epoch_num=epoch, epochs=epochs,
        )
        val_loss, out_val, val_target_used = validate(
            net, val_input, val_target, loss_criterion, device,
        )
        scheduler.step(val_loss)

        out_unnorm = out_val.detach().cpu().numpy() * stds[0, 0, 0] + means[0, 0, 0]
        tgt_unnorm = val_target_used.detach().cpu().numpy() * stds[0, 0, 0] + means[0, 0, 0]
        val_mae = MAE(tgt_unnorm, out_unnorm)
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(net.state_dict(), model_path)
            print(f"[Epoch {epoch:3d}] new best val MAE: {best_val_mae:.4f}")

    # Test evaluation
    print("\n[INFO] Test evaluation...")
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()
    out_full = None
    with torch.no_grad():
        for i in range(0, test_input.shape[0] - BATCH_SIZE + 1, BATCH_SIZE):
            out = net(test_input[i : i + BATCH_SIZE].to(device))
            out_full = out if out_full is None else torch.cat([out_full, out], dim=0)
    used = (test_input.shape[0] // BATCH_SIZE) * BATCH_SIZE
    pred = out_full.detach().cpu().numpy() * stds[0, 0, 0] + means[0, 0, 0]
    true = test_target[:used].detach().cpu().numpy() * stds[0, 0, 0] + means[0, 0, 0]
    test_mae = MAE(true, pred)
    test_rmse = RMSE(true, pred)
    test_mape = masked_mape_threshold(true, pred, min_target=5.0)

    results_path = os.path.join(save_dir, f"ablation_{dataset_name}_{variant_name}.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(f"{'='*80}\n{variant_cfg['description']}\n")
        f.write(f"dataset={dataset_name}  variant={variant_name}\n")
        f.write(f"alpha={alpha}  levels={variant_cfg['levels']}\n")
        f.write(f"params={total:,}\n")
        f.write(f"Test MAE  : {test_mae:.4f}\n")
        f.write(f"Test RMSE : {test_rmse:.4f}\n")
        f.write(f"Test MAPE : {test_mape:.4f}%\n")
    print(f"[INFO] Saved {results_path}")
    print(f"  MAE  = {test_mae:.4f}")
    print(f"  RMSE = {test_rmse:.4f}")
    print(f"  MAPE = {test_mape:.4f}%")

    return {
        "variant": variant_name,
        "mae": test_mae, "rmse": test_rmse, "mape": test_mape,
        "params": total, "config": variant_cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SCA-STAGCN ablation study.")
    parser.add_argument("--dataset", type=str, default="pems04",
                        choices=["pems03", "pems04", "pems07", "pems_bay"])
    parser.add_argument("--variant", type=str, default=None,
                        choices=list(VARIANTS.keys()) + ["all"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=66)
    parser.add_argument("--save-dir", type=str, default="ablation_results")
    args = parser.parse_args()

    if args.variant == "all":
        variants = list(VARIANTS.keys())
    elif args.variant:
        variants = [args.variant]
    else:
        variants = ["baseline", "wavelet_only", "sca_no_wavelet",
                    "wavelet_fixed_sca", "full_model"]

    results = []
    for name in variants:
        if name not in VARIANTS:
            print(f"[WARN] Unknown variant: {name}")
            continue
        results.append(train_variant(
            name, VARIANTS[name], args.dataset,
            args.epochs, args.seed, args.save_dir,
        ))

    print("\n" + "=" * 80)
    print(" ABLATION STUDY SUMMARY")
    print("=" * 80)
    print(f"{'Variant':<20}{'MAE':<10}{'RMSE':<10}{'MAPE':<10}{'Params':<12}")
    print("-" * 80)
    for r in results:
        print(f"{r['variant']:<20}{r['mae']:<10.4f}{r['rmse']:<10.4f}"
              f"{r['mape']:<10.4f}{r['params']:<12,}")


if __name__ == "__main__":
    main()
