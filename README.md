# SCA-STAGCN: Wavelet-Attentive Scale-Conditioned Adaptive Spatio-Temporal Graph Convolutional Network for Traffic Forecasting

This repository contains the official PyTorch implementation of the paper:

> **Wavelet-Attentive SCA-STAGCN: A Scale-Conditioned Adaptive Spatio-Temporal Graph Convolutional Network for Traffic Forecasting**
> Subasree S, Saurav Gupta, Pulak Konar — Vellore Institute of Technology, Chennai.

SCA-STAGCN tackles traffic forecasting by:

1. **Wavelet decomposition** of every traffic series into multiple temporal scales using a fixed Haar DWT,
2. A **scale-conditioned adaptive (SCA) adjacency** that learns a different graph for every wavelet band,
3. An **adaptive multi-scale fusion** module that combines the per-scale outputs with learnable global weights,
4. An optional **scale-consistency regularizer** that aligns per-scale and final predictions.

The codebase reproduces every main and ablation result reported on
**PEMS03, PEMS04, PEMS07** and **PEMS-BAY**.

---

## 1. Repository layout

```
SCA-STAGCN/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── train.py                       # Unified single-command training entry point
├── evaluate.py                    # Multi-step evaluation (15 / 30 / 60 min horizons)
├── train_ablation.py              # Ablation study runner (all variants)
│
├── stagcn.py                      # Baseline STAGCN building blocks
├── stagcn_wavelet.py              # DWT module + STAGCN_DWT_ATT_SCA (proposed model)
├── sca_mathematical_framework.py  # Optional theoretical-property verifier
├── data_loader.py                 # PEMS03 / 04 / 07 / BAY loaders + sliding-window
├── metrics.py                     # MAE, RMSE, masked MAPE, sMAPE
│
├── configs/
│   ├── pems03.yaml
│   ├── pems04.yaml
│   ├── pems07.yaml
│   └── pems_bay.yaml
│
├── datasets/
│   └── README.md                  # How to obtain & format the raw .npz files
│
└── scripts/
    └── reproduce_all.sh           # One-shot script to reproduce every reported number
```

---

## 2. Installation

The code has been tested with **Python 3.9 / 3.10**, **PyTorch 1.12+**, on both
CPU and a single CUDA GPU.

```bash
git clone https://github.com/Subasree001/SCA-STAGCN-code.git
cd SCA-STAGCN-code
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# CPU-only quick install
pip install -r requirements.txt

# For GPU support, install a CUDA-matching PyTorch wheel from
# https://pytorch.org/get-started/locally/  *before* the line above, e.g.:
#   pip install torch --index-url https://download.pytorch.org/whl/cu121
```

A smoke-test that confirms the modules import cleanly:

```bash
python -c "import torch, stagcn_wavelet, data_loader, metrics; \
           print('OK:', torch.__version__)"
```

---

## 3. Data preparation

See [`datasets/README.md`](datasets/README.md) for full instructions on obtaining
the four benchmark datasets from their official sources. The expected layout is:

```
datasets/
├── PEMS03.npz
├── PEMS04.npz          (or pems04.npz)
├── PEMS07.npz
└── PEMS-BAY.npz        (or metr_la.npz)
```

Each `.npz` file must contain a single key `data` with shape `(T, N, F)`.

---

## 4. Training the proposed model

The unified entry point is `train.py`. Every reported result can be reproduced
with a single command per dataset.

```bash
# PEMS04 (alpha = 0.3, 2-level Haar DWT, 100 epochs, seed 66)
python train.py --config configs/pems04.yaml --enable-cuda

# Or equivalently, with explicit flags:
python train.py --dataset pems04 --alpha 0.3 --levels 2 \
                --epochs 100 --batch-size 32 --lr 4e-4 \
                --weight-decay 1e-4 --dropout 0.1 --seed 66 \
                --enable-cuda
```

For the other datasets, simply swap the config:

```bash
python train.py --config configs/pems03.yaml   --enable-cuda
python train.py --config configs/pems07.yaml   --enable-cuda
python train.py --config configs/pems_bay.yaml --enable-cuda
```

The best validation checkpoint is written to
`checkpoints/<dataset>_sca_stagcn.pkl`, along with `_train_losses.npy` and
`_val_losses.npy` arrays for plotting.

### Important hyperparameters

| Parameter      | Default | Description                                                         |
| -------------- | ------- | ------------------------------------------------------------------- |
| `--alpha`      | dataset | Blend coefficient between base adaptive and scale-conditioned graph |
| `--levels`     | 2       | Number of DWT decomposition levels                                  |
| `--lr`         | 4e-4    | Adam initial learning rate                                          |
| `--weight-decay` | 1e-4  | L2 weight decay                                                     |
| `--dropout`    | 0.1     | Dropout in spatio-temporal blocks                                   |
| `--mae-weight` | 0.05    | Weight of the MAE term in the `MSE + w·MAE` training loss           |
| `--lambda-sc`  | 0.0     | Optional scale-consistency regularization weight                    |
| `--seed`       | 66      | Random seed used for all reported numbers                           |

The optimal `alpha` per dataset (already encoded in the configs):

| Dataset   | alpha |
| --------- | ----- |
| PEMS03    | 0.4   |
| PEMS04    | 0.3   |
| PEMS07    | 0.3   |
| PEMS-BAY  | 0.3   |

---

## 5. Evaluation

After training, reproduce the multi-step (15 / 30 / 60 minute) metrics with:

```bash
python evaluate.py --dataset pems04 \
                   --checkpoint checkpoints/pems04_sca_stagcn.pkl \
                   --alpha 0.3 --levels 2 \
                   --enable-cuda
```

`evaluate.py` reports the average metrics over all 12 forecast horizons as well
as the standard three benchmark horizons used in the paper:

```
horizon   minutes   MAE       RMSE      MAPE
3         15        ...       ...       ...
6         30        ...       ...       ...
12        60        ...       ...       ...
```

Add `--save-predictions out.npz` to dump raw predictions + ground truth for
custom plotting.

---

## 6. Ablation study

The full set of variants used in the paper is parameterized in
`train_ablation.py`:

```bash
# Single variant
python train_ablation.py --dataset pems04 --variant full_model

# Every variant on one dataset
python train_ablation.py --dataset pems04 --variant all

# A focused alpha sweep
for a in 0.0 0.3 0.5 0.7 1.0 ; do
    python train_ablation.py --dataset pems04 --variant alpha_$a
done
```

Variants available:

| Variant              | Wavelet | SCA | Adaptive fusion | Levels | Notes                          |
| -------------------- | :-----: | :-: | :-------------: | :----: | ------------------------------ |
| `baseline`           |   ✗     |  ✗  |        ✗        |   0    | STAGCN only                    |
| `wavelet_only`       |   ✓     |  ✗  |        ✗        |   2    | + DWT                          |
| `sca_no_wavelet`     |   ✗     |  ✓  |        ✗        |   1    | + SCA, no wavelet              |
| `wavelet_fixed_sca`  |   ✓     |  ✓  |        ✗        |   2    | + DWT + non-adaptive fusion    |
| `full_model`         |   ✓     |  ✓  |        ✓        |   2    | **Proposed SCA-STAGCN**        |
| `levels_1, levels_3` |   ✓     |  ✓  |        ✓        | 1 / 3  | Sensitivity to DWT depth       |
| `alpha_{0.0..1.0}`   |   ✓     |  ✓  |        ✓        |   2    | Sensitivity to graph blend     |

Results are written to `ablation_results/ablation_<dataset>_<variant>.txt`
and checkpoints to `ablation_results/<dataset>_<variant>.pkl`.

---

## 7. Reproducing the paper end-to-end

For convenience, [`scripts/reproduce_all.sh`](scripts/reproduce_all.sh) chains
together training, evaluation and ablations for all four datasets. On a single
GPU it takes roughly **6–10 hours** depending on GPU model.

```bash
bash scripts/reproduce_all.sh
```

---

## 8. Programmatic API

If you want to use SCA-STAGCN as a module rather than a script:

```python
import torch
from data_loader import load_dataset, generate_dataset
from stagcn_wavelet import STAGCN_DWT_ATT_SCA

A, X, means, stds = load_dataset("pems04", data_dir="datasets")
train_x, train_y = generate_dataset(
    X[:, :, : int(X.shape[2] * 0.6)],
    num_timesteps_input=12, num_timesteps_output=12,
)

net = STAGCN_DWT_ATT_SCA(
    ks=3, kt=3,
    bs=[[1, 32, 64], [64, 32, 128]],
    T=12, n=X.shape[0], p=0.1, out=12,
    num_features=train_x.shape[1],
    adj=A, n_days=288,
    use_wavelet=True, levels=2, blend_alpha=0.3,
    adaptive_scale=True,
)

y_hat = net(train_x[:4])           # [B, N, T_out]
```

---

## 9. Citation

If you find this code or the paper useful, please cite:

```bibtex
@article{subasree2026scastagcn,
  title   = {Wavelet-Attentive SCA-STAGCN: A Scale-Conditioned Adaptive
             Spatio-Temporal Graph Convolutional Network for Traffic
             Forecasting},
  author  = {Subasree, S. and Gupta, Saurav and Konar, Pulak},
  year    = {2026},
  journal = {<journal name>},
  note    = {Code: https://github.com/Subasree001/SCA-STAGCN-code}
}
```

---

## 10. License

This project is released under the **MIT License**; see [`LICENSE`](LICENSE)
for the full text. The traffic benchmark datasets are distributed under their
own respective licenses — please consult the original sources listed in
[`datasets/README.md`](datasets/README.md).

---

## 11. Acknowledgements

The STAGCN spatio-temporal backbone is adapted from the public STAGCN
implementation, and the multi-scale wavelet decomposition is implemented with
fixed Haar filters via 1-D `torch.nn.functional.conv1d`. We thank the authors
of ASTGCN, STSGCN and DCRNN for making the PEMS / PEMS-BAY datasets publicly
available.

---

## 12. Contact

Questions, issues, or pull requests are welcome. For correspondence regarding
the paper please contact:

- Subasree S — `subasree.s2023@vitstudent.ac.in`
- Pulak Konar — `pulakkonar@vit.ac.in`
