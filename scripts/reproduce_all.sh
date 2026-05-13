#!/usr/bin/env bash
# Reproduce every main and ablation result reported in the SCA-STAGCN paper.
# Usage:
#     bash scripts/reproduce_all.sh
#
# Expects datasets/{PEMS03,PEMS04,PEMS07,PEMS-BAY}.npz to be in place.
# Stops at the first failure (set -e) and echoes every command (set -x).

set -euo pipefail

# Toggle CUDA on/off by exporting USE_CUDA=0
USE_CUDA=${USE_CUDA:-1}
if [[ "${USE_CUDA}" == "1" ]]; then
    CUDA_FLAG="--enable-cuda"
else
    CUDA_FLAG=""
fi

mkdir -p checkpoints
mkdir -p ablation_results

DATASETS=(pems03 pems04 pems07 pems_bay)

# ---------------------------------------------------------------------------
# 1) Main results - train + evaluate the proposed model on every dataset
# ---------------------------------------------------------------------------
for ds in "${DATASETS[@]}"; do
    echo "============================================================"
    echo " Training SCA-STAGCN on ${ds}"
    echo "============================================================"
    python train.py --config "configs/${ds}.yaml" ${CUDA_FLAG}

    echo "------------------------------------------------------------"
    echo " Multi-step evaluation on ${ds}"
    echo "------------------------------------------------------------"
    python evaluate.py --dataset "${ds}" \
                       --checkpoint "checkpoints/${ds}_sca_stagcn.pkl" \
                       ${CUDA_FLAG}
done

# ---------------------------------------------------------------------------
# 2) Ablation study - five core variants on every dataset
# ---------------------------------------------------------------------------
ABLATION_VARIANTS=(baseline wavelet_only sca_no_wavelet wavelet_fixed_sca full_model)
for ds in "${DATASETS[@]}"; do
    for v in "${ABLATION_VARIANTS[@]}"; do
        echo "============================================================"
        echo " Ablation - ${ds} / ${v}"
        echo "============================================================"
        python train_ablation.py --dataset "${ds}" --variant "${v}"
    done
done

echo ""
echo "============================================================"
echo " All experiments finished. Checkpoints are under checkpoints/"
echo " and ablation results under ablation_results/."
echo "============================================================"
