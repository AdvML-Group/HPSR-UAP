#!/bin/bash
set -e

# =========================
# Basic configuration
# =========================
PYTHON=python
SCRIPT=main_HPSR.py

# ---- Paths (edit as needed) ----
DATA_PATH="/path/to/imagenet/val"     # ImageNet validation folder
TORCH_HUB_DIR="./TorchHub"            # cache dir for pretrained weights
UAP_SAVE_DIR="./results/final"        # final UAP and evaluation logs
OUTPUT_DIR="./results"                # intermediate artifacts (midstate, diverse_deltas)

DEVICE="cuda:0"
DIFF_METRIC="cosine"                  # kl | cosine
MODE="serial"                         # parallel | serial

MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)
#MODELS=(resnet152)
#MODELS=(vgg16 vgg19 resnet152 googlenet)
PRIOR="hybrid"

# =========================
# Random seeds
# =========================
SEEDS=(126)
#SEEDS=(0 1 100 123 126 234 555 666 999 1000 1234 2026 5000 6666 9999)

# =========================
# Per-model parameters (matched by index)
# =========================
P_RATE=(1.0 1.0 0.9 0.65 0.55)
#P_RATE=(0.65)
#P_RATE=(1.0 0.9 0.65 0.55)
TEMPER=(1 5 5 3 5)
#TEMPER=(5 5 3 5)
#TEMPER=(3)
GAMMA=(0.01 0.01 0.01 0.005 0.01)
#GAMMA=(0.01 0.01 0.005 0.01)
#GAMMA=(0.005)
LAM=(1 0.5 1 1 0.5)
#LAM=(0.5 1 1 0.5)
#LAM=(1)
ALPHA=(0.5 4 4 4 0.5)
#ALPHA=(4 4 4 0.5)
#ALPHA=(4)

echo "========== Multi-model Training =========="

# =========================
# Main loop: models x seeds
# =========================
for i in "${!MODELS[@]}"; do

    MODEL=${MODELS[$i]}
    P=${P_RATE[$i]}
    T=${TEMPER[$i]}
    G=${GAMMA[$i]}
    L=${LAM[$i]}
    A=${ALPHA[$i]}

    echo "======================================"
    echo "Running Model: $MODEL"
    echo "======================================"

    for SEED in "${SEEDS[@]}"; do

        echo "--------------------------------------"
        echo "Model      : $MODEL"
        echo "Seed       : $SEED"
        echo "P_rate     : $P"
        echo "Temper     : $T"
        echo "Gamma      : $G"
        echo "Lam        : $L"
        echo "Alpha      : $A"
        echo "--------------------------------------"

        START_TIME=$(date +%s)

        $PYTHON $SCRIPT \
          --surrogate_model $MODEL \
          --data_path $DATA_PATH \
          --torch_hub_dir $TORCH_HUB_DIR \
          --uap_save_dir $UAP_SAVE_DIR \
          --output_dir $OUTPUT_DIR \
          --device $DEVICE \
          --diff_metric $DIFF_METRIC \
          --mode $MODE \
          --prior $PRIOR \
          --gamma $G \
          --lam $L \
          --alpha $A \
          --p_active \
          --p_rate $P \
          --temper $T \
          --seed $SEED \
          --re_weight \
          --input_transform

    done
done

echo "========== All runs finished =========="
