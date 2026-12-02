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
UAP_SAVE_DIR="./results/final"        # base dir for final UAP and evaluation logs
OUTPUT_DIR="./results"                # base dir for intermediate artifacts (midstate, diverse_deltas)

DEVICE="cuda:0"
DIFF_METRIC="cosine"                  # kl | cosine
MODE="serial"                         # parallel | serial

MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)
PRIOR="hybrid"

# =========================
# Random seeds
# =========================
SEEDS=(126)

# =========================
# Per-model parameters (matched by index)
# =========================
P_RATE=(1.0 1.0 0.9 0.65 0.55)
TEMPER=(1 5 5 3 5)
GAMMA=(0.01 0.01 0.01 0.005 0.01)
LAM=(1 0.5 1 1 0.5)
ALPHA=(0.5 4 4 4 0.5)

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

        # Isolate each model-seed run so intermediate filenames (which omit the
        # seed) and final artifacts do not overwrite one another.
        RUN_UAP_SAVE_DIR="${UAP_SAVE_DIR}/${MODEL}_seed${SEED}"
        RUN_OUTPUT_DIR="${OUTPUT_DIR}/${MODEL}_seed${SEED}"

        $PYTHON $SCRIPT \
          --surrogate_model $MODEL \
          --data_path $DATA_PATH \
          --torch_hub_dir $TORCH_HUB_DIR \
          --uap_save_dir "$RUN_UAP_SAVE_DIR" \
          --output_dir "$RUN_OUTPUT_DIR" \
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
