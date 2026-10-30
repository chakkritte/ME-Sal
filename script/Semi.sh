#!/usr/bin/env bash
# run_vKD.sh
# Run vKD-w.py for α = 0.9 and 0.8.
# Each run appends its output to <alpha>_vKD_<teacher>_<student>.txt.

set -euo pipefail   # Abort on any error, unset variable, or failed pipe.

# ── configurable parameters ───────────────────────────────────────────────────
TEACHER="efb4_mlp"
STUDENT="eeeac2_mlp"
EPOCHS=25
SALICON="Self_efb4_efb4_mlp.pt"
# ──────────────────────────────────────────────────────────────────────────────

#for ALPHA in 0.7 0.6 0.5 0.4 0.3 0.2 0.1; do
for ALPHA in 0.9; do
    echo "Running α=${ALPHA}"
    MODEL_VAL="model_${ALPHA//./_}.pt"                # model_0_9.pt, model_0_8.pt
    LOGFILE="${ALPHA}_vKD_${TEACHER}_${STUDENT}.txt"  # 0.9_vKD_efb4_mlp_eeeac2_mlp.txt …

    python vKD-w-semi.py \
        --teacher "$TEACHER" \
        --student "$STUDENT" \
        --no_epochs "$EPOCHS" \
        --alpha "$ALPHA" \
        --model_salicon_path "$SALICON" \
        --model_val_path "$MODEL_VAL" \
        >> "$LOGFILE"
done

echo "All experiments completed."
