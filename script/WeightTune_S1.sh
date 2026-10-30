#!/usr/bin/env bash
# run_alpha_sweep.sh

TEACHER="efb4"
STUDENT="efb4_mlp"
EPOCHS=25
BATCH_SIZE=16
BATCH_SIZE_MUL=4

for ALPHA in 0.8
do
    echo "Running alpha=$ALPHA"
    
    VAL_PATH="Self_${TEACHER}_${STUDENT}_${ALPHA}.pt"
    LOG_FILE="Self_${TEACHER}_${STUDENT}_${ALPHA}.txt"

    python main-w.py \
        --seed 2026 \
        --teacher "$TEACHER" \
        --student "$STUDENT" \
        --no_epochs "$EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --batch_size_mul "$BATCH_SIZE_MUL" \
        --model_val_path "$VAL_PATH" \
        --alpha "$ALPHA" >> "$LOG_FILE"
done