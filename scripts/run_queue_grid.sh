#!/usr/bin/env bash
# Grid over the identity weights: the toxic weight stays at 2 and the non-toxic weight changes.
# Runs A (no weights) and B (2/3) already exist: soft_lr2e-05_ep2 and soft_idw_lr2e-05_ep2.se

cd "$(dirname "$0")/.."
mkdir -p results/logs

RUNS=(
    "--weight_identity_toxic 2 --weight_identity_nontoxic 5"    # run C: ratio 2.5
    "--weight_identity_toxic 2 --weight_identity_nontoxic 8"    # run D: ratio 4
)

for overrides in "${RUNS[@]}"; do
    name="grid_$(echo "$overrides" | sed 's/--weight_identity_//g' | tr ' ' '_')"
    echo "=== $(date '+%H:%M') start: $overrides ==="
    # A failed run does not stop the queue
    python src/train_distilbert_soft.py --identity_weights true $overrides 2>&1 | tee "results/logs/${name}.log"
    echo "=== $(date '+%H:%M') end: $overrides ==="
done
