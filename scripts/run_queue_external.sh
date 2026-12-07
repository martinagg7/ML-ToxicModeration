#!/usr/bin/env bash
# Final model (soft labels, no identity weights) trained with external sentences added to train.
# Both datasets first, then each one alone.

cd "$(dirname "$0")/.."
mkdir -p results/logs

RUNS=(
    "[dynahate,toxigen]"
    "[dynahate]"
    "[toxigen]"
)

for extra in "${RUNS[@]}"; do
    name="external_$(echo "$extra" | tr -d '[]' | tr ',' '_')"
    echo "=== $(date '+%H:%M') start: $extra ==="
    # A failed run does not stop the queue
    python src/train_distilbert_soft.py --identity_weights false --extra_data "$extra" 2>&1 | tee "results/logs/${name}.log"
    echo "=== $(date '+%H:%M') end: $extra ==="
done
