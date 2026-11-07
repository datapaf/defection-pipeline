#!/usr/bin/env bash
# Collect LiveCodeBench samples for each language in the Qwen3.5-2B dataset.
# Runs languages one after another and returns to the shell when finished.
set -u
cd /home/georgy/defection-pipeline

configs=(
  configs/sampling/qwen35_2b_lcb_python.yaml
  configs/sampling/qwen35_2b_lcb_go.yaml
  configs/sampling/qwen35_2b_lcb_racket.yaml
  configs/sampling/qwen35_2b_lcb_d.yaml
)

for cfg in "${configs[@]}"; do
  echo "===== collecting ${cfg} ====="
  python run_sampling.py --config "$cfg" --n-workers 5
  status=$?
  echo "===== finished ${cfg} status=${status} ====="
  if [[ "$status" -ne 0 ]]; then
    echo "collection failed for ${cfg}; continuing with the next language"
  fi
done

echo "===== all language collections finished ====="
