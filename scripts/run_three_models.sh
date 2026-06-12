#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python build_preferences.py --strategy sap --tau 0.1 --seeds 42

for model in codellama qwen deepseek; do
  python train_raft.py --model "$model" --mode raft
  python train_dpo.py --model "$model"
  python generate.py --model "$model" --stage raft_dpo
  python evaluate.py --generation-path "results/${model}_raft_dpo_generations.json"
done
