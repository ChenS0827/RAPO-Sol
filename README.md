# RAPO-Sol Reproduction

This repository contains the code used to reproduce the RAPO-Sol training and evaluation pipeline for repository-level Solidity code generation.

The pipeline has four stages:

1. Retrieval-augmented fine-tuning (RAFT) with fixed BM25 retrieval results.
2. Preference-pair construction with Solidity Semantic-Anchor Perturbation (SAP).
3. Direct Preference Optimization (DPO) initialized from the RAFT adapter.
4. Requirement-only generation and offline evaluation.

At inference time, no retrieved examples are appended to the prompt.

## Directory Layout

```text
RAPO-sol/
  build_preferences.py      # SAP, logical, and surface rejected-sample construction
  train_raft.py             # SFT or RAFT LoRA training
  train_dpo.py              # DPO training from an SFT/RAFT adapter
  generate.py               # Requirement-only generation
  evaluate.py               # BLEU and optional SolidityScore evaluation
  check_environment.py      # Server environment and path check
  run_experiment.py         # Full pipeline driver
  src/raposol/              # Shared configuration, data, model, and metric code
```

## Server Setup

Create an environment with Python 3.10 or later:

```bash
cd RAPO-sol
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

If installing as a package is preferred:

```bash
pip install -e .
```

Check the runtime before launching a long job:

```bash
python check_environment.py
```

## Data and Model Paths

By default, the code expects the same layout as the local experiment folder:

```text
code/
  RAFT/retrieval_results/
    train_bm25_top5.json
    val_bm25_top5.json
    test_bm25_top5.json
  CodeLlama-7b-Instruct-hf/
  Qwen2.5-Coder-7B-Instruct/
  deepseek-coder-6.7b-instruct/
  RAPO-sol/
```

On a cloud server, set environment variables instead of editing source files:

```bash
export RAPOSOL_DATA_ROOT=/path/to/retrieval_results
export RAPOSOL_MODEL_ROOT=/path/to/models
```

or set exact paths:

```bash
export RAPOSOL_TRAIN_PATH=/path/to/train_bm25_top5.json
export RAPOSOL_VAL_PATH=/path/to/val_bm25_top5.json
export RAPOSOL_TEST_PATH=/path/to/test_bm25_top5.json
export CODELLAMA_MODEL_PATH=/path/to/CodeLlama-7b-Instruct-hf
export QWEN_MODEL_PATH=/path/to/Qwen2.5-Coder-7B-Instruct
export DEEPSEEK_MODEL_PATH=/path/to/deepseek-coder-6.7b-instruct
```

The model path variables may also point to Hugging Face model IDs if the server has network access and the required permissions.

## One-Model Pipeline

```bash
python build_preferences.py --strategy sap --tau 0.1 --seeds 42
python train_raft.py --model codellama --mode raft
python train_dpo.py --model codellama
python generate.py --model codellama --stage raft_dpo
python evaluate.py --generation-path results/codellama_raft_dpo_generations.json
```

Available model keys:

- `codellama`
- `qwen`
- `deepseek`

## Three-Model Pipeline

```bash
bash scripts/run_three_models.sh
```

Equivalent Python driver:

```bash
python run_experiment.py --models codellama,qwen,deepseek
```

For the SFT+DPO ablation, use:

```bash
python run_experiment.py --models codellama,qwen,deepseek --init-stage sft
```

## Main Hyperparameters

The default settings match the paper configuration:

- RAFT retrieval size: `top_k=1`
- RAFT epochs: `3`
- DPO epochs: `1`
- Training batch size: `2`
- Gradient accumulation: `8`
- RAFT learning rate: `2e-5`
- DPO learning rate: `5e-6`
- DPO beta: `0.1`
- LoRA rank: `16`
- LoRA alpha: `32`
- LoRA dropout: `0.05`
- SAP perturbation ratio: `tau=0.1`

To use the larger per-model settings from the earlier RAFT scripts:

```bash
python train_raft.py --model codellama --mode raft --legacy-raft-params
```

## RQ2: Rejected-Sample Strategy Comparison

```bash
python build_preferences.py --strategy surface --output-path preferences/train_surface.json
python build_preferences.py --strategy logical --output-path preferences/train_logical.json
python build_preferences.py --strategy sap --tau 0.1 --output-path preferences/train_sap.json

python train_dpo.py --model codellama --preference-path preferences/train_surface.json --output-dir outputs/codellama_raft_dpo_surface
python train_dpo.py --model codellama --preference-path preferences/train_logical.json --output-dir outputs/codellama_raft_dpo_logical
python train_dpo.py --model codellama --preference-path preferences/train_sap.json --output-dir outputs/codellama_raft_dpo_sap
```

## RQ4: Sensitivity Experiments

Retrieval size:

```bash
python train_raft.py --model codellama --mode raft --top-k 1 --output-dir outputs/codellama_raft_k1
python train_raft.py --model codellama --mode raft --top-k 3 --output-dir outputs/codellama_raft_k3
```

SAP perturbation ratio:

```bash
python build_preferences.py --strategy sap --tau 0.05 --output-path preferences/train_sap_tau0.05.json
python build_preferences.py --strategy sap --tau 0.10 --output-path preferences/train_sap_tau0.10.json
python build_preferences.py --strategy sap --tau 0.20 --output-path preferences/train_sap_tau0.20.json
```

## Evaluation

BLEU:

```bash
python evaluate.py --generation-path results/codellama_raft_dpo_generations.json
```

BLEU and SolidityScore:

```bash
python evaluate.py \
  --generation-path results/codellama_raft_dpo_generations.json \
  --with-solidity-score
```

SolidityScore uses `Chain-GPT/Solidity-LLM` by default and computes IDF weights from the training split.

## Outputs

- RAFT adapters: `outputs/<model>_raft/final_model`
- DPO adapters: `outputs/<model>_raft_dpo/final_model`
- Preference data: `preferences/train_sap_tau0.1.json`
- Generations: `results/<model>_raft_dpo_generations.json`
- Metrics: `results/<model>_raft_dpo_generations.metrics.json`

## Reproducibility Notes

The current local RAFT training JSON contains 3000 samples. The paper reports 4376 training samples. To reproduce the reported setting, use the full training split through `RAPOSOL_TRAIN_PATH` or `--train-path`.

Training uses LoRA adapters and 8-bit loading by default to fit 7B-scale models on a single 32 GB GPU. For generation, `--load-in-8bit` is available when GPU memory is limited.
