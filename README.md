# RAPO-Sol: Retrieval-Augmented Preference Optimization for Repository-Level Solidity Code Generation

RAPO-Sol is a two-stage training framework for generating complete Solidity contracts and libraries from natural-language requirements. The framework combines Retrieval-Augmented Fine-Tuning (RAFT) with Direct Preference Optimization (DPO): RAFT exposes the model to related contract structures during training, while DPO teaches the model to distinguish reference implementations from close but semantically flawed alternatives. Retrieval is used only during training; generation remains retrieval-free.

This repository contains the training, preference-construction, generation, and evaluation code used in the paper **“RAPO-Sol: Retrieval-Augmented Preference Optimization for Repository-Level Solidity Code Generation.”**

## Method overview

The pipeline consists of four steps:

1. **Retrieval-Augmented Fine-Tuning.** BM25 retrieves similar requirement-contract pairs from the training split. The retrieved examples are appended to the training input, while the current reference contract remains the prediction target.
2. **Preference construction.** The reference contract is used as the chosen response. A rejected response is produced by Solidity Semantic-Anchor Perturbation (SAP), which targets validation conditions, visibility modifiers, data locations, context variables, payment operations, and low-level calls.
3. **Direct Preference Optimization.** DPO starts from the RAFT adapter and trains the model to prefer the reference contract over its SAP-perturbed counterpart.
4. **Requirement-only generation.** At evaluation time, the model receives only the natural-language requirement. No retrieval index or retrieved example is required.

## Repository layout

```text
RAPO-Sol/
├── build_preferences.py      # Construct SAP, SLP, or GLP preference pairs
├── train_raft.py             # Train SFT or RAFT LoRA adapters
├── train_dpo.py              # Run DPO from an SFT or RAFT adapter
├── generate.py               # Generate contracts from requirements only
├── evaluate.py               # Compute BLEU and optional SolidityScore
├── run_experiment.py         # Run the end-to-end pipeline
├── check_environment.py      # Validate packages, paths, and model settings
├── scripts/
│   └── run_three_models.sh   # Run the main pipeline for all three models
└── src/raposol/
    ├── config.py             # Experiment and model configuration
    ├── data.py               # Prompt construction and dataset preprocessing
    ├── metrics.py            # BLEU and SolidityScore
    ├── modeling.py           # Model, quantization, and LoRA utilities
    ├── perturb.py            # SAP, SLP, and GLP implementations
    └── training_utils.py     # Shared training helpers
```

## Dataset

The paper evaluates RAPO-Sol on SolidityBench, which contains 5,470 natural-language requirement and Solidity contract pairs collected from Synthetix, OpenZeppelin, and verified contracts on Etherscan.

| Split | Samples | Proportion |
| --- | ---: | ---: |
| Training | 4,376 | 80% |
| Validation | 547 | 10% |
| Test | 547 | 10% |
| **Total** | **5,470** | **100%** |

RAFT expects offline BM25 results in the following files:

```text
retrieval_results/
├── train_bm25_top5.json
├── val_bm25_top5.json
└── test_bm25_top5.json
```

Each record must contain `index`, `filename`, `description`, `code`, and `RA_result`. Every item in `RA_result` should provide `RA_description`, `RA_code`, and, when available, a BM25 `score`.

The retrieval index must be built exclusively from the training split. The current training sample must be excluded from its own retrieval results. To match the paper, retrieval preprocessing must also remove same-repository examples when repository metadata is available, contract-family variants, and near duplicates after normalization.

> **Artifact status:** the `RAFT/retrieval_results/train_bm25_top5.json` file currently stored beside this repository contains 3,000 training records, whereas the paper uses all 4,376 training samples. It is therefore suitable for code inspection and partial experiments, but it cannot reproduce the reported results. Provide the complete filtered training retrieval file through `RAPOSOL_TRAIN_PATH` or `--train-path` for full reproduction.

## Models

The experiments use three instruction-tuned code models of comparable scale:

- `meta-llama/CodeLlama-7b-Instruct-hf`
- `deepseek-ai/deepseek-coder-6.7b-instruct`
- `Qwen/Qwen2.5-Coder-7B-Instruct`

The default configuration expects local model directories. Environment variables may instead point to Hugging Face model IDs when network access and model permissions are available.

## Environment

The paper reports experiments with Python 3.12 and PyTorch 2.8.0 on one NVIDIA RTX 5090 GPU with 32 GB of VRAM. The current implementation uses LoRA, mixed precision, and 8-bit model loading; a CUDA-capable NVIDIA GPU is therefore required for training.

```bash
cd RAPO-Sol
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python check_environment.py
```

The project can also be installed in editable mode:

```bash
python -m pip install -e .
```

## Data and model paths

The default directory layout is:

```text
code/
├── RAFT/
│   └── retrieval_results/
├── CodeLlama-7b-Instruct-hf/
├── Qwen2.5-Coder-7B-Instruct/
├── deepseek-coder-6.7b-instruct/
└── RAPO-Sol/
```

For another layout, set the shared roots:

```bash
export RAPOSOL_DATA_ROOT=/path/to/retrieval_results
export RAPOSOL_MODEL_ROOT=/path/to/models
```

Individual paths can also be configured:

```bash
export RAPOSOL_TRAIN_PATH=/path/to/train_bm25_top5.json
export RAPOSOL_VAL_PATH=/path/to/val_bm25_top5.json
export RAPOSOL_TEST_PATH=/path/to/test_bm25_top5.json
export CODELLAMA_MODEL_PATH=meta-llama/CodeLlama-7b-Instruct-hf
export QWEN_MODEL_PATH=Qwen/Qwen2.5-Coder-7B-Instruct
export DEEPSEEK_MODEL_PATH=deepseek-ai/deepseek-coder-6.7b-instruct
```

## Main configuration

The defaults follow the paper:

| Setting | Value |
| --- | ---: |
| RAFT retrieval size | `k = 1` |
| SFT/RAFT epochs | 3 |
| DPO epochs | 1 |
| Training batch size | 2 |
| Gradient accumulation | 8 |
| SFT/RAFT learning rate | `2e-5` |
| DPO learning rate | `5e-6` |
| DPO beta | 0.1 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Warmup ratio | 0.05 |
| SAP perturbation ratio | `tau = 0.1` |

All evaluation generations use greedy decoding and requirement-only prompts.

## Running RAPO-Sol

### Complete pipeline for one model

```bash
python build_preferences.py --strategy sap --tau 0.1 --seeds 42
python train_raft.py --model codellama --mode raft
python train_dpo.py --model codellama --init-stage raft
python generate.py --model codellama --stage raft_dpo
python evaluate.py \
  --generation-path results/codellama_raft_dpo_generations.json \
  --with-solidity-score
```

Valid model keys are `codellama`, `deepseek`, and `qwen`.

### Complete pipeline for all models

```bash
bash scripts/run_three_models.sh
```

The equivalent Python driver is:

```bash
python run_experiment.py \
  --models codellama,qwen,deepseek \
  --with-solidity-score
```

Use `--debug-samples` for a small end-to-end smoke test before launching a full training run:

```bash
python run_experiment.py --models codellama --debug-samples 8
```

### SFT baseline and SFT+DPO ablation

```bash
python train_raft.py --model codellama --mode sft
python train_dpo.py --model codellama --init-stage sft
python generate.py --model codellama --stage sft_dpo
```

### Rejected-response strategies

The repository implements the three strategies compared in the paper:

- `surface`: surface-level perturbation (SLP)
- `logical`: general logical perturbation (GLP)
- `sap`: Solidity Semantic-Anchor Perturbation

```bash
python build_preferences.py --strategy surface --output-path preferences/train_surface.json
python build_preferences.py --strategy logical --output-path preferences/train_logical.json
python build_preferences.py --strategy sap --tau 0.1 --output-path preferences/train_sap_tau0.1.json
```

### Sensitivity experiments

Retrieval size:

```bash
python train_raft.py --model codellama --mode raft --top-k 1 --output-dir outputs/codellama_raft_k1
python train_raft.py --model codellama --mode raft --top-k 2 --output-dir outputs/codellama_raft_k2
python train_raft.py --model codellama --mode raft --top-k 3 --output-dir outputs/codellama_raft_k3
```

SAP perturbation ratio:

```bash
python build_preferences.py --strategy sap --tau 0.1 --output-path preferences/train_sap_tau0.1.json
python build_preferences.py --strategy sap --tau 0.3 --output-path preferences/train_sap_tau0.3.json
python build_preferences.py --strategy sap --tau 0.5 --output-path preferences/train_sap_tau0.5.json
python build_preferences.py --strategy sap --tau 0.7 --output-path preferences/train_sap_tau0.7.json
```

## Evaluation

The paper reports BLEU and SolidityScore:

- **BLEU** measures surface-level overlap between generated and reference contracts.
- **SolidityScore** compares contextual token representations under the same requirement and applies IDF weights derived solely from the Solidity training split.

BLEU evaluation:

```bash
python evaluate.py --generation-path results/codellama_raft_dpo_generations.json
```

BLEU and SolidityScore:

```bash
python evaluate.py \
  --generation-path results/codellama_raft_dpo_generations.json \
  --with-solidity-score \
  --train-path /path/to/full/train_bm25_top5.json
```

`Chain-GPT/Solidity-LLM` is used as the default Solidity encoder. SolidityScore requires access to this model or a compatible local path supplied through `--solidity-model`.

## Main results

The full RAFT+DPO pipeline achieves the best result for every evaluated model and metric:

| Model | SFT BLEU | SFT SS | RAPO-Sol BLEU | RAPO-Sol SS |
| --- | ---: | ---: | ---: | ---: |
| CodeLlama-7B-Instruct-HF | 28.173 | 0.641 | **36.423** | **0.693** |
| DeepSeek-Coder-6.7B-Instruct | 24.314 | 0.609 | **31.626** | **0.677** |
| Qwen2.5-Coder-7B-Instruct | 35.962 | 0.653 | **41.263** | **0.707** |

These scores are comparative offline measurements. They do not guarantee that generated contracts compile, pass tests, or are secure. Deployment requires compilation, testing, static analysis, and expert security review.

## Outputs

- SFT/RAFT adapters: `outputs/<model>_<stage>/final_model`
- DPO adapters: `outputs/<model>_<init-stage>_dpo/final_model`
- Preference data: `preferences/*.json`
- Generations: `results/*_generations.json`
- Evaluation results: `results/*.metrics.json`

## Reproducibility checklist

- Use the complete 4,376/547/547 SolidityBench split.
- Build retrieval candidates exclusively from the training split.
- Exclude the current sample, same-repository samples, contract-family variants, and normalized near duplicates from retrieval.
- Use one rejected response per reference contract in the main DPO setting.
- Keep `k = 1`, `tau = 0.1`, and seed 42 for the main experiment.
- Record exact package versions, model revisions, input file hashes, and GPU details.
- Use the same requirement-only prompt and greedy decoding procedure across compared methods.

## License

No license file is currently included. Until a license is added, the repository should not be assumed to grant permission for reuse, modification, or redistribution beyond what is allowed by applicable law.
