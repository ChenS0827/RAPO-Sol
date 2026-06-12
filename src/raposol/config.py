from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


PROJECT_ROOT = Path(os.environ.get("RAPOSOL_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
CODE_ROOT = Path(os.environ.get("RAPOSOL_CODE_ROOT", PROJECT_ROOT.parent))
DATA_ROOT = Path(os.environ.get("RAPOSOL_DATA_ROOT", CODE_ROOT / "RAFT" / "retrieval_results"))
MODEL_ROOT = Path(os.environ.get("RAPOSOL_MODEL_ROOT", CODE_ROOT))


@dataclass
class ModelSpec:
    name: str
    model_path: str
    output_name: str
    max_length_train: int
    max_length_eval: int = 1700
    legacy_epochs: int = 8
    legacy_batch_size: int = 2
    legacy_grad_accum: int = 8
    legacy_learning_rate: float = 3e-5


MODEL_SPECS: Dict[str, ModelSpec] = {
    "codellama": ModelSpec(
        name="CodeLlama-7B-Instruct-hf",
        model_path=os.environ.get("CODELLAMA_MODEL_PATH", str(MODEL_ROOT / "CodeLlama-7b-Instruct-hf")),
        output_name="codellama",
        max_length_train=3400,
        legacy_epochs=10,
        legacy_batch_size=6,
        legacy_grad_accum=5,
        legacy_learning_rate=5e-5,
    ),
    "qwen": ModelSpec(
        name="Qwen2.5-Coder-7B-Instruct",
        model_path=os.environ.get("QWEN_MODEL_PATH", str(MODEL_ROOT / "Qwen2.5-Coder-7B-Instruct")),
        output_name="qwen",
        max_length_train=3200,
        legacy_epochs=8,
        legacy_batch_size=2,
        legacy_grad_accum=8,
        legacy_learning_rate=3e-5,
    ),
    "deepseek": ModelSpec(
        name="DeepSeek-Coder-6.7B-Instruct",
        model_path=os.environ.get("DEEPSEEK_MODEL_PATH", str(MODEL_ROOT / "deepseek-coder-6.7b-instruct")),
        output_name="deepseek",
        max_length_train=3300,
        legacy_epochs=8,
        legacy_batch_size=6,
        legacy_grad_accum=7,
        legacy_learning_rate=3e-5,
    ),
}


@dataclass
class ExperimentConfig:
    train_path: str = os.environ.get("RAPOSOL_TRAIN_PATH", str(DATA_ROOT / "train_bm25_top5.json"))
    val_path: str = os.environ.get("RAPOSOL_VAL_PATH", str(DATA_ROOT / "val_bm25_top5.json"))
    test_path: str = os.environ.get("RAPOSOL_TEST_PATH", str(DATA_ROOT / "test_bm25_top5.json"))
    output_root: str = str(PROJECT_ROOT / "outputs")
    preference_root: str = str(PROJECT_ROOT / "preferences")
    results_root: str = str(PROJECT_ROOT / "results")
    seed: int = 42
    top_k_retrieval: int = 1
    sap_tau: float = 0.1
    sap_seeds: List[int] = field(default_factory=lambda: [42])
    sft_raft_epochs: float = 3.0
    dpo_epochs: float = 1.0
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    raft_learning_rate: float = 2e-5
    dpo_learning_rate: float = 5e-6
    beta: float = 0.1
    dpo_max_prompt_length: int = 512
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 0.5
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    load_in_8bit: bool = True
    fp16: bool = True
    bf16: bool = False
    save_total_limit: int = 3
    debug_samples: Optional[int] = None


def get_model_spec(model_key: str) -> ModelSpec:
    try:
        return MODEL_SPECS[model_key]
    except KeyError as exc:
        valid = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unknown model '{model_key}'. Valid choices: {valid}") from exc


def stage_output_dir(cfg: ExperimentConfig, model: ModelSpec, stage: str) -> str:
    return str(Path(cfg.output_root) / f"{model.output_name}_{stage}")
