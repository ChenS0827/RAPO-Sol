#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from datasets import Dataset
from transformers import set_seed

try:
    from trl import DPOConfig, DPOTrainer
except ImportError:  # pragma: no cover
    DPOConfig = None
    from trl import DPOTrainer

from src.raposol.config import ExperimentConfig, get_model_spec, stage_output_dir
from src.raposol.data import build_preference_rows, load_json_records
from src.raposol.logging_utils import setup_logging
from src.raposol.modeling import clear_memory, load_model_with_adapter
from src.raposol.training_utils import filter_supported_kwargs, require_files, training_arguments


def parse_args():
    parser = argparse.ArgumentParser(description="Run DPO from an SFT/RAFT adapter.")
    parser.add_argument("--model", choices=["codellama", "qwen", "deepseek"], required=True)
    parser.add_argument("--init-stage", choices=["sft", "raft"], default="raft")
    parser.add_argument("--init-adapter", default=None, help="Path to SFT/RAFT final_model adapter.")
    parser.add_argument("--preference-path", default=None)
    parser.add_argument("--eval-preference-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--debug-samples", type=int, default=None)
    return parser.parse_args()


def latest_checkpoint(output_dir: str):
    path = Path(output_dir)
    checkpoints = sorted(path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
    return str(checkpoints[-1]) if checkpoints else None


def make_dpo_args(output_dir: str, cfg: ExperimentConfig, max_length: int, epochs: float, lr: float, beta: float):
    common = dict(
        output_dir=output_dir,
        overwrite_output_dir=False,
        save_strategy="epoch",
        eval_strategy="no",
        save_total_limit=cfg.save_total_limit,
        num_train_epochs=epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        optim="paged_adamw_8bit" if cfg.load_in_8bit else "adamw_torch",
        logging_strategy="steps",
        logging_steps=10,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        save_safetensors=False,
    )
    if DPOConfig is not None:
        dpo_kwargs = filter_supported_kwargs(
            DPOConfig.__init__,
            {
                "beta": beta,
                "max_length": max_length,
                "max_prompt_length": cfg.dpo_max_prompt_length,
                **common,
            },
        )
        return DPOConfig(**dpo_kwargs)
    return training_arguments(**common)


def main():
    args = parse_args()
    cfg = ExperimentConfig(debug_samples=args.debug_samples)
    model_spec = get_model_spec(args.model)
    init_adapter = args.init_adapter or str(Path(stage_output_dir(cfg, model_spec, args.init_stage)) / "final_model")
    preference_path = args.preference_path or str(Path(cfg.preference_root) / f"train_sap_tau{cfg.sap_tau}.json")
    output_dir = args.output_dir or stage_output_dir(cfg, model_spec, f"{args.init_stage}_dpo")
    epochs = args.epochs if args.epochs is not None else cfg.dpo_epochs
    lr = args.learning_rate if args.learning_rate is not None else cfg.dpo_learning_rate
    beta = args.beta if args.beta is not None else cfg.beta
    logger = setup_logging(output_dir, f"{args.model}_dpo")
    set_seed(cfg.seed)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    logger.info("Model: %s", model_spec.name)
    logger.info("Initial adapter: %s", init_adapter)
    logger.info("Preference data: %s", preference_path)
    logger.info("DPO beta=%s lr=%s epochs=%s", beta, lr, epochs)
    require_files([init_adapter, preference_path])

    records = load_json_records(preference_path, debug_samples=args.debug_samples)
    train_rows = build_preference_rows(records, model_spec.name)
    if not train_rows:
        raise ValueError(f"No valid DPO preference rows were built from {preference_path}")
    train_dataset = Dataset.from_list(train_rows)
    eval_dataset = None
    if args.eval_preference_path:
        require_files([args.eval_preference_path])
        eval_rows = build_preference_rows(
            load_json_records(args.eval_preference_path, debug_samples=args.debug_samples),
            model_spec.name,
        )
        if not eval_rows:
            raise ValueError(f"No valid evaluation preference rows were built from {args.eval_preference_path}")
        eval_dataset = Dataset.from_list(eval_rows)

    clear_memory()
    model, tokenizer = load_model_with_adapter(model_spec, cfg, init_adapter, is_trainable=True, padding_side="right")
    ref_model, _ = load_model_with_adapter(model_spec, cfg, init_adapter, is_trainable=False, padding_side="right")
    dpo_args = make_dpo_args(output_dir, cfg, max_length=model_spec.max_length_train, epochs=epochs, lr=lr, beta=beta)

    try:
        trainer = DPOTrainer(
            model=model,
            ref_model=ref_model,
            args=dpo_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )
    except TypeError:
        trainer = DPOTrainer(
            model=model,
            ref_model=ref_model,
            args=dpo_args,
            beta=beta,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            max_length=model_spec.max_length_train,
            max_prompt_length=cfg.dpo_max_prompt_length,
        )

    resume = latest_checkpoint(output_dir)
    if resume:
        logger.info("Resuming from checkpoint: %s", resume)
    trainer.train(resume_from_checkpoint=resume)
    final_dir = Path(output_dir) / "final_model"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    with open(final_dir / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "stage": "dpo",
                "init_stage": args.init_stage,
                "model": model_spec.name,
                "init_adapter": init_adapter,
                "preference_path": preference_path,
                "beta": beta,
                "learning_rate": lr,
                "epochs": epochs,
                "prompt": "direct requirement only; no retrieval context",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    logger.info("Saved final DPO adapter to %s", final_dir)


if __name__ == "__main__":
    main()
