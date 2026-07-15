#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from transformers import Trainer, set_seed

from src.raposol.config import ExperimentConfig, get_model_spec, stage_output_dir
from src.raposol.data import build_sft_dataset
from src.raposol.logging_utils import setup_logging
from src.raposol.modeling import clear_memory, load_model_for_sft
from src.raposol.training_utils import masked_lm_collator, require_files, training_arguments


def parse_args():
    parser = argparse.ArgumentParser(description="Train SFT or RAFT adapters for RAPO-Sol.")
    parser.add_argument("--model", choices=["codellama", "qwen", "deepseek"], required=True)
    parser.add_argument("--mode", choices=["raft", "sft"], default="raft")
    parser.add_argument("--train-path", default=None)
    parser.add_argument("--val-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--debug-samples", type=int, default=None)
    parser.add_argument("--legacy-raft-params", action="store_true", help="Use the larger settings from the original RAFT scripts.")
    return parser.parse_args()


def latest_checkpoint(output_dir: str):
    path = Path(output_dir)
    checkpoints = sorted(path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
    return str(checkpoints[-1]) if checkpoints else None


def main():
    args = parse_args()
    cfg = ExperimentConfig(debug_samples=args.debug_samples)
    model_spec = get_model_spec(args.model)
    train_path = args.train_path or cfg.train_path
    val_path = args.val_path or cfg.val_path
    output_dir = args.output_dir or stage_output_dir(cfg, model_spec, args.mode)
    logger = setup_logging(output_dir, f"{args.model}_{args.mode}")
    set_seed(cfg.seed)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    use_retrieval = args.mode == "raft"
    top_k = args.top_k if args.top_k is not None else cfg.top_k_retrieval
    if top_k < 1:
        raise ValueError("--top-k must be at least 1.")
    epochs = args.epochs if args.epochs is not None else cfg.sft_raft_epochs
    lr = args.learning_rate if args.learning_rate is not None else cfg.raft_learning_rate
    batch_size = cfg.per_device_train_batch_size
    grad_accum = cfg.gradient_accumulation_steps
    weight_decay = cfg.weight_decay
    if args.legacy_raft_params:
        epochs = model_spec.legacy_epochs
        lr = model_spec.legacy_learning_rate
        batch_size = model_spec.legacy_batch_size
        grad_accum = model_spec.legacy_grad_accum
        logger.info("Using legacy RAFT hyperparameters from the original scripts.")

    logger.info("Model: %s", model_spec.name)
    logger.info("Train path: %s", train_path)
    logger.info("Val path: %s", val_path)
    logger.info("Mode: %s, retrieval=%s, top_k=%s", args.mode, use_retrieval, top_k)
    require_files([train_path, val_path])

    clear_memory()
    model, tokenizer = load_model_for_sft(model_spec, cfg)
    train_dataset = build_sft_dataset(
        train_path,
        tokenizer,
        model_spec.name,
        model_spec.max_length_train,
        use_retrieval=use_retrieval,
        top_k=top_k,
        is_eval=False,
        debug_samples=cfg.debug_samples,
    )
    val_dataset = build_sft_dataset(
        val_path,
        tokenizer,
        model_spec.name,
        model_spec.max_length_eval,
        use_retrieval=False,
        top_k=top_k,
        is_eval=True,
        debug_samples=cfg.debug_samples,
    )
    if len(train_dataset) == 0:
        raise ValueError(f"No valid training samples remained after tokenization: {train_path}")
    if len(val_dataset) == 0:
        raise ValueError(f"No valid validation samples remained after tokenization: {val_path}")

    training_args = training_arguments(
        output_dir=output_dir,
        overwrite_output_dir=False,
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=cfg.save_total_limit,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        optim="paged_adamw_8bit" if cfg.load_in_8bit else "adamw_torch",
        logging_strategy="steps",
        logging_steps=10,
        report_to="none",
        remove_unused_columns=True,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        save_safetensors=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=masked_lm_collator,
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
                "stage": args.mode,
                "model": model_spec.name,
                "train_path": train_path,
                "val_path": val_path,
                "use_retrieval_train": use_retrieval,
                "use_retrieval_eval": False,
                "top_k_retrieval": top_k,
                "epochs": epochs,
                "learning_rate": lr,
                "per_device_train_batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "max_length_train": model_spec.max_length_train,
                "max_length_eval": model_spec.max_length_eval,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    logger.info("Saved final adapter to %s", final_dir)


if __name__ == "__main__":
    main()
