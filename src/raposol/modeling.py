from __future__ import annotations

import gc
from typing import Optional

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .config import ExperimentConfig, ModelSpec


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def load_tokenizer(model_path: str, padding_side: str = "right"):
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            padding_side=padding_side,
            truncation_side=padding_side,
            trust_remote_code=True,
            use_fast=True,
        )
    except ValueError:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            padding_side=padding_side,
            truncation_side=padding_side,
            trust_remote_code=True,
            use_fast=False,
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def quantization_config(cfg: ExperimentConfig) -> Optional[BitsAndBytesConfig]:
    if not cfg.load_in_8bit:
        return None
    return BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_threshold=6.0,
        llm_int8_has_fp16_weight=False,
    )


def load_base_model(model_path: str, cfg: ExperimentConfig, for_training: bool = True):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quantization_config(cfg),
        device_map="auto",
        trust_remote_code=True,
        use_cache=not for_training,
        torch_dtype=torch.float16 if cfg.fp16 else torch.bfloat16 if cfg.bf16 else torch.float32,
    )
    if for_training and cfg.load_in_8bit:
        model = prepare_model_for_kbit_training(model)
    return model


def lora_config(cfg: ExperimentConfig) -> LoraConfig:
    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.target_modules,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        inference_mode=False,
    )


def load_model_for_sft(model: ModelSpec, cfg: ExperimentConfig):
    tokenizer = load_tokenizer(model.model_path, padding_side="right")
    base = load_base_model(model.model_path, cfg, for_training=True)
    peft_model = get_peft_model(base, lora_config(cfg))
    peft_model.print_trainable_parameters()
    return peft_model, tokenizer


def load_model_with_adapter(
    model: ModelSpec,
    cfg: ExperimentConfig,
    adapter_path: str,
    is_trainable: bool,
    padding_side: str = "right",
):
    tokenizer = load_tokenizer(model.model_path, padding_side=padding_side)
    base = load_base_model(model.model_path, cfg, for_training=is_trainable)
    peft_model = PeftModel.from_pretrained(base, adapter_path, is_trainable=is_trainable)
    return peft_model, tokenizer
