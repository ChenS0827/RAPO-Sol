#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.raposol.config import ExperimentConfig, get_model_spec, stage_output_dir
from src.raposol.data import build_direct_prompt, load_json_records
from src.raposol.training_utils import first_parameter_device, require_files


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Solidity contracts from requirements.")
    parser.add_argument("--model", choices=["codellama", "qwen", "deepseek"], required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--stage", choices=["sft", "raft", "sft_dpo", "raft_dpo"], default="raft_dpo")
    parser.add_argument("--test-path", default=None)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--debug-samples", type=int, default=None)
    return parser.parse_args()


def make_prompt(description: str, model_name: str) -> str:
    prompt = build_direct_prompt(description)
    if "qwen" in model_name.lower():
        return (
            "<|im_start|>system\nYou are a Solidity smart contract expert.<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        )
    if "deepseek" in model_name.lower():
        return f"### Instruction:\n{prompt}\n### Response:\n"
    return f"<s>[INST] {prompt} [/INST]"


def extract_code(text: str) -> str:
    for marker in ["[/INST]", "<|im_start|>assistant", "### Response:"]:
        if marker in text:
            text = text.split(marker, 1)[-1]
    text = text.replace("<|im_end|>", "").replace("</s>", "")
    if "```solidity" in text:
        text = text.split("```solidity", 1)[-1].split("```", 1)[0]
    elif "```" in text:
        text = text.split("```", 1)[-1].split("```", 1)[0]
    return text.strip()


def main():
    args = parse_args()
    cfg = ExperimentConfig(debug_samples=args.debug_samples)
    model_spec = get_model_spec(args.model)
    adapter = args.adapter or str(Path(stage_output_dir(cfg, model_spec, args.stage)) / "final_model")
    test_path = args.test_path or cfg.test_path
    output_path = args.output_path or str(Path(cfg.results_root) / f"{model_spec.output_name}_{args.stage}_generations.json")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    require_files([adapter, test_path])

    tokenizer = AutoTokenizer.from_pretrained(model_spec.model_path, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_spec.model_path,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
        use_cache=True,
        load_in_8bit=args.load_in_8bit,
    )
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()
    records = load_json_records(test_path, debug_samples=args.debug_samples)
    if not records:
        raise ValueError(f"No test samples found in {test_path}")
    results = []
    start = time.time()
    for sample in tqdm(records, desc="Generating"):
        prompt = make_prompt(sample.get("description", ""), model_spec.name)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(first_parameter_device(model))
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(output[0], skip_special_tokens=False)
        results.append(
            {
                "index": sample.get("index"),
                "filename": sample.get("filename", ""),
                "description": sample.get("description", ""),
                "reference": sample.get("code", ""),
                "generated": extract_code(text),
            }
        )
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"adapter": adapter, "test_path": test_path, "results": results}, f, ensure_ascii=False, indent=2)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {"adapter": adapter, "test_path": test_path, "duration_seconds": time.time() - start, "results": results},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Saved generations to {output_path}")


if __name__ == "__main__":
    main()
