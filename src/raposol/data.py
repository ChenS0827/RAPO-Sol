from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional


DIRECT_SYSTEM_PROMPT = (
    "You are a Solidity smart contract expert. Please generate secure and "
    "efficient Solidity code for the given requirement."
)

RETRIEVAL_SYSTEM_PROMPT = (
    "You are a Solidity smart contract expert. Please refer to the following "
    "similar examples to generate secure and efficient Solidity code for new requirements."
)

GENERATION_REQUIREMENTS = """[Generation Requirements]
1. Use Solidity ^0.8.0 or above
2. Include necessary security measures
3. Add appropriate NatSpec comments
4. Optimize for Gas efficiency

Please generate the complete Solidity contract code:"""


def load_json_records(path: str, debug_samples: Optional[int] = None) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    if debug_samples is not None:
        data = data[:debug_samples]
    return data


def save_json_records(path: str, data: Iterable[Dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(data), f, ensure_ascii=False, indent=2)


def build_direct_prompt(description: str) -> str:
    return "\n".join(
        [
            DIRECT_SYSTEM_PROMPT,
            "",
            "[Requirement]",
            description.strip(),
            "",
            GENERATION_REQUIREMENTS,
        ]
    )


def _normalize_code_for_retrieval(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    code = re.sub(r"//[^\n]*", "", code)
    return "".join(code.split())


def build_retrieval_prompt(
    description: str,
    ra_results: List[Dict],
    top_k: int = 1,
    current_code: str = "",
) -> str:
    parts = [RETRIEVAL_SYSTEM_PROMPT]
    normalized_description = " ".join(description.split()).casefold()
    normalized_code = _normalize_code_for_retrieval(current_code)
    selected = []
    for result in ra_results:
        retrieved_description = " ".join(result.get("RA_description", "").split()).casefold()
        retrieved_code = _normalize_code_for_retrieval(result.get("RA_code", ""))
        if retrieved_description == normalized_description or (
            normalized_code and retrieved_code == normalized_code
        ):
            continue
        selected.append(result)
        if len(selected) == top_k:
            break
    if selected:
        parts.append("\n[Reference Examples]")
        for idx, result in enumerate(selected, start=1):
            score = result.get("score", "N/A")
            parts.append(f"\n--- Example {idx} (similarity: {score}) ---")
            parts.append(f"Requirement: {result.get('RA_description', '').strip()}")
            parts.append(f"Code:\n```solidity\n{result.get('RA_code', '').strip()}\n```")
    parts.extend(["\n[Current Requirement]", description.strip(), "", "Please generate the complete Solidity contract code:"])
    return "\n".join(parts)


def format_sft_parts(prompt: str, code: str, tokenizer_name: str = "") -> tuple[str, str]:
    lowered = tokenizer_name.lower()
    if "qwen" in lowered:
        prompt_text = (
            "<|im_start|>system\nYou are a Solidity smart contract expert.<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        return prompt_text, f"{code}<|im_end|>"
    if "deepseek" in lowered:
        return f"### Instruction:\n{prompt}\n### Response:\n", f"{code}</s>"
    return f"<s>[INST] {prompt} [/INST]", f" {code} </s>"


def format_dpo_prompt(prompt: str, tokenizer_name: str = "") -> str:
    lowered = tokenizer_name.lower()
    if "qwen" in lowered:
        return (
            "<|im_start|>system\nYou are a Solidity smart contract expert.<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    if "deepseek" in lowered:
        return f"### Instruction:\n{prompt}\n### Response:\n"
    return f"<s>[INST] {prompt} [/INST]"


def format_dpo_response(code: str, tokenizer_name: str = "") -> str:
    lowered = tokenizer_name.lower()
    if "qwen" in lowered:
        return f"{code}<|im_end|>"
    if "deepseek" in lowered:
        return f"{code}</s>"
    return f" {code} </s>"


def build_sft_dataset(
    json_path: str,
    tokenizer,
    model_name: str,
    max_length: int,
    use_retrieval: bool,
    top_k: int,
    is_eval: bool = False,
    debug_samples: Optional[int] = None,
) -> Dataset:
    from datasets import Dataset

    records = load_json_records(json_path, debug_samples=debug_samples)
    rows = []
    for sample in records:
        description = sample.get("description", "")
        code = sample.get("code", "")
        if use_retrieval and not is_eval:
            prompt = build_retrieval_prompt(
                description,
                sample.get("RA_result", []),
                top_k=top_k,
                current_code=code,
            )
        else:
            prompt = build_direct_prompt(description)
        rows.append(
            {
                "prompt": prompt,
                "code": code,
                "index": str(sample.get("index", "")),
                "filename": sample.get("filename", ""),
            }
        )

    dataset = Dataset.from_list(rows)
    def tokenize(batch):
        input_ids_batch = []
        attention_mask_batch = []
        labels_batch = []
        pad_id = tokenizer.pad_token_id
        for prompt, code in zip(batch["prompt"], batch["code"]):
            prompt_text, response_text = format_sft_parts(prompt, code, model_name)
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            response_ids = tokenizer(response_text, add_special_tokens=False)["input_ids"]

            if len(response_ids) >= max_length:
                response_ids = response_ids[:max_length]
                prompt_ids = []
            else:
                prompt_budget = max_length - len(response_ids)
                prompt_ids = prompt_ids[-prompt_budget:]

            input_ids = prompt_ids + response_ids
            labels = [-100] * len(prompt_ids) + response_ids[:]
            attention_mask = [1] * len(input_ids)

            padding = max_length - len(input_ids)
            if padding > 0:
                input_ids.extend([pad_id] * padding)
                labels.extend([-100] * padding)
                attention_mask.extend([0] * padding)

            input_ids_batch.append(input_ids)
            attention_mask_batch.append(attention_mask)
            labels_batch.append(labels)

        return {
            "input_ids": input_ids_batch,
            "attention_mask": attention_mask_batch,
            "labels": labels_batch,
        }

    tokenized = dataset.map(
        tokenize,
        batched=True,
        batch_size=8,
        remove_columns=dataset.column_names,
        desc=f"Tokenizing {Path(json_path).name}",
    )
    return tokenized.filter(lambda row: sum(1 for item in row["labels"] if item != -100) >= 10)


def build_preference_rows(records: List[Dict], model_name: str, rejected_key: str = "rejected") -> List[Dict]:
    rows = []
    for sample in records:
        rejected = sample.get(rejected_key)
        if not rejected:
            continue
        rows.append(
            {
                "prompt": format_dpo_prompt(build_direct_prompt(sample.get("description", "")), model_name),
                "chosen": format_dpo_response(sample.get("code", ""), model_name),
                "rejected": format_dpo_response(rejected, model_name),
            }
        )
    return rows
