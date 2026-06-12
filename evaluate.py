#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.raposol.config import ExperimentConfig
from src.raposol.data import load_json_records
from src.raposol.metrics import SolidityScorer, corpus_bleu_scores
from src.raposol.training_utils import require_files


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated Solidity contracts.")
    parser.add_argument("--generation-path", required=True)
    parser.add_argument("--train-path", default=None)
    parser.add_argument("--with-solidity-score", action="store_true")
    parser.add_argument("--solidity-model", default="Chain-GPT/Solidity-LLM")
    parser.add_argument("--solidity-max-length", type=int, default=512)
    parser.add_argument("--output-path", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = ExperimentConfig()
    require_files([args.generation_path])
    with open(args.generation_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", data if isinstance(data, list) else [])
    if not results:
        raise ValueError(f"No generation results found in {args.generation_path}")
    pairs = [(item.get("reference", ""), item.get("generated", "")) for item in results]
    metrics = corpus_bleu_scores(pairs)

    if args.with_solidity_score:
        train_path = args.train_path or cfg.train_path
        require_files([train_path])
        train_records = load_json_records(train_path)
        scorer = SolidityScorer(args.solidity_model, max_length=args.solidity_max_length)
        idf = scorer.build_idf(record.get("code", "") for record in train_records)
        scores = []
        for item in results:
            scores.append(
                scorer.score(
                    item.get("description", ""),
                    item.get("reference", ""),
                    item.get("generated", ""),
                    idf=idf,
                )
            )
        metrics["solidity_score"] = sum(scores) / len(scores) if scores else 0.0

    metrics["num_samples"] = len(results)
    output_path = args.output_path or str(Path(args.generation_path).with_suffix(".metrics.json"))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
