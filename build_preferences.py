#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from src.raposol.config import ExperimentConfig
from src.raposol.data import load_json_records, save_json_records
from src.raposol.perturb import make_rejected


def parse_args():
    parser = argparse.ArgumentParser(description="Build DPO preference triples for RAPO-Sol.")
    parser.add_argument("--train-path", default=None)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--strategy", choices=["sap", "surface", "logical"], default="sap")
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--seeds", default="42", help="Comma-separated seeds. Main paper uses one seed.")
    parser.add_argument("--debug-samples", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = ExperimentConfig(debug_samples=args.debug_samples)
    train_path = args.train_path or cfg.train_path
    tau = args.tau if args.tau is not None else cfg.sap_tau
    output_path = args.output_path or str(Path(cfg.preference_root) / f"train_{args.strategy}_tau{tau}.json")
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one integer seed is required.")
    if not 0 < tau <= 1:
        raise ValueError("--tau must be in the interval (0, 1].")
    records = load_json_records(train_path, debug_samples=args.debug_samples)

    preference_records = []
    skipped = 0
    for sample in records:
        made = False
        for seed in seeds:
            rejected = make_rejected(sample.get("code", ""), strategy=args.strategy, tau=tau, seed=seed)
            if not rejected:
                continue
            row = dict(sample)
            row["chosen"] = sample.get("code", "")
            row["rejected"] = rejected
            row["strategy"] = args.strategy
            row["tau"] = tau
            row["seed"] = seed
            preference_records.append(row)
            made = True
        if not made:
            skipped += 1

    save_json_records(output_path, preference_records)
    print(f"Saved {len(preference_records)} preference triples to {output_path}. Skipped {skipped} samples.")


if __name__ == "__main__":
    main()
