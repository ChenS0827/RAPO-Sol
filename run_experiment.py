#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(cmd):
    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Run the full RAPO-Sol reproduction pipeline.")
    parser.add_argument("--models", default="codellama,qwen,deepseek")
    parser.add_argument("--init-stage", choices=["sft", "raft"], default="raft")
    parser.add_argument("--skip-raft", action="store_true")
    parser.add_argument("--skip-preferences", action="store_true")
    parser.add_argument("--skip-dpo", action="store_true")
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--debug-samples", type=int, default=None)
    parser.add_argument("--with-solidity-score", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    py = sys.executable
    debug = ["--debug-samples", str(args.debug_samples)] if args.debug_samples else []

    if not args.skip_preferences:
        run([py, "build_preferences.py", "--strategy", "sap", *debug])

    for model in [item.strip() for item in args.models.split(",") if item.strip()]:
        if not args.skip_raft:
            run([py, "train_raft.py", "--model", model, "--mode", args.init_stage, *debug])
        if not args.skip_dpo:
            run([py, "train_dpo.py", "--model", model, "--init-stage", args.init_stage, *debug])
        stage = f"{args.init_stage}_dpo"
        generation_path = ROOT / "results" / f"{model}_{stage}_generations.json"
        if not args.skip_generate:
            run([py, "generate.py", "--model", model, "--stage", stage, "--output-path", str(generation_path), *debug])
        eval_cmd = [py, "evaluate.py", "--generation-path", str(generation_path)]
        if args.with_solidity_score:
            eval_cmd.append("--with-solidity-score")
        run(eval_cmd)


if __name__ == "__main__":
    main()
