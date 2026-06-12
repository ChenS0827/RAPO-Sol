#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

from src.raposol.config import ExperimentConfig, MODEL_SPECS


REQUIRED_PACKAGES = [
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "trl",
    "nltk",
    "tqdm",
]


def package_status(name: str) -> dict:
    try:
        module = importlib.import_module(name)
        return {"installed": True, "version": getattr(module, "__version__", "unknown")}
    except Exception as exc:
        return {"installed": False, "error": str(exc)}


def path_status(path: str) -> dict:
    p = Path(path)
    return {"path": str(p), "exists": p.exists(), "is_file": p.is_file(), "is_dir": p.is_dir()}


def main():
    parser = argparse.ArgumentParser(description="Check RAPO-Sol runtime environment.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()
    cfg = ExperimentConfig()
    report = {
        "python": sys.version,
        "working_directory": os.getcwd(),
        "packages": {name: package_status(name) for name in REQUIRED_PACKAGES},
        "data": {
            "train": path_status(cfg.train_path),
            "validation": path_status(cfg.val_path),
            "test": path_status(cfg.test_path),
        },
        "models": {key: spec.model_path for key, spec in MODEL_SPECS.items()},
        "environment_overrides": {
            key: os.environ.get(key)
            for key in [
                "RAPOSOL_DATA_ROOT",
                "RAPOSOL_TRAIN_PATH",
                "RAPOSOL_VAL_PATH",
                "RAPOSOL_TEST_PATH",
                "RAPOSOL_MODEL_ROOT",
                "CODELLAMA_MODEL_PATH",
                "QWEN_MODEL_PATH",
                "DEEPSEEK_MODEL_PATH",
            ]
            if os.environ.get(key)
        },
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    print("RAPO-Sol environment check")
    print(f"Python: {sys.version.split()[0]}")
    missing = [name for name, status in report["packages"].items() if not status["installed"]]
    if missing:
        print("Missing packages: " + ", ".join(missing))
    else:
        print("Packages: OK")
    for split, status in report["data"].items():
        marker = "OK" if status["exists"] else "MISSING"
        print(f"{split}: {marker} - {status['path']}")
    print("Model paths or IDs:")
    for key, path in report["models"].items():
        print(f"  {key}: {path}")
    if missing or any(not status["exists"] for status in report["data"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
