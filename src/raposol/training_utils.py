from __future__ import annotations

import inspect
from typing import Any, Dict, Iterable, List, Optional

import torch
from transformers import TrainingArguments, default_data_collator


def training_arguments(**kwargs) -> TrainingArguments:
    params = dict(kwargs)
    signature = inspect.signature(TrainingArguments.__init__)
    names = set(signature.parameters)
    if "eval_strategy" in params and "eval_strategy" not in names:
        params["evaluation_strategy"] = params.pop("eval_strategy")
    if "evaluation_strategy" in params and "evaluation_strategy" not in names:
        params["eval_strategy"] = params.pop("evaluation_strategy")
    params = {key: value for key, value in params.items() if key in names}
    return TrainingArguments(**params)


def filter_supported_kwargs(callable_obj, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    signature = inspect.signature(callable_obj)
    params = signature.parameters
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in params}


def masked_lm_collator(features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    return default_data_collator(features)


def first_parameter_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def require_files(paths: Iterable[Optional[str]]) -> None:
    missing = [path for path in paths if path and not __import__("pathlib").Path(path).exists()]
    if missing:
        joined = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Required input path does not exist:\n{joined}")
