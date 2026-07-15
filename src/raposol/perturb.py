from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class Anchor:
    kind: str
    start: int
    end: int
    text: str


VISIBILITY_SWAPS = {
    "public": "external",
    "external": "public",
    "private": "public",
    "internal": "public",
}

DATA_CONTEXT_SWAPS = {
    "memory": "storage",
    "storage": "memory",
    "calldata": "memory",
    "msg.sender": "tx.origin",
    "tx.origin": "msg.sender",
    "msg.value": "0",
}

CALL_PAYMENT_SWAPS = {
    "payable": "",
    ".transfer(": ".send(",
    ".send(": ".transfer(",
    ".call{value:": ".call{gas:",
}

COMPARE_SWAPS = {
    ">=": ">",
    "<=": "<",
    "==": "!=",
    "!=": "==",
    ">": ">=",
    "<": "<=",
}

ARITH_SWAPS = {
    "+": "-",
    "-": "+",
    "*": "/",
    "/": "*",
}


def balanced_delimiters(code: str) -> bool:
    pairs = {"(": ")", "{": "}", "[": "]"}
    stack: List[str] = []
    for ch in code:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack.pop() != ch:
                return False
    return not stack


def is_valid_solidity_fragment(original: str, candidate: str) -> bool:
    if not candidate or candidate == original:
        return False
    if len(candidate.strip()) < 20:
        return False
    if not re.search(r"\b(contract|library|interface)\s+\w+", candidate):
        return False
    if candidate.count("{") == 0 or candidate.count("}") == 0:
        return False
    if not balanced_delimiters(candidate):
        return False
    return True


def locate_anchors(code: str) -> List[Anchor]:
    anchors: List[Anchor] = []

    for pattern in [r"\brequire\s*\([^;]*\)\s*;", r"\bassert\s*\([^;]*\)\s*;", r"\bif\s*\([^)]*(?:msg\.sender|tx\.origin|owner|admin)[^)]*\)\s*(?:revert\s*\([^;]*\)\s*;|{[^{}]*})"]:
        for match in re.finditer(pattern, code, flags=re.DOTALL):
            anchors.append(Anchor("condition", match.start(), match.end(), match.group(0)))

    for match in re.finditer(r"\b(public|private|internal|external)\b", code):
        anchors.append(Anchor("visibility", match.start(), match.end(), match.group(0)))

    for match in re.finditer(r"\b(memory|calldata|storage)\b|\bmsg\.sender\b|\bmsg\.value\b|\btx\.origin\b", code):
        anchors.append(Anchor("data_context", match.start(), match.end(), match.group(0)))

    for match in re.finditer(r"\bpayable\b|\.transfer\s*\(|\.send\s*\(|\.call\s*(?:\{[^}]*\})?\s*\(", code):
        anchors.append(Anchor("call_payment", match.start(), match.end(), match.group(0)))

    anchors.sort(key=lambda item: (item.start, item.end))
    deduped: List[Anchor] = []
    seen = set()
    for anchor in anchors:
        key = (anchor.start, anchor.end, anchor.kind)
        if key not in seen:
            seen.add(key)
            deduped.append(anchor)
    return deduped


def perturb_condition(text: str) -> str:
    if text.lstrip().startswith("require"):
        weakened = re.sub(r"\brequire\s*\(", "if (!(", text, count=1)
        weakened = re.sub(r"\)\s*;", ")) { }", weakened, count=1)
        return weakened
    if text.lstrip().startswith("assert"):
        return re.sub(r"\bassert\s*\(", "require(", text, count=1)
    for src, dst in COMPARE_SWAPS.items():
        if src in text:
            return text.replace(src, dst, 1)
    return ""


def perturb_visibility(text: str) -> str:
    return VISIBILITY_SWAPS.get(text, text)


def perturb_data_context(text: str) -> str:
    return DATA_CONTEXT_SWAPS.get(text, text)


def perturb_call_payment(text: str) -> str:
    if text == "payable":
        return ""
    for src, dst in CALL_PAYMENT_SWAPS.items():
        if text.startswith(src) or src in text:
            return text.replace(src, dst, 1)
    if ".call" in text:
        return text.replace(".call", ".delegatecall", 1)
    return text


PERTURBERS: Dict[str, Callable[[str], str]] = {
    "condition": perturb_condition,
    "visibility": perturb_visibility,
    "data_context": perturb_data_context,
    "call_payment": perturb_call_payment,
}


def apply_anchor_edits(code: str, anchors: Iterable[Anchor]) -> str:
    edited = code
    for anchor in sorted(anchors, key=lambda item: item.start, reverse=True):
        replacement = PERTURBERS[anchor.kind](anchor.text)
        edited = edited[: anchor.start] + replacement + edited[anchor.end :]
    return edited


def sap_perturb(code: str, tau: float = 0.1, seed: int = 42) -> Optional[str]:
    if not 0 < tau <= 1:
        raise ValueError("tau must be in the interval (0, 1].")
    anchors = locate_anchors(code)
    if not anchors:
        return None
    rng = random.Random(seed)
    k = max(1, int(tau * len(anchors)))
    candidates = anchors[:]
    rng.shuffle(candidates)
    selected: List[Anchor] = []
    for candidate in candidates:
        overlaps = any(
            candidate.start < existing.end and existing.start < candidate.end
            for existing in selected
        )
        if not overlaps:
            selected.append(candidate)
        if len(selected) == min(k, len(anchors)):
            break
    candidate = apply_anchor_edits(code, selected)
    if is_valid_solidity_fragment(code, candidate):
        return candidate
    return None


def surface_perturb(code: str, seed: int = 42) -> Optional[str]:
    rng = random.Random(seed)
    candidates: List[str] = []
    candidates.append(code.replace(";", "; // generated variant", 1))
    candidates.append(re.sub(r"\buint256\b", "uint", code, count=1))
    identifiers = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", code)
    identifiers = [item for item in identifiers if item not in {"contract", "library", "interface", "function"}]
    if identifiers:
        name = rng.choice(identifiers)
        candidates.append(re.sub(rf"\b{re.escape(name)}\b", f"{name}_variant", code, count=1))
    rng.shuffle(candidates)
    for candidate in candidates:
        if is_valid_solidity_fragment(code, candidate):
            return candidate
    return None


def logical_perturb(code: str, seed: int = 42) -> Optional[str]:
    rng = random.Random(seed)
    candidates: List[str] = []
    for src, dst in COMPARE_SWAPS.items():
        if src in code:
            candidates.append(code.replace(src, dst, 1))
    for src, dst in ARITH_SWAPS.items():
        if src in code:
            candidates.append(code.replace(src, dst, 1))
    bool_swaps = [("true", "false"), ("false", "true")]
    for src, dst in bool_swaps:
        if re.search(rf"\b{src}\b", code):
            candidates.append(re.sub(rf"\b{src}\b", dst, code, count=1))
    rng.shuffle(candidates)
    for candidate in candidates:
        if is_valid_solidity_fragment(code, candidate):
            return candidate
    return None


def make_rejected(code: str, strategy: str = "sap", tau: float = 0.1, seed: int = 42) -> Optional[str]:
    if strategy == "sap":
        return sap_perturb(code, tau=tau, seed=seed)
    if strategy == "surface":
        return surface_perturb(code, seed=seed)
    if strategy == "logical":
        return logical_perturb(code, seed=seed)
    raise ValueError("strategy must be one of: sap, surface, logical")
