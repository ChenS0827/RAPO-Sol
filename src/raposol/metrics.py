from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.tokenize import TreebankWordTokenizer


_WORD_TOKENIZER = TreebankWordTokenizer()


def code_tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|==|!=|<=|>=|=>|[{}()[\].,;:+\-*/%<>]", text)


def bleu(reference: str, candidate: str) -> float:
    ref_tokens = _WORD_TOKENIZER.tokenize(reference)
    cand_tokens = _WORD_TOKENIZER.tokenize(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0
    score = sentence_bleu(
        [ref_tokens],
        cand_tokens,
        smoothing_function=SmoothingFunction().method5,
    )
    return round(float(score) * 100.0, 4)


def code_bleu_like(reference: str, candidate: str) -> float:
    ref_tokens = code_tokens(reference)
    cand_tokens = code_tokens(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0
    score = sentence_bleu(
        [ref_tokens],
        cand_tokens,
        smoothing_function=SmoothingFunction().method4,
        weights=(0.25, 0.25, 0.25, 0.25),
    )
    return round(float(score) * 100.0, 4)


def corpus_bleu_scores(pairs: Iterable[Tuple[str, str]]) -> Dict[str, float]:
    word_scores = []
    code_scores = []
    for reference, candidate in pairs:
        word_scores.append(bleu(reference, candidate))
        code_scores.append(code_bleu_like(reference, candidate))
    if not word_scores:
        return {"bleu": 0.0, "code_token_bleu": 0.0}
    return {
        "bleu": round(sum(word_scores) / len(word_scores), 4),
        "code_token_bleu": round(sum(code_scores) / len(code_scores), 4),
    }


def _weighted_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


class SolidityScorer:
    def __init__(
        self,
        model_name: str = "Chain-GPT/Solidity-LLM",
        device: str | None = None,
        max_length: int = 512,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=True)
        except ValueError:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=False)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(self.device)
        self.model.eval()

    def encode_contract(self, requirement: str, code: str):
        import torch

        prefix = requirement.strip() + "\n"
        text = prefix + code.strip()
        encoding_kwargs = {
            "return_tensors": "pt",
            "truncation": True,
            "max_length": self.max_length,
            "return_offsets_mapping": True,
        }
        try:
            enc = self.tokenizer(text, **encoding_kwargs)
            offsets = enc.pop("offset_mapping")[0].tolist()
        except Exception:
            enc = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
            )
            offsets = None

        enc = enc.to(self.device)
        with torch.no_grad():
            out = self.model(**enc)
        hidden = out.last_hidden_state[0]
        tokens = self.tokenizer.convert_ids_to_tokens(enc["input_ids"][0])

        if offsets is not None:
            contract_start = len(prefix)
            mask = [
                bool(enc["attention_mask"][0, idx].item())
                and start >= contract_start
                and end > start
                for idx, (start, end) in enumerate(offsets)
            ]
        else:
            prefix_ids = self.tokenizer(prefix, add_special_tokens=False)["input_ids"]
            prefix_len = min(len(prefix_ids), hidden.shape[0])
            mask = [idx >= prefix_len for idx in range(hidden.shape[0])]

        selected = [idx for idx, keep in enumerate(mask) if keep]
        if not selected:
            selected = [
                idx
                for idx in range(hidden.shape[0])
                if bool(enc["attention_mask"][0, idx].item())
            ]
        index = torch.tensor(selected, dtype=torch.long, device=hidden.device)
        return hidden.index_select(0, index), [tokens[idx] for idx in selected]

    @staticmethod
    def idf_weights(tokens: List[str], idf: Dict[str, float]):
        import torch

        values = [idf.get(token, 1.0) for token in tokens]
        return torch.tensor(values, dtype=torch.float32)

    def build_idf(self, corpus: Iterable[str]) -> Dict[str, float]:
        documents = []
        for code in corpus:
            token_ids = self.tokenizer(
                code,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_length,
            )["input_ids"]
            tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
            documents.append(set(tokens))
        total = len(documents)
        if total == 0:
            return {}
        df = Counter(token for document in documents for token in document)
        return {token: math.log((total + 1) / (count + 1)) + 1 for token, count in df.items()}

    def score(self, requirement: str, reference: str, candidate: str, idf: Dict[str, float] | None = None) -> float:
        import torch.nn.functional as F

        ref_vecs, ref_tokens = self.encode_contract(requirement, reference)
        cand_vecs, cand_tokens = self.encode_contract(requirement, candidate)
        if ref_vecs.numel() == 0 or cand_vecs.numel() == 0:
            return 0.0
        ref_vecs = F.normalize(ref_vecs, dim=-1)
        cand_vecs = F.normalize(cand_vecs, dim=-1)
        sim = ref_vecs @ cand_vecs.T
        idf = idf or {}
        ref_w = self.idf_weights(ref_tokens, idf).to(sim.device)
        cand_w = self.idf_weights(cand_tokens, idf).to(sim.device)
        recall = _weighted_mean(sim.max(dim=1).values, ref_w)
        precision = _weighted_mean(sim.max(dim=0).values, cand_w)
        score = 2 * precision * recall / (precision + recall).clamp_min(1e-8)
        return round(float(score.item()), 6)


def build_idf(corpus: Iterable[str]) -> Dict[str, float]:
    docs = [set(code_tokens(text)) for text in corpus]
    total = len(docs)
    if total == 0:
        return {}
    df = Counter(token for doc in docs for token in doc)
    return {token: math.log((total + 1) / (count + 1)) + 1 for token, count in df.items()}
