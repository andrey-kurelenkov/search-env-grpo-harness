from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

from src.search_envi import Document, RolloutTrajectory


CITATION_RE = re.compile(r"\[((?:ArXiv_|Web_)[^\]]+)\]")
ABSTENTION_PHRASES = (
    "insufficient evidence",
    "not enough information",
    "cannot be answered",
    "no relevant documents",
    "not mentioned in the retrieved",
)


def _normalize_tokens(text: str) -> List[str]:
    cleaned = CITATION_RE.sub("", text.lower())
    return re.findall(r"[a-z0-9]+", cleaned)


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize_tokens(prediction)
    gold_tokens = _normalize_tokens(ground_truth)
    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def is_abstention(answer: str) -> bool:
    low = answer.lower()
    return any(phrase in low for phrase in ABSTENTION_PHRASES)


def citation_grounding_score(answer: str, retrieved_docs: List[Document]) -> float:
    cited_ids = CITATION_RE.findall(answer)
    if not cited_ids:
        return 0.0

    doc_map = {d.doc_id: d for d in retrieved_docs}
    answer_tokens = set(_normalize_tokens(answer))
    if not answer_tokens:
        return 0.0

    valid_citations = 0
    for cid in cited_ids:
        doc = doc_map.get(cid)
        if doc is None:
            continue
        doc_tokens = set(_normalize_tokens(f"{doc.title} {doc.text}"))
        overlap = len(answer_tokens & doc_tokens) / max(1, len(answer_tokens))
        if overlap >= 0.12:
            valid_citations += 1

    return valid_citations / len(cited_ids)


def compute_trajectory_reward(
    traj: RolloutTrajectory,
    item: Dict,
    search_penalty: float = 0.15,
    token_penalty: float = 0.0005,
) -> Dict[str, float]:
    fmt_reward = 0.20 if traj.valid_format else -0.30
    answerable = item.get("answerable", True)

    if not answerable:
        if is_abstention(traj.final_answer):
            fact_reward = 1.0
            cit_reward = 0.2
        else:
            fact_reward = -0.5
            cit_reward = 0.0
    else:
        fact_reward = token_f1(traj.final_answer, item["gold_answer"])
        if traj.search_calls == 0 and not item.get("gold_doc_ids"):
            cit_reward = 0.30 if fact_reward >= 0.4 else 0.0
        else:
            cit_reward = 0.40 * citation_grounding_score(traj.final_answer, traj.retrieved_docs)

    efficiency_penalty = (search_penalty * traj.search_calls) + (token_penalty * traj.output_tokens)
    total = fmt_reward + fact_reward + cit_reward - efficiency_penalty

    return {
        "total": round(total, 4),
        "factuality": round(fact_reward, 4),
        "citation": round(cit_reward, 4),
        "format": round(fmt_reward, 4),
        "efficiency_penalty": round(efficiency_penalty, 4),
    }
