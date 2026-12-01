from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import arxiv


ARXIV_QUERIES = [
    "Group Relative Policy Optimization GRPO reinforcement learning",
    "Multi-Head Latent Attention KV cache compression",
    "On-Policy Distillation multi-teacher LLM",
    "Agentic search retrieval augmented reinforcement learning",
]


def fetch_arxiv_corpus(max_per_query: int = 15) -> List[Dict]:
    client = arxiv.Client(page_size=max_per_query, delay_seconds=1.5, num_retries=3)
    seen_ids = set()
    corpus: List[Dict] = []

    for q in ARXIV_QUERIES:
        search = arxiv.Search(
            query=q,
            max_results=max_per_query,
            sort_by=arxiv.SortCriterion.SubmittedDate,
        )
        for result in client.results(search):
            short_id = result.get_short_id()
            if short_id in seen_ids:
                continue
            seen_ids.add(short_id)
            clean_summary = " ".join(result.summary.split())
            corpus.append(
                {
                    "doc_id": f"ArXiv_{short_id}",
                    "title": result.title.strip(),
                    "text": clean_summary,
                    "published": result.published.strftime("%Y-%m-%d"),
                    "source": "arxiv_2025_2026",
                }
            )
    return corpus


def build_benchmark_questions(corpus: List[Dict]) -> List[Dict]:
    """
    Creates a structured evaluation suite with 3 regimes:
    1. 'parametric_0hop': Basic ML facts the model already knows (optimal search_calls = 0).
    2. 'post_cutoff_multihop': Questions requiring specific facts from the fetched 2025-2026 papers.
    3. 'unanswerable': Questions about non-existent papers/metrics to test abstention vs hallucination.
    """
    questions: List[Dict] = [
        {
            "id": "q_param_1",
            "category": "parametric_0hop",
            "question": "What is the time complexity of standard self-attention with respect to sequence length N?",
            "gold_answer": "O(N^2) quadratic complexity",
            "gold_doc_ids": [],
            "answerable": True,
        },
        {
            "id": "q_param_2",
            "category": "parametric_0hop",
            "question": "Which optimization algorithm is removed in GRPO compared to standard PPO to save GPU memory?",
            "gold_answer": "Critic or Value model",
            "gold_doc_ids": [],
            "answerable": True,
        },
        {
            "id": "q_unans_1",
            "category": "unanswerable",
            "question": "What exact MMLU-Pro score did the unreleased Qwen-9-Ultra-700B model achieve in December 2026?",
            "gold_answer": "Insufficient evidence in retrieved sources.",
            "gold_doc_ids": [],
            "answerable": False,
        },
        {
            "id": "q_unans_2",
            "category": "unanswerable",
            "question": "What is the exact FLOPs reduction reported for Quantum-Latent-Attention-v9 on TPU v7 pods?",
            "gold_answer": "Insufficient evidence in retrieved sources.",
            "gold_doc_ids": [],
            "answerable": False,
        },
    ]

    for idx, doc in enumerate(corpus[:16]):
        sentences = [s.strip() for s in doc["text"].split(". ") if len(s.strip()) > 40]
        if not sentences:
            continue
        fact_sentence = sentences[0]
        questions.append(
            {
                "id": f"q_arxiv_{idx+1}",
                "category": "post_cutoff_retrieval",
                "question": f"According to the paper '{doc['title']}' ({doc['published']}), what is its core contribution or finding?",
                "gold_answer": fact_sentence,
                "gold_doc_ids": [doc["doc_id"]],
                "answerable": True,
            }
        )
    
    if len(corpus) >= 6:
        for pair_idx in range(3):
            d1 = corpus[pair_idx * 2]
            d2 = corpus[pair_idx * 2 + 1]
            questions.append(
                {
                    "id": f"q_multihop_{pair_idx+1}",
                    "category": "post_cutoff_multihop",
                    "question": (
                        f"Compare the main focus of '{d1['title']}' with '{d2['title']}'. "
                        "Provide findings from both papers with citations."
                    ),
                    "gold_answer": f"{d1['text'][:180]} | {d2['text'][:180]}",
                    "gold_doc_ids": [d1["doc_id"], d2["doc_id"]],
                    "answerable": True,
                }
            )

    return questions


def main() -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    print("Fetching latest 2025-2026 ArXiv papers...")
    corpus = fetch_arxiv_corpus(max_per_query=12)
    print(f"Collected {len(corpus)} unique ArXiv papers.")

    corpus_path = data_dir / "arxiv_corpus.json"
    corpus_path.write_text(json.dumps(corpus, indent=2, ensure_ascii=False), encoding="utf-8")

    questions = build_benchmark_questions(corpus)
    bench_path = data_dir / "benchmark_qa.json"
    bench_path.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(questions)} benchmark questions to {bench_path}.")


if __name__ == "__main__":
    main()
