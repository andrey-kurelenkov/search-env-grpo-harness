from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

SEARCH_TAG_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL | re.IGNORECASE)
ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)

@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    source: str = "arxiv_2026"


@dataclass
class RolloutTrajectory:
    question: str
    full_transcript: str
    final_answer: str
    search_queries: List[str] = field(default_factory=list)
    retrieved_docs: List[Document] = field(default_factory=list)
    search_calls: int = 0
    output_tokens: int = 0
    valid_format: bool = False

class HybridSearchIndex():

    def __init__(
        self,
        documents: List[Document],
        dense_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        rrf_k: int = 60,
    ) -> None:
        if not documents:
            raise ValueError("Cannot build HybridSearchIndex on an empty document list.")
        self.documents = documents
        self.rrf_k = rrf_k

        tokenized_corpus = [self._tokenize(f"{d.title} {d.text}") for d in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.encoder = SentenceTransformer(dense_model_name)
        passages = [f"{d.title}: {d.text}" for d in documents]
        self.doc_embeddings = self.encoder.encode(
            passages, normalize_embeddings=True, show_progress_bar=False
        )
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def search(self, query: str, top_k: int = 3) -> List[Document]:
        n_docs = len(self.documents)
        k_candidates = min(n_docs, max(top_k * 4, 15))

        # 1. Lexical ranking 
        bm25_scores = self.bm25.get_scores(self._tokenize(query))
        bm25_ranks = np.argsort(-bm25_scores)[:k_candidates]

        # 2. Dense semantic ranking 
        q_emb = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        dense_scores = self.doc_embeddings @ q_emb
        dense_ranks = np.argsort(-dense_scores)[:k_candidates]

        # 3. RRF
        rrf_scores: Dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, idx in enumerate(dense_ranks):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.rrf_k + rank + 1)

        sorted_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        return [self.documents[i] for i in sorted_indices]
    
class SearchEnvironment:
    """Interactive search environment for RL rollouts and evaluation."""

    SYSTEM_PROMPT = (
        "You are a research search agent. Answer the user's question accurately using retrieved evidence.\n"
        "Rules:\n"
        "1. Think step-by-step inside <think>...</think> tags.\n"
        "2. If you need external facts or post-cutoff information, call <search>concise query</search>.\n"
        "3. After <search>, you will receive <context>[Doc ID] Title: Text</context>.\n"
        "4. You may perform multiple sequential searches for multi-hop questions, or 0 searches if already certain.\n"
        "5. Provide your final response inside <answer>...</answer> with inline citations like [Doc 1].\n"
        "6. If the retrieved context lacks sufficient evidence, explicitly abstain inside <answer>Insufficient evidence in retrieved sources.</answer>."
    )

    def __init__(
        self,
        index: HybridSearchIndex,
        max_steps: int = 4,
        top_k_per_search: int = 3,
        use_live_web_fallback: bool = False,
    ) -> None:
        self.index = index
        self.max_steps = max_steps
        self.top_k_per_search = top_k_per_search
        self.use_live_web_fallback = use_live_web_fallback

    def _live_web_search(self, query: str, max_results: int = 2) -> List[Document]:
        try:
            from duckduckgo_search import DDGS

            docs: List[Document] = []
            with DDGS() as ddgs:
                for i, r in enumerate(ddgs.text(query, max_results=max_results)):
                    docs.append(
                        Document(
                            doc_id=f"Web_{i+1}",
                            title=r.get("title", "Web Result"),
                            text=r.get("body", ""),
                            source="live_web",
                        )
                    )
            return docs
        except Exception:
            return []

    def format_context(self, docs: List[Document]) -> str:
        if not docs:
            return "<context>No relevant documents found.</context>"
        lines = [f"[{d.doc_id}] {d.title}: {d.text}" for d in docs]
        return "<context>\n" + "\n".join(lines) + "\n</context>"

    def run_episode(
        self,
        question: str,
        generate_fn: Callable[[str], Tuple[str, int]],
    ) -> RolloutTrajectory:
        """
        generate_fn(prompt) returns (generated_text, num_generated_tokens).
        """
        prompt = f"{self.SYSTEM_PROMPT}\n\nQuestion: {question}\n"
        transcript = ""
        search_queries: List[str] = []
        retrieved_docs: List[Document] = []
        seen_ids = set()
        total_output_tokens = 0
        final_answer = ""
        valid_format = False

        for _ in range(self.max_steps):
            chunk, n_tokens = generate_fn(prompt + transcript)
            total_output_tokens += n_tokens
            transcript += chunk

            answer_match = ANSWER_TAG_RE.search(chunk)
            if answer_match:
                final_answer = answer_match.group(1).strip()
                valid_format = True
                break

            search_match = SEARCH_TAG_RE.search(chunk)
            if search_match:
                query = search_match.group(1).strip()
                search_queries.append(query)
                docs = self.index.search(query, top_k=self.top_k_per_search)
                if self.use_live_web_fallback:
                    docs.extend(self._live_web_search(query, max_results=1))

                for d in docs:
                    if d.doc_id not in seen_ids:
                        retrieved_docs.append(d)
                        seen_ids.add(d.doc_id)

                obs = "\n" + self.format_context(docs) + "\n"
                transcript += obs
            else:
                # Model stopped without <search> or <answer>
                final_answer = chunk.strip()
                valid_format = False
                break

        return RolloutTrajectory(
            question=question,
            full_transcript=transcript,
            final_answer=final_answer,
            search_queries=search_queries,
            retrieved_docs=retrieved_docs,
            search_calls=len(search_queries),
            output_tokens=total_output_tokens,
            valid_format=valid_format,
        )