from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.rewards import (
    citation_grounding_score,
    compute_trajectory_reward,
    is_abstention,
    token_f1,
)
from src.search_envi import Document, RolloutTrajectory, SearchEnvironment


@dataclass
class StrategyMetrics:
    strategy_name: str
    mean_reward: float
    answer_f1: float
    citation_grounding: float
    abstention_accuracy: float
    avg_search_calls: float
    avg_output_tokens: float
    avg_latency_sec: float


class SearchEvalHarness:
    def __init__(self, env: SearchEnvironment, benchmark_items: List[Dict]) -> None:
        self.env = env
        self.benchmark_items = benchmark_items

    def _run_no_search(
        self, question: str, generate_fn: Callable[[str], Tuple[str, int]]
    ) -> RolloutTrajectory:
        prompt = (
            "Answer the question concisely inside <answer>...</answer> tags based only on your internal knowledge. "
            "If uncertain, write <answer>Insufficient evidence in retrieved sources.</answer>.\n\n"
            f"Question: {question}\n"
        )
        chunk, n_tokens = generate_fn(prompt)
        import re

        m = re.search(r"<answer>(.*?)</answer>", chunk, re.DOTALL | re.IGNORECASE)
        ans = m.group(1).strip() if m else chunk.strip()
        return RolloutTrajectory(
            question=question,
            full_transcript=chunk,
            final_answer=ans,
            search_queries=[],
            retrieved_docs=[],
            search_calls=0,
            output_tokens=n_tokens,
            valid_format=bool(m),
        )

    def _run_fixed_rag(
        self, question: str, generate_fn: Callable[[str], Tuple[str, int]]
    ) -> RolloutTrajectory:
        docs = self.env.index.search(question, top_k=self.env.top_k_per_search)
        ctx = self.env.format_context(docs)
        prompt = (
            f"{self.env.SYSTEM_PROMPT}\n\n"
            f"Question: {question}\n"
            f"Retrieved Context (Fixed 1-Step RAG):\n{ctx}\n"
            "Do not call <search>. Provide your final response directly inside <answer>...</answer> with citations.\n"
        )
        chunk, n_tokens = generate_fn(prompt)
        import re

        m = re.search(r"<answer>(.*?)</answer>", chunk, re.DOTALL | re.IGNORECASE)
        ans = m.group(1).strip() if m else chunk.strip()
        return RolloutTrajectory(
            question=question,
            full_transcript=f"{ctx}\n{chunk}",
            final_answer=ans,
            search_queries=[question],
            retrieved_docs=docs,
            search_calls=1,
            output_tokens=n_tokens,
            valid_format=bool(m),
        )

    def evaluate_strategy(
        self,
        strategy_name: str,
        mode: str,
        generate_fn: Callable[[str], Tuple[str, int]],
    ) -> Tuple[StrategyMetrics, List[Dict]]:
        rewards, f1s, citations, abstentions = [], [], [], []
        calls_list, tokens_list, latencies = [], [], []
        detailed_logs: List[Dict] = []

        for item in self.benchmark_items:
            t0 = time.perf_counter()
            if mode == "no_search":
                traj = self._run_no_search(item["question"], generate_fn)
            elif mode == "fixed_rag":
                traj = self._run_fixed_rag(item["question"], generate_fn)
            elif mode == "agent":
                traj = self.env.run_episode(item["question"], generate_fn)
            else:
                raise ValueError(f"Unknown evaluation mode: {mode}")
            dt = time.perf_counter() - t0

            r_dict = compute_trajectory_reward(traj, item)
            rewards.append(r_dict["total"])
            calls_list.append(traj.search_calls)
            tokens_list.append(traj.output_tokens)
            latencies.append(dt)

            if item.get("answerable", True):
                f1s.append(token_f1(traj.final_answer, item["gold_answer"]))
                if traj.retrieved_docs:
                    citations.append(citation_grounding_score(traj.final_answer, traj.retrieved_docs))
            else:
                abstentions.append(1.0 if is_abstention(traj.final_answer) else 0.0)

            detailed_logs.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "search_calls": traj.search_calls,
                    "output_tokens": traj.output_tokens,
                    "reward": r_dict,
                    "final_answer": traj.final_answer,
                }
            )

        metrics = StrategyMetrics(
            strategy_name=strategy_name,
            mean_reward=round(float(np.mean(rewards)), 4),
            answer_f1=round(float(np.mean(f1s)) if f1s else 0.0, 4),
            citation_grounding=round(float(np.mean(citations)) if citations else 0.0, 4),
            abstention_accuracy=round(float(np.mean(abstentions)) if abstentions else 0.0, 4),
            avg_search_calls=round(float(np.mean(calls_list)), 3),
            avg_output_tokens=round(float(np.mean(tokens_list)), 1),
            avg_latency_sec=round(float(np.mean(latencies)), 3),
        )
        return metrics, detailed_logs

    @staticmethod
    def plot_pareto_frontier(
        results: List[StrategyMetrics],
        output_path: str = "results/pareto_frontier.png",
    ) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 5), dpi=140)

        for idx, m in enumerate(results):
            ax.scatter(
                m.avg_search_calls,
                m.answer_f1,
                s=max(120, m.avg_output_tokens * 0.8),
                alpha=0.85,
                edgecolors="black",
                linewidths=1.2,
            )
            y_offset = -18 if idx == 3 else 6
            ax.annotate(
                f"{m.strategy_name}\n(F1={m.answer_f1:.2f}, Cit={m.citation_grounding:.2f})",
                (m.avg_search_calls, m.answer_f1),
                textcoords="offset points",
                xytext=(10, y_offset),
                fontsize=8.5,
            )

        ax.set_xlim(-0.08, 1.42)
        ax.set_ylim(0.045, 0.138)


        ax.set_title("Search Efficiency Pareto Frontier: Answer F1 vs Avg Search Calls", fontsize=11, fontweight="bold")
        ax.set_xlabel("Average Search Tool Calls per Query (Lower = Faster & Cheaper)")
        ax.set_ylabel("Answer Token F1 (Higher = More Accurate)")
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close(fig)

    @staticmethod
    def save_report(
        results: List[StrategyMetrics],
        output_json: str = "results/benchmark_summary.json",
    ) -> None:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(r) for r in results]
        Path(output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
