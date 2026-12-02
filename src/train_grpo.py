from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from src.rewards import compute_trajectory_reward
from src.search_envi import (
    ANSWER_TAG_RE,
    SEARCH_TAG_RE,
    Document,
    HybridSearchIndex,
    RolloutTrajectory,
    SearchEnvironment,
)


def build_training_dataset(bench_items: List[Dict], env: SearchEnvironment) -> Dataset:
    records = []
    for item in bench_items:
        prompt = f"{env.SYSTEM_PROMPT}\n\nQuestion: {item['question']}\n"
        records.append(
            {
                "prompt": prompt,
                "question": item["question"],
                "gold_answer": item["gold_answer"],
                "gold_doc_ids": json.dumps(item.get("gold_doc_ids", [])),
                "answerable": item.get("answerable", True),
            }
        )
    return Dataset.from_list(records)


def make_search_rollout_reward_fn(env: SearchEnvironment):

    def reward_fn(
        prompts: List[str],
        completions: List[str],
        question: List[str],
        gold_answer: List[str],
        gold_doc_ids: List[str],
        answerable: List[bool],
        **kwargs,
    ) -> List[float]:
        rewards: List[float] = []

        for comp, q, g_ans, g_docs_json, is_ans in zip(
            completions, question, gold_answer, gold_doc_ids, answerable
        ):
            search_queries = [m.strip() for m in SEARCH_TAG_RE.findall(comp) if m.strip()]
            retrieved_docs: List[Document] = []
            seen_ids = set()

            for sq in search_queries[: env.max_steps]:
                for d in env.index.search(sq, top_k=env.top_k_per_search):
                    if d.doc_id not in seen_ids:
                        retrieved_docs.append(d)
                        seen_ids.add(d.doc_id)

            ans_match = ANSWER_TAG_RE.search(comp)
            final_answer = ans_match.group(1).strip() if ans_match else comp.strip()

            traj = RolloutTrajectory(
                question=q,
                full_transcript=comp,
                final_answer=final_answer,
                search_queries=search_queries,
                retrieved_docs=retrieved_docs,
                search_calls=len(search_queries),
                output_tokens=max(1, len(comp.split())),
                valid_format=bool(ans_match),
            )
            item = {
                "gold_answer": g_ans,
                "gold_doc_ids": json.loads(g_docs_json),
                "answerable": is_ans,
            }
            r_dict = compute_trajectory_reward(traj, item)
            rewards.append(float(r_dict["total"]))

        return rewards

    return reward_fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output_dir", type=str, default="checkpoints/grpo-search-agent")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--num_generations", type=int, default=4)
    args = parser.parse_args()

    corpus_raw = json.loads(Path("data/arxiv_corpus.json").read_text(encoding="utf-8"))
    bench_items = json.loads(Path("data/benchmark_qa.json").read_text(encoding="utf-8"))

    docs = [Document(**{k: v for k, v in d.items() if k in Document.__dataclass_fields__}) for d in corpus_raw]
    index = HybridSearchIndex(docs)
    env = SearchEnvironment(index=index, max_steps=3, top_k_per_search=3)

    train_dataset = build_training_dataset(bench_items, env)
    reward_fn = make_search_rollout_reward_fn(env)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = GRPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        num_generations=args.num_generations,
        max_prompt_length=512,
        max_completion_length=256,
        logging_steps=1,
        save_strategy="epoch",
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        report_to="none",
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=reward_fn,
        args=training_args,
        train_dataset=train_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    print(f"Starting TRL GRPO training for {args.model} on {len(train_dataset)} search tasks...")
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"Saved GRPO-adapted LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
