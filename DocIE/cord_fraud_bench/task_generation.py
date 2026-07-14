from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from collections import Counter

from .schemas import FraudVariant, TaskExample
from .utils import read_jsonl, write_jsonl, vlog
from .llm import paraphrase_question, plan_fraud_question, default_question_for_fraud


def answer_from_variant(v: FraudVariant) -> dict[str, Any]:
    # Gold is exactly the injected fraud metadata.
    return v.gold


def make_split_a(v: FraudVariant) -> TaskExample:
    q = default_question_for_fraud(v.fraud_type)
    return TaskExample(
        task_id=f"{v.variant_id}__A",
        split="A_template",
        source_doc_id=v.source_doc_id,
        variant_id=v.variant_id,
        image_path=v.tampered_image_path,
        fraud_type=v.fraud_type,
        question=q,
        answer=answer_from_variant(v),
        evidence=v.evidence,
        metadata={"question_source": "template"},
    )


def make_split_b(v: FraudVariant, use_llm: bool, model: str, base_url: str, timeout: int, verbose: bool) -> TaskExample:
    q0 = default_question_for_fraud(v.fraud_type)
    q = paraphrase_question(q0, v.fraud_type, use_llm=use_llm, model=model, base_url=base_url, timeout=timeout, verbose=verbose)
    return TaskExample(
        task_id=f"{v.variant_id}__B",
        split="B_llm_paraphrase",
        source_doc_id=v.source_doc_id,
        variant_id=v.variant_id,
        image_path=v.tampered_image_path,
        fraud_type=v.fraud_type,
        question=q,
        answer=answer_from_variant(v),
        evidence=v.evidence,
        metadata={"question_source": "llm_paraphrase" if use_llm else "template_fallback", "canonical_question": q0},
    )


def make_split_c(v: FraudVariant, use_llm: bool, model: str, base_url: str, timeout: int, verbose: bool) -> TaskExample:
    state = {
        "variant_id": v.variant_id,
        "fraud_type": v.fraud_type,
        "modified_fields": v.modified_fields,
        "modified_line_items": v.modified_line_items,
        "gold_summary": v.gold,
        "evidence_summary": v.evidence[:5],
    }
    plan = plan_fraud_question(state, use_llm=use_llm, model=model, base_url=base_url, timeout=timeout, verbose=verbose)
    q = plan.get("question") or default_question_for_fraud(v.fraud_type)
    return TaskExample(
        task_id=f"{v.variant_id}__C",
        split="C_llm_fraud_reasoning",
        source_doc_id=v.source_doc_id,
        variant_id=v.variant_id,
        image_path=v.tampered_image_path,
        fraud_type=v.fraud_type,
        question=q,
        answer=answer_from_variant(v),
        evidence=v.evidence,
        metadata={"question_source": "llm_planner" if use_llm else "deterministic_planner", "planner": plan},
    )


def build_tasks(
    variants_path: str | Path,
    out_dir: str | Path,
    use_llm: bool = False,
    llm_model: str = "qwen2.5:7b-instruct",
    llm_base_url: str = "http://localhost:11434",
    llm_timeout: int = 180,
    verbose: bool = False,
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [FraudVariant(**r) for r in read_jsonl(variants_path)]
    vlog(f"[TASK] loaded {len(variants)} variants from {variants_path}", verbose)
    A, B, C = [], [], []
    for i, v in enumerate(variants):
        A.append(make_split_a(v).model_dump())
        B.append(make_split_b(v, use_llm, llm_model, llm_base_url, llm_timeout, verbose).model_dump())
        C.append(make_split_c(v, use_llm, llm_model, llm_base_url, llm_timeout, verbose).model_dump())
        if verbose and i < 5:
            vlog(f"[TASK:SAMPLE] {v.variant_id} fraud={v.fraud_type}\n  C-Q: {C[-1]['question']}\n  gold: {C[-1]['answer']}", True)
    paths = {
        "A": out_dir / "split_A_template.jsonl",
        "B": out_dir / "split_B_llm_paraphrase.jsonl",
        "C": out_dir / "split_C_llm_fraud_reasoning.jsonl",
        "ALL": out_dir / "all_tasks.jsonl",
    }
    write_jsonl(paths["A"], A)
    write_jsonl(paths["B"], B)
    write_jsonl(paths["C"], C)
    write_jsonl(paths["ALL"], A + B + C)
    if verbose:
        cnt = Counter(x["fraud_type"] for x in C)
        vlog(f"[TASK:DONE] wrote tasks -> {out_dir}", True)
        vlog(f"[TASK:COUNTS] {dict(cnt)}", True)
    return paths
