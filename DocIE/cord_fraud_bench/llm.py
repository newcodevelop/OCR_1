from __future__ import annotations

import json
import re
from typing import Any
import requests

from .utils import vlog


def call_ollama(
    prompt: str,
    model: str = "qwen2.5:7b-instruct",
    base_url: str = "http://localhost:11434",
    timeout: int = 180,
    verbose: bool = False,
) -> str:
    url = base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You write concise benchmark questions. Follow the user's JSON/output constraints exactly."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.4, "num_predict": 300},
    }
    if verbose:
        vlog("\n[OLLAMA REQUEST]\n" + prompt[:3000], True)
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    text = data.get("message", {}).get("content", "")
    if verbose:
        vlog("\n[OLLAMA RESPONSE]\n" + text[:3000], True)
    return text.strip()


def _strip_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def paraphrase_question(question: str, fraud_type: str, use_llm: bool, model: str, base_url: str, timeout: int, verbose: bool = False) -> str:
    if not use_llm:
        return question
    prompt = f"""
Rewrite this invoice/receipt fraud-detection benchmark question naturally.
Preserve the exact meaning. Do not add new evidence requirements. Do not mention that the image was tampered programmatically.
Fraud/anomaly type: {fraud_type}
Original question: {question}
Return only the rewritten question.
""".strip()
    try:
        out = call_ollama(prompt, model=model, base_url=base_url, timeout=timeout, verbose=verbose)
        out = out.strip().strip('"')
        if 8 <= len(out) <= 350:
            return out
    except Exception as e:
        if verbose:
            vlog(f"[LLM:WARN] paraphrase failed: {e}", True)
    return question


def plan_fraud_question(
    variant_state: dict[str, Any],
    use_llm: bool,
    model: str,
    base_url: str,
    timeout: int,
    verbose: bool = False,
) -> dict[str, Any]:
    ft = variant_state.get("fraud_type", "unknown")
    fallback = {
        "question": default_question_for_fraud(ft),
        "reasoning_focus": ft,
        "answer_type": "fraud_detection_with_evidence",
    }
    if not use_llm:
        return fallback
    prompt = f"""
You are designing a challenging visual-language question for a SINGLE invoice/receipt image.
The image may contain a subtle invoice-fraud/anomaly injected by a program. The VLM being evaluated will see only the image.

Your job: write ONE concrete question that tests whether the model can detect the specific anomaly from the image.
Do NOT ask a generic question like "Is there any fraud?" unless no better question is possible.
Do NOT reveal the exact answer.
Do NOT mention that the document was edited or tampered by a program.
Prefer questions that require arithmetic, line-item reasoning, tax/total checking, duplicate-row detection, missing-field detection, or currency consistency.

Known injected anomaly metadata for question design only:
{json.dumps(variant_state, ensure_ascii=False, indent=2)[:5000]}

Return JSON only:
{{
  "question": "...",
  "reasoning_focus": "...",
  "answer_type": "..."
}}
""".strip()
    try:
        out = call_ollama(prompt, model=model, base_url=base_url, timeout=timeout, verbose=verbose)
        js = _strip_json(out)
        if js and isinstance(js.get("question"), str) and len(js["question"]) >= 10:
            if is_generic(js["question"]):
                return fallback
            return js
    except Exception as e:
        if verbose:
            vlog(f"[LLM:WARN] planner failed: {e}", True)
    return fallback


def is_generic(q: str) -> bool:
    ql = q.lower()
    bad = [
        "is there any fraud",
        "detect any fraud",
        "verify the invoice",
        "check the invoice",
        "is this invoice valid",
    ]
    return any(b in ql for b in bad)


def default_question_for_fraud(fraud_type: str) -> str:
    return {
        "clean": "Does this receipt show any arithmetic or line-item fraud, or does it appear internally consistent?",
        "line_total_mismatch": "Does any line item have a displayed amount that disagrees with its quantity multiplied by its unit price?",
        "subtotal_mismatch": "Does the displayed subtotal agree with the visible line-item amounts?",
        "total_mismatch": "Does the final total correctly follow from the visible subtotal, tax, service charge, discount, and other charges?",
        "tax_mismatch": "Is the displayed tax amount consistent with the subtotal and the rest of the receipt totals?",
        "duplicate_line_item": "Is any line item duplicated or suspiciously repeated in the receipt?",
        "missing_total_field": "Is the final total amount missing or unreadable in the receipt?",
        "unexplained_extra_charge": "Does the final total include an unexplained extra amount not supported by the visible line items and charges?",
        "currency_inconsistency": "Is there any currency inconsistency in the displayed total or amount fields?",
    }.get(fraud_type, "What specific invoice or receipt anomaly can be identified from the visible fields and line items?")
