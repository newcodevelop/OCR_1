from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Optional

from PIL import Image
from tqdm import tqdm

from .schemas import NormalizedDocument, FieldValue, FraudVariant
from .utils import read_jsonl, write_jsonl, parse_money, format_like, bbox_union, safe_name, normalize_item_name, vlog
from .image_edit import (
    replace_text_in_bbox,
    hide_text_in_bbox,
    insert_row_like,
    configure_inpainting,
    get_inpainting_metadata,
)


def _fv(doc: NormalizedDocument, *keys: str) -> tuple[str, FieldValue] | None:
    for k in keys:
        if k in doc.fields and doc.fields[k].bbox and doc.fields[k].value:
            return k, doc.fields[k]
    return None


def _money_field(doc: NormalizedDocument, *keys: str) -> tuple[str, FieldValue, float] | None:
    got = _fv(doc, *keys)
    if not got:
        return None
    k, f = got
    v = parse_money(f.value)
    if v is None:
        return None
    return k, f, v


def _item_val(item: dict[str, FieldValue], *keys: str) -> tuple[str, FieldValue, float] | None:
    for k in keys:
        if k in item and item[k].bbox and item[k].value:
            v = parse_money(item[k].value)
            if v is not None:
                return k, item[k], v
    return None


def _item_text(item: dict[str, FieldValue], *keys: str) -> tuple[str, FieldValue] | None:
    for k in keys:
        if k in item and item[k].bbox and item[k].value:
            return k, item[k]
    return None


def _line_total_candidates(doc: NormalizedDocument):
    """Rows whose visible amount can be tampered with.

    CORD receipts often have description + line_total but no explicit unit price.
    The older version required quantity, unit_price and line_total, so almost all
    real CORD receipts were considered ineligible and only clean variants were produced.
    """
    for idx, item in enumerate(doc.line_items):
        q = _item_val(item, "quantity")
        p = _item_val(item, "unit_price")
        lt = _item_val(item, "line_total") or _item_val(item, "unit_price")
        name = _item_text(item, "description")
        if lt and name:
            yield idx, item, name, q, p, lt


def can_make(doc: NormalizedDocument, fraud_type: str) -> bool:
    if fraud_type == "line_total_mismatch":
        return any(True for _ in _line_total_candidates(doc))
    if fraud_type == "subtotal_mismatch":
        return _money_field(doc, "subtotal") is not None
    if fraud_type == "total_mismatch":
        return _money_field(doc, "total") is not None
    if fraud_type == "tax_mismatch":
        return _money_field(doc, "tax") is not None and _money_field(doc, "subtotal") is not None
    if fraud_type == "duplicate_line_item":
        return any(_item_text(it, "description") and (_item_val(it, "line_total") or _item_val(it, "unit_price")) for it in doc.line_items)
    if fraud_type == "missing_total_field":
        return _money_field(doc, "total") is not None
    if fraud_type == "unexplained_extra_charge":
        return _money_field(doc, "total") is not None
    if fraud_type == "currency_inconsistency":
        return _money_field(doc, "total") is not None
    if fraud_type == "clean":
        return True
    return False


def _variant_base(doc: NormalizedDocument, fraud_type: str, out_img: Path, variant_id: str) -> dict[str, Any]:
    meta = get_inpainting_metadata()
    meta.update({
        "synthetic_benchmark_use_only": True,
        "source_dataset": "CORD-v2",
    })
    return {
        "variant_id": variant_id,
        "source_doc_id": doc.doc_id,
        "fraud_type": fraud_type,
        "original_image_path": doc.image_path,
        "tampered_image_path": str(out_img),
        "modified_fields": {},
        "modified_line_items": [],
        "gold": {},
        "evidence": [],
        "metadata": meta,
    }


def make_clean(doc: NormalizedDocument, out_img: Path, variant_id: str, rng: random.Random) -> FraudVariant:
    Image.open(doc.image_path).convert("RGB").save(out_img)
    data = _variant_base(doc, "clean", out_img, variant_id)
    data["gold"] = {
        "fraud_detected": False,
        "fraud_type": "clean",
        "explanation": "No programmatic fraud was injected into this image."
    }
    return FraudVariant(**data)


def make_line_total_mismatch(doc: NormalizedDocument, out_img: Path, variant_id: str, rng: random.Random) -> FraudVariant | None:
    candidates = list(_line_total_candidates(doc))
    if not candidates:
        return None
    idx, item, name, q, p, lt = rng.choice(candidates)
    old = lt[2]

    # If quantity and unit price are present, compute the expected row total.
    # Otherwise, for CORD receipts, the fraud is a subtle row-amount tamper that
    # can be detected through subtotal/sum inconsistency or local row anomaly.
    expected = q[2] * p[2] if q and p else None
    base = expected if expected is not None else old
    delta = max(1.0, round(abs(base) * rng.choice([0.10, 0.15, 0.20]), 2))
    new = old + delta if rng.random() < 0.5 else max(0.01, old - delta)
    new_text = format_like(lt[1].value, new)
    img = Image.open(doc.image_path).convert("RGB")
    img2 = replace_text_in_bbox(img, lt[1].bbox, lt[1].value, new_text, align="right")
    img2.save(out_img)
    data = _variant_base(doc, "line_total_mismatch", out_img, variant_id)
    data["modified_line_items"] = [{"row_index": idx, "field": "line_total", "old_value": lt[1].value, "new_value": new_text}]
    if expected is not None:
        explanation = f"For row {idx}, quantity × unit price = {q[2]} × {p[2]} = {expected:.2f}, but the displayed row amount was changed to {new:.2f}."
    else:
        explanation = f"The displayed amount for row {idx} was programmatically changed from {old:.2f} to {new:.2f}."
    data["gold"] = {
        "fraud_detected": True,
        "fraud_type": "line_total_mismatch",
        "row_index": idx,
        "item_name": name[1].value,
        "quantity": q[2] if q else None,
        "unit_price": p[2] if p else None,
        "expected_line_total": round(expected, 2) if expected is not None else None,
        "original_displayed_line_total": round(old, 2),
        "displayed_line_total_after_tamper": round(new, 2),
        "difference": round(new - (expected if expected is not None else old), 2),
        "explanation": explanation,
    }
    ev = [
        {"field": "description", "text": name[1].value, "bbox": name[1].bbox},
        {"field": "tampered_line_total", "text": new_text, "bbox": lt[1].bbox},
    ]
    if q:
        ev.append({"field": "quantity", "text": q[1].value, "bbox": q[1].bbox})
    if p:
        ev.append({"field": "unit_price", "text": p[1].value, "bbox": p[1].bbox})
    data["evidence"] = ev
    return FraudVariant(**data)

def _edit_money_field(doc: NormalizedDocument, out_img: Path, variant_id: str, fraud_type: str, field_key: str, rng: random.Random) -> FraudVariant | None:
    m = _money_field(doc, field_key)
    if not m:
        return None
    k, f, old = m
    delta = max(1.0, round(abs(old) * rng.choice([0.07, 0.11, 0.17]), 2))
    new = old + delta if rng.random() < 0.5 else max(0.01, old - delta)
    new_text = format_like(f.value, new)
    img = Image.open(doc.image_path).convert("RGB")
    img2 = replace_text_in_bbox(img, f.bbox, f.value, new_text, align="right")
    img2.save(out_img)
    data = _variant_base(doc, fraud_type, out_img, variant_id)
    data["modified_fields"] = {field_key: {"old_value": f.value, "new_value": new_text}}
    data["gold"] = {
        "fraud_detected": True,
        "fraud_type": fraud_type,
        "tampered_field": field_key,
        "original_value": old,
        "displayed_value_after_tamper": round(new, 2),
        "difference_from_original": round(new - old, 2),
        "explanation": f"The {field_key} value was programmatically changed from {old:.2f} to {new:.2f}."
    }
    data["evidence"] = [{"field": f"tampered_{field_key}", "text": new_text, "bbox": f.bbox}]
    return FraudVariant(**data)


def make_subtotal_mismatch(doc, out_img, variant_id, rng):
    return _edit_money_field(doc, out_img, variant_id, "subtotal_mismatch", "subtotal", rng)


def make_total_mismatch(doc, out_img, variant_id, rng):
    return _edit_money_field(doc, out_img, variant_id, "total_mismatch", "total", rng)


def make_tax_mismatch(doc, out_img, variant_id, rng):
    return _edit_money_field(doc, out_img, variant_id, "tax_mismatch", "tax", rng)


def make_missing_total_field(doc: NormalizedDocument, out_img: Path, variant_id: str, rng: random.Random) -> FraudVariant | None:
    m = _money_field(doc, "total")
    if not m:
        return None
    k, f, old = m
    img = Image.open(doc.image_path).convert("RGB")
    img2 = hide_text_in_bbox(img, f.bbox, pad=2)
    img2.save(out_img)
    data = _variant_base(doc, "missing_total_field", out_img, variant_id)
    data["modified_fields"] = {"total": {"old_value": f.value, "new_value": "<erased>"}}
    data["gold"] = {
        "fraud_detected": True,
        "fraud_type": "missing_total_field",
        "missing_field": "total",
        "original_value": old,
        "explanation": "The final total value was erased from the receipt image."
    }
    data["evidence"] = [{"field": "erased_total_region", "text": "", "bbox": f.bbox}]
    return FraudVariant(**data)


def make_duplicate_line_item(doc: NormalizedDocument, out_img: Path, variant_id: str, rng: random.Random) -> FraudVariant | None:
    choices = []
    for idx, it in enumerate(doc.line_items):
        name = _item_text(it, "description")
        lt = _item_val(it, "line_total") or _item_val(it, "unit_price")
        if name and lt:
            choices.append((idx, it))
    if not choices:
        return None
    idx, item = rng.choice(choices)
    segments = []
    boxes = []
    for key in ["description", "quantity", "unit_price", "line_total"]:
        if key in item and item[key].bbox:
            segments.append((item[key].value, item[key].bbox))
            boxes.append(item[key].bbox)
    row_bbox = bbox_union(boxes)
    if not row_bbox:
        return None
    # Offset one row height down when possible.
    row_h = max(14, int(row_bbox[3] - row_bbox[1] + 4))
    offset = row_h
    img = Image.open(doc.image_path).convert("RGB")
    if row_bbox[3] + offset + row_h > img.height:
        offset = -row_h
    if row_bbox[1] + offset < 0:
        return None
    img2, ev = insert_row_like(img, row_bbox, segments, offset)
    img2.save(out_img)
    data = _variant_base(doc, "duplicate_line_item", out_img, variant_id)
    data["modified_line_items"] = [{"source_row_index": idx, "inserted_offset": offset}]
    data["gold"] = {
        "fraud_detected": True,
        "fraud_type": "duplicate_line_item",
        "duplicated_row_index": idx,
        "item_name": item.get("description").value if item.get("description") else None,
        "explanation": "A visually similar duplicate of an existing line item row was inserted."
    }
    data["evidence"] = ev
    return FraudVariant(**data)


def make_unexplained_extra_charge(doc: NormalizedDocument, out_img: Path, variant_id: str, rng: random.Random) -> FraudVariant | None:
    total = _money_field(doc, "total")
    if not total:
        return None
    k, f, old_total = total
    extra = rng.choice([2.00, 5.00, 7.50, 10.00])
    new_total = old_total + extra
    new_text = format_like(f.value, new_total)
    img = Image.open(doc.image_path).convert("RGB")
    img2 = replace_text_in_bbox(img, f.bbox, f.value, new_text, align="right")
    img2.save(out_img)
    data = _variant_base(doc, "unexplained_extra_charge", out_img, variant_id)
    data["modified_fields"] = {"total": {"old_value": f.value, "new_value": new_text, "extra_charge": extra}}
    data["gold"] = {
        "fraud_detected": True,
        "fraud_type": "unexplained_extra_charge",
        "original_total": old_total,
        "displayed_total_after_tamper": round(new_total, 2),
        "unexplained_extra_amount": extra,
        "explanation": f"The total was increased by {extra:.2f} without changing supporting line items or subtotal/tax fields."
    }
    data["evidence"] = [{"field": "tampered_total", "text": new_text, "bbox": f.bbox}]
    return FraudVariant(**data)


def make_currency_inconsistency(doc: NormalizedDocument, out_img: Path, variant_id: str, rng: random.Random) -> FraudVariant | None:
    m = _money_field(doc, "total")
    if not m:
        return None
    k, f, old = m
    new_text = "$" + f"{old:.2f}"
    img = Image.open(doc.image_path).convert("RGB")
    img2 = replace_text_in_bbox(img, f.bbox, f.value, new_text, align="right")
    img2.save(out_img)
    data = _variant_base(doc, "currency_inconsistency", out_img, variant_id)
    data["modified_fields"] = {"total": {"old_value": f.value, "new_value": new_text}}
    data["gold"] = {
        "fraud_detected": True,
        "fraud_type": "currency_inconsistency",
        "tampered_field": "total",
        "original_value": f.value,
        "displayed_value_after_tamper": new_text,
        "explanation": "The currency marker of the total was changed, creating a currency inconsistency."
    }
    data["evidence"] = [{"field": "tampered_total_currency", "text": new_text, "bbox": f.bbox}]
    return FraudVariant(**data)


FRAUD_MAKERS = {
    "clean": make_clean,
    "line_total_mismatch": make_line_total_mismatch,
    "subtotal_mismatch": make_subtotal_mismatch,
    "total_mismatch": make_total_mismatch,
    "tax_mismatch": make_tax_mismatch,
    "duplicate_line_item": make_duplicate_line_item,
    "missing_total_field": make_missing_total_field,
    "unexplained_extra_charge": make_unexplained_extra_charge,
    "currency_inconsistency": make_currency_inconsistency,
}

DEFAULT_FRAUD_TYPES = [
    "line_total_mismatch",
    "subtotal_mismatch",
    "total_mismatch",
    "tax_mismatch",
    "duplicate_line_item",
    "missing_total_field",
    "unexplained_extra_charge",
    "currency_inconsistency",
]


def generate_fraud_variants(
    normalized_path: str | Path,
    out_dir: str | Path,
    variants_per_doc: int = 2,
    fraud_types: list[str] | None = None,
    seed: int = 42,
    verbose: bool = False,
    inpaint_backend: str = "auto",
    inpaint_mask_pad: int = 3,
    inpaint_cv2_radius: int = 5,
    inpaint_feather_radius: float = 0.8,
) -> Path:
    configure_inpainting(
        backend=inpaint_backend,
        mask_pad=inpaint_mask_pad,
        cv2_radius=inpaint_cv2_radius,
        feather_radius=inpaint_feather_radius,
    )
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    img_dir = out_dir / "tampered_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(normalized_path)
    docs = [NormalizedDocument(**r) for r in rows]
    fraud_types = fraud_types or DEFAULT_FRAUD_TYPES
    variants: list[dict[str, Any]] = []

    for doc in tqdm(docs, desc="fraud-variants"):
        eligible = [ft for ft in fraud_types if ft in FRAUD_MAKERS and can_make(doc, ft)]
        if not eligible:
            if verbose:
                vlog(f"[FRAUD:SKIP] {doc.doc_id}: no eligible fraud types", True)
            continue
        # Prefer actual fraud. The earlier version sampled from a list that included
        # clean, and if annotations were sparse it often produced only clean images.
        # Now clean is generated only if explicitly requested via --fraud-types clean.
        non_clean = [ft for ft in eligible if ft != "clean"]
        pool = non_clean if non_clean else eligible
        if verbose and len(variants) < 20:
            vlog(f"[FRAUD:ELIGIBLE] {doc.doc_id}: eligible={eligible} chosen_pool={pool}", True)
        chosen = rng.sample(pool, k=min(variants_per_doc, len(pool)))
        for ft in chosen:
            variant_id = f"{doc.doc_id}__{ft}__{len(variants):06d}"
            out_img = img_dir / f"{safe_name(variant_id)}.png"
            try:
                var = FRAUD_MAKERS[ft](doc, out_img, variant_id, rng)
            except Exception as e:
                if verbose:
                    vlog(f"[FRAUD:ERROR] {doc.doc_id} {ft}: {e}", True)
                continue
            if var is None:
                continue
            variants.append(var.model_dump())
            if verbose and len(variants) <= 8:
                vlog(f"[FRAUD:SAMPLE] {variant_id}: type={ft} image={out_img}", True)

    out_path = out_dir / "fraud_variants.jsonl"
    write_jsonl(out_path, variants)
    if verbose:
        from collections import Counter
        counts = Counter(v.get("fraud_type") for v in variants)
        vlog(f"[FRAUD:COUNTS] {dict(counts)}", True)
    vlog(f"[FRAUD:DONE] wrote {len(variants)} variants -> {out_path}", verbose)
    return out_path
