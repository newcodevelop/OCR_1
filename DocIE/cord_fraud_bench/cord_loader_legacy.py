from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from .schemas import NormalizedDocument, FieldValue
from .utils import write_jsonl, bbox_union, safe_name, vlog


def _bbox_from_quad(quad: Any) -> list[float] | None:
    if quad is None:
        return None
    if isinstance(quad, dict):
        xs, ys = [], []
        for k in ["x1", "x2", "x3", "x4"]:
            if k in quad:
                xs.append(float(quad[k]))
        for k in ["y1", "y2", "y3", "y4"]:
            if k in quad:
                ys.append(float(quad[k]))
        if xs and ys:
            return [min(xs), min(ys), max(xs), max(ys)]
    if isinstance(quad, list):
        # list of points or flat list
        if quad and isinstance(quad[0], dict):
            xs = [float(p.get("x", p.get("x1", 0))) for p in quad]
            ys = [float(p.get("y", p.get("y1", 0))) for p in quad]
            return [min(xs), min(ys), max(xs), max(ys)]
        if len(quad) >= 4 and all(isinstance(v, (int, float)) for v in quad):
            if len(quad) == 4:
                return [float(v) for v in quad]
            xs = [float(quad[i]) for i in range(0, len(quad), 2)]
            ys = [float(quad[i]) for i in range(1, len(quad), 2)]
            return [min(xs), min(ys), max(xs), max(ys)]
    return None


def _field_from_nodes(nodes: list[dict[str, Any]]) -> FieldValue | None:
    texts, boxes = [], []
    for n in nodes:
        t = str(n.get("text", "")).strip()
        if t:
            texts.append(t)
        b = _bbox_from_quad(n.get("quad") or n.get("bbox") or n.get("box"))
        boxes.append(b)
    if not texts:
        return None
    return FieldValue(value=" ".join(texts), bbox=bbox_union(boxes), source={"num_nodes": len(nodes)})


def _extract_from_valid_line(valid_line: Any) -> tuple[dict[str, FieldValue], list[dict[str, FieldValue]], dict[str, Any]]:
    """Extract useful fields and menu rows from CORD valid_line format.

    CORD labels commonly look like menu.nm, menu.cnt, menu.price, total.total_price, sub_total.subtotal_price, etc.
    This function is intentionally robust to small schema variations.
    """
    fields: dict[str, FieldValue] = {}
    line_items_by_group: dict[str, dict[str, list[dict[str, Any]]]] = {}
    debug = {"labels": {}}

    if not isinstance(valid_line, list):
        return fields, [], debug

    label_map = {
        "total.total_price": "total",
        "total.cashprice": "total",
        "total.creditcardprice": "total",
        "total.menuqty_cnt": "total_quantity",
        "sub_total.subtotal_price": "subtotal",
        "sub_total.tax_price": "tax",
        "sub_total.service_price": "service_charge",
        "sub_total.discount_price": "discount",
        "sub_total.othersvc_price": "other_charge",
    }
    menu_map = {
        "menu.nm": "description",
        "menu.cnt": "quantity",
        "menu.num": "quantity",
        "menu.price": "unit_price",
        "menu.unitprice": "unit_price",
        "menu.sub_cnt": "quantity",
        "menu.sub_nm": "description",
        "menu.sub_price": "line_total",
        "menu.itemsubtotal": "line_total",
        "menu.discountprice": "discount",
        "menu.vatyn": "tax_flag",
    }

    for row_idx, row in enumerate(valid_line):
        words = row.get("words", []) if isinstance(row, dict) else []
        if not isinstance(words, list):
            continue
        for w in words:
            label = str(w.get("label", "")).strip()
            if not label or label in {"O", "other"}:
                continue
            debug["labels"][label] = debug["labels"].get(label, 0) + 1
            if label in label_map:
                fv = _field_from_nodes([w])
                if fv:
                    fields.setdefault(label_map[label], fv)
            elif label in menu_map:
                # Prefer group_id if present; otherwise use row index.
                group = str(w.get("group_id", row_idx))
                line_items_by_group.setdefault(group, {}).setdefault(menu_map[label], []).append(w)

    line_items: list[dict[str, FieldValue]] = []
    for group, parts in sorted(line_items_by_group.items(), key=lambda kv: kv[0]):
        item: dict[str, FieldValue] = {}
        for canonical, nodes in parts.items():
            fv = _field_from_nodes(nodes)
            if fv:
                item[canonical] = fv
        if item:
            line_items.append(item)

    return fields, line_items, debug


def _get_image(example: dict[str, Any]) -> Image.Image | None:
    for key in ["image", "img", "pixel_values"]:
        if key in example and isinstance(example[key], Image.Image):
            return example[key].convert("RGB")
    # Some HF datasets store path.
    for key in ["image_path", "file_name", "filename"]:
        if key in example and example[key]:
            p = Path(str(example[key]))
            if p.exists():
                return Image.open(p).convert("RGB")
    return None


def _parse_ground_truth(example: dict[str, Any]) -> dict[str, Any]:
    for key in ["ground_truth", "gt", "annotation", "annotations"]:
        if key in example:
            v = example[key]
            if isinstance(v, str):
                try:
                    return json.loads(v)
                except Exception:
                    return {}
            if isinstance(v, dict):
                return v
    return {}


def download_and_normalize_cord(
    out_dir: str | Path,
    split: str = "validation",
    max_docs: int | None = None,
    dataset_name: str = "naver-clova-ix/cord-v2",
    verbose: bool = False,
) -> Path:
    out_dir = Path(out_dir)
    img_dir = out_dir / "images" / split
    norm_dir = out_dir / "normalized"
    img_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    vlog(f"[CORD] Loading {dataset_name} split={split}", verbose)
    ds = load_dataset(dataset_name, split=split)
    if max_docs is not None:
        ds = ds.select(range(min(max_docs, len(ds))))
    vlog(f"[CORD] Loaded {len(ds)} examples", verbose)

    docs: list[dict[str, Any]] = []
    for i, ex in enumerate(tqdm(ds, desc="normalize-cord")):
        img = _get_image(ex)
        if img is None:
            vlog(f"[CORD:SKIP] no image for index={i}", verbose)
            continue
        gt = _parse_ground_truth(ex)
        valid_line = gt.get("valid_line") or gt.get("valid_lines") or ex.get("valid_line")
        fields, line_items, debug = _extract_from_valid_line(valid_line)

        doc_id = f"cord_{split}_{i:06d}"
        image_path = img_dir / f"{doc_id}.png"
        img.save(image_path)
        w, h = img.size
        doc = NormalizedDocument(
            doc_id=doc_id,
            split=split,
            image_path=str(image_path),
            width=w,
            height=h,
            fields=fields,
            line_items=line_items,
            raw={"debug": debug, "hf_keys": list(ex.keys())},
        )
        docs.append(doc.model_dump())
        if verbose and i < 5:
            vlog(f"[CORD:SAMPLE] {doc_id}: fields={list(fields.keys())} line_items={len(line_items)} labels={debug.get('labels', {})}", True)

    out_path = norm_dir / f"cord_{split}.jsonl"
    write_jsonl(out_path, docs)
    vlog(f"[CORD:DONE] wrote {len(docs)} docs -> {out_path}", verbose)
    return out_path
