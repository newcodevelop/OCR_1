from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from .schemas import NormalizedDocument, FieldValue
from .utils import write_jsonl, bbox_union, vlog


def _try_json(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def _bbox_from_quad(quad: Any) -> list[float] | None:
    """Convert CORD quadrilateral formats to [x1,y1,x2,y2]."""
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

        if all(k in quad for k in ["left", "top", "width", "height"]):
            x1, y1 = float(quad["left"]), float(quad["top"])
            return [x1, y1, x1 + float(quad["width"]), y1 + float(quad["height"])]

        if all(k in quad for k in ["x", "y", "w", "h"]):
            x1, y1 = float(quad["x"]), float(quad["y"])
            return [x1, y1, x1 + float(quad["w"]), y1 + float(quad["h"])]

    if isinstance(quad, list):
        if quad and isinstance(quad[0], dict):
            xs = [float(p.get("x", p.get("x1", p.get("left", 0)))) for p in quad]
            ys = [float(p.get("y", p.get("y1", p.get("top", 0)))) for p in quad]
            if xs and ys:
                return [min(xs), min(ys), max(xs), max(ys)]
        if len(quad) >= 4 and all(isinstance(v, (int, float)) for v in quad):
            if len(quad) == 4:
                return [float(v) for v in quad]
            xs = [float(quad[i]) for i in range(0, len(quad), 2)]
            ys = [float(quad[i]) for i in range(1, len(quad), 2)]
            return [min(xs), min(ys), max(xs), max(ys)]

    return None


def _word_text(w: dict[str, Any]) -> str:
    for k in ["text", "word", "value"]:
        if k in w and w[k] is not None:
            return str(w[k]).strip()
    return ""


def _word_bbox(w: dict[str, Any]) -> list[float] | None:
    return _bbox_from_quad(w.get("quad") or w.get("bbox") or w.get("box") or w.get("bounding_box"))


def _valid_line_text_and_bbox(line: dict[str, Any]) -> tuple[str, list[float] | None]:
    words = _try_json(line.get("words", []))
    if not isinstance(words, list):
        return "", None
    texts: list[str] = []
    boxes: list[list[float] | None] = []
    for w in words:
        if not isinstance(w, dict):
            continue
        t = _word_text(w)
        if t:
            texts.append(t)
        boxes.append(_word_bbox(w))
    return " ".join(texts).strip(), bbox_union(boxes)


def _build_valid_line_index(ground_truth: dict[str, Any]) -> tuple[dict[tuple[str, int, int], FieldValue], dict[str, Any]]:
    """Index CORD lines by (category, group_id, sub_group_id).

    In HF CORD-v2, semantics are in gt_parse, while boxes are normally in valid_line.
    The important alignment key is category + group_id + sub_group_id, e.g.
    ('menu.nm', 3, 0) and ('menu.price', 3, 0) are the name and price for the same row.
    """
    index: dict[tuple[str, int, int], FieldValue] = {}
    debug = {"labels": {}, "num_rows": 0, "num_lines_with_text": 0}
    valid_line = _try_json(ground_truth.get("valid_line") or ground_truth.get("valid_lines") or [])
    if not isinstance(valid_line, list):
        return index, debug

    for row_i, line in enumerate(valid_line):
        if not isinstance(line, dict):
            continue
        debug["num_rows"] += 1
        category = line.get("category") or line.get("label") or line.get("tag")
        if not category:
            # Old variants sometimes put labels on words. This branch keeps partial compatibility.
            words = _try_json(line.get("words", []))
            if isinstance(words, list):
                by_label: dict[str, list[dict[str, Any]]] = {}
                for w in words:
                    if not isinstance(w, dict):
                        continue
                    label = w.get("label") or w.get("tag") or w.get("category")
                    if label and label not in {"O", "other", "ignore"} and _word_text(w):
                        by_label.setdefault(str(label), []).append(w)
                for label, ws in by_label.items():
                    texts = [_word_text(w) for w in ws if _word_text(w)]
                    boxes = [_word_bbox(w) for w in ws]
                    if texts:
                        gid = int(ws[0].get("group_id", line.get("group_id", row_i)) or row_i)
                        sgid = int(ws[0].get("sub_group_id", line.get("sub_group_id", 0)) or 0)
                        index[(label, gid, sgid)] = FieldValue(value=" ".join(texts), bbox=bbox_union(boxes), source={"source": "valid_line.word_labels"})
                        debug["labels"][label] = debug["labels"].get(label, 0) + 1
            continue

        try:
            gid = int(line.get("group_id", row_i) if line.get("group_id", None) is not None else row_i)
        except Exception:
            gid = row_i
        try:
            sgid = int(line.get("sub_group_id", 0) if line.get("sub_group_id", None) is not None else 0)
        except Exception:
            sgid = 0

        text, bbox = _valid_line_text_and_bbox(line)
        if not text:
            continue
        fv = FieldValue(value=text, bbox=bbox, source={"source": "valid_line", "category": str(category), "group_id": gid, "sub_group_id": sgid})
        index[(str(category), gid, sgid)] = fv
        debug["labels"][str(category)] = debug["labels"].get(str(category), 0) + 1
        debug["num_lines_with_text"] += 1

    return index, debug


def _extract_fields_from_valid_line(index: dict[tuple[str, int, int], FieldValue]) -> dict[str, FieldValue]:
    fields: dict[str, FieldValue] = {}
    label_map = {
        "total.total_price": "total",
        "total.cashprice": "cash",
        "total.creditcardprice": "card",
        "total.changeprice": "change",
        "total.menuqty_cnt": "item_count",
        "sub_total.subtotal_price": "subtotal",
        "sub_total.tax_price": "tax",
        "sub_total.service_price": "service_charge",
        "sub_total.discount_price": "discount",
        "sub_total.othersvc_price": "other_charge",
        "sub_total.subtotal_count": "subtotal_count",
    }
    for (cat, _gid, _sgid), fv in index.items():
        if cat in label_map:
            fields.setdefault(label_map[cat], fv)
    return fields


def _extract_menu_from_valid_line(index: dict[tuple[str, int, int], FieldValue]) -> list[dict[str, FieldValue]]:
    menu_map = {
        "menu.nm": "description",
        "menu.sub_nm": "description",
        "menu.cnt": "quantity",
        "menu.num": "quantity",
        "menu.sub_cnt": "quantity",
        "menu.unitprice": "unit_price",
        # In CORD, menu.price is row amount / line total, not the unit price.
        "menu.price": "line_total",
        "menu.sub_price": "line_total",
        "menu.itemsubtotal": "line_total",
        "menu.discountprice": "discount",
        "menu.vatyn": "tax_flag",
    }
    group_ids = sorted({gid for (cat, gid, _sgid) in index if cat.startswith("menu.")})
    rows: list[dict[str, FieldValue]] = []
    for gid in group_ids:
        row: dict[str, FieldValue] = {}
        # collect all subgroups for same group_id as one menu row
        for (cat, g, _sgid), fv in index.items():
            if g != gid or cat not in menu_map:
                continue
            key = menu_map[cat]
            if key == "description" and key in row:
                old = row[key]
                row[key] = FieldValue(
                    value=(old.value + " " + fv.value).strip(),
                    bbox=bbox_union([old.bbox, fv.bbox]),
                    source={"source": "valid_line.concat_description", "group_id": gid},
                )
            else:
                row.setdefault(key, fv)
        if row and ("description" in row or "line_total" in row or "unit_price" in row):
            rows.append(row)
    return rows


def _as_field(value: Any, source: str, bbox: list[float] | None = None) -> FieldValue | None:
    if value is None or isinstance(value, (dict, list)):
        return None
    txt = str(value).strip()
    if not txt:
        return None
    return FieldValue(value=txt, bbox=bbox, source={"source": source})


def _extract_from_gt_parse(gt_parse: Any) -> tuple[dict[str, FieldValue], list[dict[str, FieldValue]], dict[str, Any]]:
    gt_parse = _try_json(gt_parse)
    fields: dict[str, FieldValue] = {}
    line_items: list[dict[str, FieldValue]] = []
    debug = {"source": "gt_parse", "gt_keys": [], "menu_rows": 0}
    if not isinstance(gt_parse, dict):
        return fields, line_items, debug
    debug["gt_keys"] = list(gt_parse.keys())

    total = gt_parse.get("total") or {}
    sub_total = gt_parse.get("sub_total") or gt_parse.get("subtotal") or {}

    if isinstance(total, dict):
        for src_key, canonical in [
            ("total_price", "total"),
            ("cashprice", "cash"),
            ("creditcardprice", "card"),
            ("changeprice", "change"),
            ("menuqty_cnt", "item_count"),
        ]:
            fv = _as_field(total.get(src_key), f"gt_parse.total.{src_key}")
            if fv:
                fields.setdefault(canonical, fv)

    if isinstance(sub_total, dict):
        for src_key, canonical in [
            ("subtotal_price", "subtotal"),
            ("tax_price", "tax"),
            ("service_price", "service_charge"),
            ("discount_price", "discount"),
            ("othersvc_price", "other_charge"),
        ]:
            fv = _as_field(sub_total.get(src_key), f"gt_parse.sub_total.{src_key}")
            if fv:
                fields.setdefault(canonical, fv)

    menu = gt_parse.get("menu") or gt_parse.get("items") or gt_parse.get("line_items") or []
    if isinstance(menu, dict):
        menu = [menu]
    if isinstance(menu, list):
        for i, item in enumerate(menu):
            if not isinstance(item, dict):
                continue
            row: dict[str, FieldValue] = {}
            for src_key, canonical in [
                ("nm", "description"),
                ("sub_nm", "description"),
                ("cnt", "quantity"),
                ("num", "quantity"),
                ("sub_cnt", "quantity"),
                ("unitprice", "unit_price"),
                ("price", "line_total"),
                ("sub_price", "line_total"),
                ("itemsubtotal", "line_total"),
                ("discountprice", "discount"),
            ]:
                fv = _as_field(item.get(src_key), f"gt_parse.menu[{i}].{src_key}")
                if not fv:
                    continue
                if canonical == "description" and canonical in row:
                    old = row[canonical]
                    row[canonical] = FieldValue(value=(old.value + " " + fv.value).strip(), bbox=None, source={"source": "gt_parse.concat_description"})
                else:
                    row.setdefault(canonical, fv)
            if row and ("description" in row or "line_total" in row):
                line_items.append(row)
    debug["menu_rows"] = len(line_items)
    return fields, line_items, debug


def _merge_missing(primary: dict[str, FieldValue], fallback: dict[str, FieldValue]) -> dict[str, FieldValue]:
    out = dict(primary)
    for k, v in fallback.items():
        out.setdefault(k, v)
    return out


def _merge_line_items(primary: list[dict[str, FieldValue]], fallback: list[dict[str, FieldValue]]) -> list[dict[str, FieldValue]]:
    # If valid_line recovered rows, keep them because they have boxes.
    if primary:
        return primary
    return fallback


def _get_image(example: dict[str, Any]) -> Image.Image | None:
    for key in ["image", "img", "pixel_values"]:
        if key in example and isinstance(example[key], Image.Image):
            return example[key].convert("RGB")
    for key in ["image_path", "file_name", "filename"]:
        if key in example and example[key]:
            p = Path(str(example[key]))
            if p.exists():
                return Image.open(p).convert("RGB")
    return None


def _parse_ground_truth(example: dict[str, Any]) -> dict[str, Any]:
    for key in ["ground_truth", "gt", "annotation", "annotations"]:
        if key in example:
            v = _try_json(example[key])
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
    """Download CORD-v2 from HuggingFace and write normalized JSONL.

    Returns the path to data/normalized/cord_<split>.jsonl.
    """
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
    no_fields = 0
    no_line_items = 0
    no_valid_line = 0
    agg_labels: dict[str, int] = {}

    for i, ex in enumerate(tqdm(ds, desc="normalize-cord")):
        img = _get_image(ex)
        if img is None:
            vlog(f"[CORD:SKIP] index={i}: no image", verbose)
            continue

        gt = _parse_ground_truth(ex)
        if not gt.get("valid_line"):
            no_valid_line += 1

        index, valid_debug = _build_valid_line_index(gt)
        fields_valid = _extract_fields_from_valid_line(index)
        items_valid = _extract_menu_from_valid_line(index)

        fields_gt, items_gt, gt_debug = _extract_from_gt_parse(gt.get("gt_parse"))
        fields = _merge_missing(fields_valid, fields_gt)
        line_items = _merge_line_items(items_valid, items_gt)

        for k, v in valid_debug.get("labels", {}).items():
            agg_labels[k] = agg_labels.get(k, 0) + v
        if not fields:
            no_fields += 1
        if not line_items:
            no_line_items += 1

        doc_id = f"cord_{split}_{i:06d}"
        image_path = img_dir / f"{doc_id}.png"
        img.save(image_path)
        width, height = img.size

        doc = NormalizedDocument(
            doc_id=doc_id,
            split=split,
            image_path=str(image_path),
            width=width,
            height=height,
            fields=fields,
            line_items=line_items,
            raw={
                "debug": {
                    "valid_line": valid_debug,
                    "gt_parse": gt_debug,
                    "fields_from_valid_line": list(fields_valid.keys()),
                    "items_from_valid_line": len(items_valid),
                    "fields_from_gt_parse": list(fields_gt.keys()),
                    "items_from_gt_parse": len(items_gt),
                },
                "hf_keys": list(ex.keys()),
                "gt_keys": list(gt.keys()) if isinstance(gt, dict) else [],
            },
        )
        docs.append(doc.model_dump())

        if verbose and i < 10:
            bbox_fields = sum(1 for v in fields.values() if v.bbox)
            bbox_li = sum(1 for row in line_items for v in row.values() if v.bbox)
            print(
                f"[CORD] {doc_id}: fields={list(fields.keys())} line_items={len(line_items)} "
                f"bbox_fields={bbox_fields} bbox_line_items={bbox_li}",
                flush=True,
            )

    out_path = norm_dir / f"cord_{split}.jsonl"
    write_jsonl(out_path, docs)
    vlog(f"[CORD:DONE] wrote {len(docs)} docs -> {out_path}", verbose)
    vlog(f"[CORD:STATS] no_valid_line={no_valid_line} no_fields={no_fields} no_line_items={no_line_items}", verbose)
    if verbose:
        top = sorted(agg_labels.items(), key=lambda kv: kv[1], reverse=True)[:30]
        vlog(f"[CORD:LABELS:TOP30] {top}", True)
    return out_path
