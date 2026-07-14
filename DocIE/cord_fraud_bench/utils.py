from __future__ import annotations

import json, os, re
from pathlib import Path
from typing import Any, Iterable, Optional


def vlog(msg: str, verbose: bool = False) -> None:
    if verbose:
        print(msg, flush=True)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def safe_name(x: str) -> str:
    x = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(x))
    return x.strip("_")[:160]


def parse_money(x: Any) -> Optional[float]:
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    s = re.sub(r"[^0-9,.-]", "", s)
    if not s or s in {".", ",", "-"}:
        return None
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s:
        # Treat trailing comma decimals as decimal separator, otherwise thousands.
        if re.search(r",\d{1,2}$", s):
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    try:
        return float(s)
    except Exception:
        return None


def format_like(original: str, value: float) -> str:
    original = str(original)
    prefix = ""
    m = re.match(r"^([^0-9-]*)", original)
    if m:
        prefix = m.group(1)
    decimals = 2
    dm = re.search(r"[.,](\d+)$", re.sub(r"[^0-9.,]", "", original))
    if dm:
        decimals = min(max(len(dm.group(1)), 0), 3)
    return f"{prefix}{value:.{decimals}f}"


def bbox_union(boxes: list[list[float] | None]) -> list[float] | None:
    good = [b for b in boxes if b]
    if not good:
        return None
    return [min(b[0] for b in good), min(b[1] for b in good), max(b[2] for b in good), max(b[3] for b in good)]


def bbox_pad(b: list[float], pad: int, width: int, height: int) -> list[int]:
    return [
        max(0, int(b[0]) - pad),
        max(0, int(b[1]) - pad),
        min(width, int(b[2]) + pad),
        min(height, int(b[3]) + pad),
    ]


def normalize_item_name(s: str) -> str:
    return " ".join(str(s).lower().strip().split())
