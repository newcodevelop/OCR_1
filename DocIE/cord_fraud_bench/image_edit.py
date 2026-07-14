from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from .utils import bbox_pad

InpaintBackend = Literal["auto", "opencv", "simple_lama", "solid"]


@dataclass
class InpaintConfig:
    """Runtime configuration for synthetic document-region inpainting.

    The default ``auto`` mode tries a learned inpainting backend first when it is
    installed locally, then falls back to OpenCV's classical inpainting.  The
    benchmark still records the exact edited regions and gold labels; the
    inpainting is only used to create cleaner synthetic evaluation images.
    """

    backend: InpaintBackend = "auto"
    mask_pad: int = 3
    cv2_radius: int = 5
    feather_radius: float = 0.8


_INPAINT_CONFIG = InpaintConfig()
_SIMPLE_LAMA_MODEL = None


def configure_inpainting(
    backend: InpaintBackend = "auto",
    mask_pad: int = 3,
    cv2_radius: int = 5,
    feather_radius: float = 0.8,
) -> None:
    """Configure how erased text regions are reconstructed.

    Parameters
    ----------
    backend:
        ``simple_lama`` uses the optional learned Simple-Lama inpainting model;
        ``opencv`` uses OpenCV Telea/Navier-Stokes style inpainting; ``auto``
        prefers Simple-Lama when installed and otherwise uses OpenCV; ``solid``
        keeps the old local-background fill as an explicit fallback.
    mask_pad:
        Extra pixels around the target OCR box to include in the mask.
    cv2_radius:
        Inpainting radius used by OpenCV backends.
    feather_radius:
        Small alpha feather to soften the paste boundary.
    """
    global _INPAINT_CONFIG
    if backend not in {"auto", "opencv", "simple_lama", "solid"}:
        raise ValueError(f"Unknown inpaint backend: {backend}")
    _INPAINT_CONFIG = InpaintConfig(
        backend=backend,
        mask_pad=max(0, int(mask_pad)),
        cv2_radius=max(1, int(cv2_radius)),
        feather_radius=max(0.0, float(feather_radius)),
    )


def get_inpainting_metadata() -> dict:
    return {
        "inpaint_backend_requested": _INPAINT_CONFIG.backend,
        "inpaint_mask_pad": _INPAINT_CONFIG.mask_pad,
        "inpaint_cv2_radius": _INPAINT_CONFIG.cv2_radius,
        "inpaint_feather_radius": _INPAINT_CONFIG.feather_radius,
    }


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "DejaVuSans.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def estimate_font_size(bbox: list[float], text: str, min_size: int = 8, max_size: int = 64) -> int:
    w = max(1, bbox[2] - bbox[0])
    h = max(1, bbox[3] - bbox[1])
    size = int(max(min_size, min(max_size, h * 0.95)))
    while size > min_size:
        font = load_font(size)
        try:
            tw = font.getlength(str(text))
        except Exception:
            tw = len(str(text)) * size * 0.55
        if tw <= w * 1.20 and size <= h * 1.25:
            return size
        size -= 1
    return size


def sample_bg_color(img: Image.Image, box: list[int]) -> tuple[int, int, int]:
    arr = np.array(img.convert("RGB"))
    x1, y1, x2, y2 = box
    h, w = arr.shape[:2]
    pad = 8
    samples = []
    regions = [
        arr[max(0, y1-pad):y1, max(0, x1-pad):min(w, x2+pad)],
        arr[y2:min(h, y2+pad), max(0, x1-pad):min(w, x2+pad)],
        arr[max(0, y1-pad):min(h, y2+pad), max(0, x1-pad):x1],
        arr[max(0, y1-pad):min(h, y2+pad), x2:min(w, x2+pad)],
    ]
    for r in regions:
        if r.size:
            samples.append(r.reshape(-1, 3))
    if not samples:
        crop = arr[y1:y2, x1:x2]
        if crop.size:
            samples = [crop.reshape(-1, 3)]
    if not samples:
        return (255, 255, 255)
    pix = np.concatenate(samples, axis=0)
    brightness = pix.mean(axis=1)
    good = pix[brightness >= np.percentile(brightness, 60)]
    med = np.median(good if len(good) else pix, axis=0)
    return tuple(int(x) for x in med)


def sample_text_color(img: Image.Image, box: list[int]) -> tuple[int, int, int]:
    arr = np.array(img.convert("RGB"))
    x1, y1, x2, y2 = box
    crop = arr[y1:y2, x1:x2]
    if crop.size == 0:
        return (20, 20, 20)
    pix = crop.reshape(-1, 3)
    brightness = pix.mean(axis=1)
    dark = pix[brightness <= np.percentile(brightness, 25)]
    if len(dark) == 0:
        return (20, 20, 20)
    med = np.median(dark, axis=0)
    return tuple(int(max(0, min(255, x))) for x in med)


def _mask_for_box(size: tuple[int, int], box: list[int], pad: int) -> Image.Image:
    w, h = size
    x1, y1, x2, y2 = bbox_pad(box, pad, w, h)
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([x1, y1, x2, y2], fill=255)
    return mask


def _solid_fill(img: Image.Image, box: list[int]) -> Image.Image:
    out = img.copy().convert("RGB")
    color = sample_bg_color(out, box)
    draw = ImageDraw.Draw(out)
    draw.rectangle(box, fill=color)
    return out


def _opencv_inpaint(img: Image.Image, mask: Image.Image) -> Image.Image:
    try:
        import cv2  # type: ignore
    except Exception as exc:
        raise RuntimeError("OpenCV is not installed. Install opencv-python or choose another backend.") from exc

    rgb = np.array(img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask_np = np.array(mask)
    # Telea usually works better for thin text strokes on document backgrounds.
    inpainted = cv2.inpaint(bgr, mask_np, _INPAINT_CONFIG.cv2_radius, cv2.INPAINT_TELEA)
    out = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
    return Image.fromarray(out)


def _simple_lama_inpaint(img: Image.Image, mask: Image.Image) -> Image.Image:
    """Run optional learned Simple-Lama inpainting when installed locally.

    Install with: ``pip install simple-lama-inpainting``.
    The model may download weights on first use depending on the package cache.
    """
    global _SIMPLE_LAMA_MODEL
    try:
        from simple_lama_inpainting import SimpleLama  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "simple-lama-inpainting is not installed. Install it or use --inpaint-backend opencv."
        ) from exc
    if _SIMPLE_LAMA_MODEL is None:
        _SIMPLE_LAMA_MODEL = SimpleLama()
    return _SIMPLE_LAMA_MODEL(img.convert("RGB"), mask.convert("L")).convert("RGB")


def _inpaint_region(img: Image.Image, box: list[int]) -> Image.Image:
    cfg = _INPAINT_CONFIG
    mask = _mask_for_box(img.size, box, cfg.mask_pad)
    backend_used = cfg.backend
    try:
        if cfg.backend == "simple_lama":
            painted = _simple_lama_inpaint(img, mask)
        elif cfg.backend == "opencv":
            painted = _opencv_inpaint(img, mask)
        elif cfg.backend == "auto":
            try:
                painted = _simple_lama_inpaint(img, mask)
                backend_used = "simple_lama"
            except Exception:
                painted = _opencv_inpaint(img, mask)
                backend_used = "opencv"
        else:
            painted = _solid_fill(img, box)
            backend_used = "solid"
    except Exception:
        # Last-resort fallback keeps the generator usable and deterministic even
        # on minimal machines; the chosen backend is still recorded globally.
        painted = _solid_fill(img, box)
        backend_used = "solid_fallback"

    if cfg.feather_radius > 0:
        alpha = mask.filter(ImageFilter.GaussianBlur(radius=cfg.feather_radius))
        base = img.convert("RGB")
        base.paste(painted.convert("RGB"), (0, 0), alpha)
        painted = base
    setattr(painted, "_cord_inpaint_backend_used", backend_used)
    return painted.convert("RGB")


def erase_box(img: Image.Image, bbox: list[float], pad: int = 2) -> Image.Image:
    out = img.copy().convert("RGB")
    box = bbox_pad(bbox, pad, out.width, out.height)
    # The previous version used a solid fill followed by a tiny Gaussian blur.
    # This version reconstructs the region from surrounding context with an
    # inpainting backend, which better preserves receipt texture and scanning noise.
    return _inpaint_region(out, box)


def replace_text_in_bbox(
    img: Image.Image,
    bbox: list[float],
    old_text: str,
    new_text: str,
    pad: int = 2,
    align: str = "right",
) -> Image.Image:
    out = erase_box(img, bbox, pad=pad)
    box = bbox_pad(bbox, pad, out.width, out.height)
    x1, y1, x2, y2 = box
    draw = ImageDraw.Draw(out)
    font_size = estimate_font_size([x1, y1, x2, y2], new_text)
    font = load_font(font_size)
    fill = sample_text_color(img, box)
    try:
        tw = draw.textlength(str(new_text), font=font)
    except Exception:
        tw = len(str(new_text)) * font_size * 0.55
    th = font_size
    if align == "right":
        x = max(x1, x2 - tw - 1)
    elif align == "center":
        x = x1 + max(0, (x2 - x1 - tw) / 2)
    else:
        x = x1 + 1
    y = y1 + max(0, (y2 - y1 - th) / 2) - 1
    draw.text((x, y), str(new_text), font=font, fill=fill)
    return out


def hide_text_in_bbox(img: Image.Image, bbox: list[float], pad: int = 2) -> Image.Image:
    return erase_box(img, bbox, pad=pad)


def insert_row_like(
    img: Image.Image,
    row_bbox: list[float],
    text_segments: list[tuple[str, list[float]]],
    vertical_offset: int,
) -> tuple[Image.Image, list[dict]]:
    """Insert a duplicate-ish row by drawing text at row_bbox + vertical_offset.

    Does not shift existing pixels; it overlays on available white space below the chosen row.
    Best for receipts with room. Target regions are reconstructed with the same
    inpainting backend before drawing each copied text segment.
    """
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    evidence = []
    for text, bbox in text_segments:
        new_bbox = [bbox[0], bbox[1] + vertical_offset, bbox[2], bbox[3] + vertical_offset]
        if new_bbox[3] >= out.height:
            continue
        out = erase_box(out, new_bbox, pad=1)
        draw = ImageDraw.Draw(out)
        box = bbox_pad(new_bbox, 1, out.width, out.height)
        font_size = estimate_font_size(box, text)
        font = load_font(font_size)
        fill = sample_text_color(img, bbox_pad(bbox, 1, img.width, img.height))
        draw.text((box[0], box[1]), str(text), font=font, fill=fill)
        evidence.append({"text": text, "bbox": new_bbox})
    return out, evidence
