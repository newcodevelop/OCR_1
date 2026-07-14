from __future__ import annotations

import argparse
from pathlib import Path

from .cord_loader import download_and_normalize_cord
from .fraud_generator import generate_fraud_variants, DEFAULT_FRAUD_TYPES
from .task_generation import build_tasks
from .utils import read_jsonl


def cmd_download(args):
    download_and_normalize_cord(
        out_dir=args.out_dir,
        split=args.split,
        max_docs=args.max_docs,
        dataset_name=args.dataset_name,
        verbose=args.verbose,
    )


def cmd_fraud(args):
    fraud_types = args.fraud_types or DEFAULT_FRAUD_TYPES
    generate_fraud_variants(
        normalized_path=args.normalized,
        out_dir=args.out_dir,
        variants_per_doc=args.variants_per_doc,
        fraud_types=fraud_types,
        seed=args.seed,
        verbose=args.verbose,
        inpaint_backend=args.inpaint_backend,
        inpaint_mask_pad=args.inpaint_mask_pad,
        inpaint_cv2_radius=args.inpaint_cv2_radius,
        inpaint_feather_radius=args.inpaint_feather_radius,
    )


def cmd_tasks(args):
    build_tasks(
        variants_path=args.variants,
        out_dir=args.out_dir,
        use_llm=args.use_llm,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        llm_timeout=args.llm_timeout,
        verbose=args.verbose,
    )


def cmd_build(args):
    norm = download_and_normalize_cord(
        out_dir=args.out_dir,
        split=args.split,
        max_docs=args.max_docs,
        dataset_name=args.dataset_name,
        verbose=args.verbose,
    )
    variants = generate_fraud_variants(
        normalized_path=norm,
        out_dir=args.out_dir,
        variants_per_doc=args.variants_per_doc,
        fraud_types=args.fraud_types or DEFAULT_FRAUD_TYPES,
        seed=args.seed,
        verbose=args.verbose,
        inpaint_backend=args.inpaint_backend,
        inpaint_mask_pad=args.inpaint_mask_pad,
        inpaint_cv2_radius=args.inpaint_cv2_radius,
        inpaint_feather_radius=args.inpaint_feather_radius,
    )
    build_tasks(
        variants_path=variants,
        out_dir=Path(args.out_dir) / "tasks",
        use_llm=args.use_llm,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        llm_timeout=args.llm_timeout,
        verbose=args.verbose,
    )


def cmd_inspect(args):
    rows = read_jsonl(args.tasks)
    for i, r in enumerate(rows[:args.n]):
        print("\n---")
        print("task_id:", r.get("task_id"))
        print("image:", r.get("image_path"))
        print("fraud_type:", r.get("fraud_type"))
        print("question:", r.get("question"))
        print("answer:", r.get("answer"))


def main():
    p = argparse.ArgumentParser("cord-fraud-bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    common_llm = argparse.ArgumentParser(add_help=False)
    common_llm.add_argument("--use-llm", action="store_true")
    common_llm.add_argument("--llm-model", default="qwen2.5:7b-instruct")
    common_llm.add_argument("--llm-base-url", default="http://localhost:11434")
    common_llm.add_argument("--llm-timeout", type=int, default=180)

    d = sub.add_parser("download")
    d.add_argument("--out-dir", default="data")
    d.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    d.add_argument("--max-docs", type=int, default=None)
    d.add_argument("--dataset-name", default="naver-clova-ix/cord-v2")
    d.add_argument("--verbose", action="store_true")
    d.set_defaults(func=cmd_download)

    f = sub.add_parser("fraud")
    f.add_argument("--normalized", required=True)
    f.add_argument("--out-dir", default="data")
    f.add_argument("--variants-per-doc", type=int, default=2)
    f.add_argument("--fraud-types", nargs="*", default=None)
    f.add_argument("--seed", type=int, default=42)
    f.add_argument("--inpaint-backend", choices=["auto", "simple_lama", "opencv", "solid"], default="auto", help="Backend used to reconstruct erased OCR regions before redrawing text.")
    f.add_argument("--inpaint-mask-pad", type=int, default=3, help="Extra pixels around OCR box included in the inpainting mask.")
    f.add_argument("--inpaint-cv2-radius", type=int, default=5, help="OpenCV inpainting radius when using the opencv fallback/backend.")
    f.add_argument("--inpaint-feather-radius", type=float, default=0.8, help="Alpha feather radius used when pasting inpainted regions.")
    f.add_argument("--verbose", action="store_true")
    f.set_defaults(func=cmd_fraud)

    t = sub.add_parser("tasks", parents=[common_llm])
    t.add_argument("--variants", required=True)
    t.add_argument("--out-dir", default="data/tasks")
    t.add_argument("--verbose", action="store_true")
    t.set_defaults(func=cmd_tasks)

    b = sub.add_parser("build", parents=[common_llm])
    b.add_argument("--out-dir", default="data")
    b.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    b.add_argument("--max-docs", type=int, default=50)
    b.add_argument("--dataset-name", default="naver-clova-ix/cord-v2")
    b.add_argument("--variants-per-doc", type=int, default=2)
    b.add_argument("--fraud-types", nargs="*", default=None)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--inpaint-backend", choices=["auto", "simple_lama", "opencv", "solid"], default="auto", help="Backend used to reconstruct erased OCR regions before redrawing text.")
    b.add_argument("--inpaint-mask-pad", type=int, default=3, help="Extra pixels around OCR box included in the inpainting mask.")
    b.add_argument("--inpaint-cv2-radius", type=int, default=5, help="OpenCV inpainting radius when using the opencv fallback/backend.")
    b.add_argument("--inpaint-feather-radius", type=float, default=0.8, help="Alpha feather radius used when pasting inpainted regions.")
    b.add_argument("--verbose", action="store_true")
    b.set_defaults(func=cmd_build)

    ins = sub.add_parser("inspect")
    ins.add_argument("--tasks", required=True)
    ins.add_argument("--n", type=int, default=5)
    ins.set_defaults(func=cmd_inspect)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
