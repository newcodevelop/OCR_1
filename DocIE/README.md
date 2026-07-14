# CORD Fraud Bench Builder

This project downloads **CORD-v2** from HuggingFace, normalizes receipt annotations, creates visually tampered PNG images with programmatically known fraud/anomaly labels, and generates QnA tasks.

The intended use is to test whether VLMs can detect subtle single-invoice/receipt fraud rather than merely extract fields.

## What it creates

For each selected CORD receipt, the pipeline can create fraud variants such as:

- `line_total_mismatch`: edits one line-item amount while keeping quantity and unit price unchanged.
- `subtotal_mismatch`: edits subtotal so it no longer matches line-item totals.
- `total_mismatch`: edits final total so it no longer matches subtotal + tax/service.
- `tax_mismatch`: edits tax amount while leaving taxable value/subtotal unchanged.
- `duplicate_line_item`: inserts a visually plausible duplicate row.
- `currency_inconsistency`: changes one amount to a different currency marker where possible.
- `missing_total_field`: hides the total value.
- `unexplained_extra_charge`: inserts an extra fee row and optionally changes total.
- `clean`: leaves image unchanged and asks a fraud-checking question with negative gold.

The image edits are made by reconstructing the target OCR region with configurable inpainting and then redrawing the replacement text with nearby font/color estimation. All edited regions, gold labels, and metadata are saved for benchmark auditing. These images are intended only for controlled research evaluation, and you should manually inspect a sample before treating it as final benchmark data.

## Install

```bash
cd cord_fraud_bench
python -m venv .venv
source .venv/bin/activate
pip install -e .
```


## Inpainting backends

The old Gaussian-blur patching path has been replaced by configurable region inpainting. The default `auto` mode tries the optional learned Simple-Lama backend if it is installed locally, then falls back to OpenCV inpainting. You can select a backend explicitly:

```bash
python -m cord_fraud_bench.cli build \
  --out-dir data \
  --split validation \
  --max-docs 50 \
  --variants-per-doc 2 \
  --inpaint-backend opencv \
  --verbose
```

For the optional learned backend:

```bash
pip install -e ".[inpainting]"
python -m cord_fraud_bench.cli build \
  --out-dir data \
  --split validation \
  --max-docs 50 \
  --variants-per-doc 2 \
  --inpaint-backend simple_lama \
  --verbose
```

Useful knobs:

- `--inpaint-mask-pad`: expands the OCR box mask so old strokes are fully removed.
- `--inpaint-cv2-radius`: controls the OpenCV inpainting radius.
- `--inpaint-feather-radius`: softens the boundary when pasting the reconstructed region.

Every variant records the requested inpainting configuration in `metadata` so the benchmark remains auditable.

## Optional: Ollama/Qwen setup

```bash
ollama serve
ollama pull qwen2.5:7b-instruct
```

## End-to-end quick run

```bash
python -m cord_fraud_bench.cli build \
  --out-dir data \
  --split validation \
  --max-docs 50 \
  --variants-per-doc 2 \
  --use-llm \
  --llm-model qwen2.5:7b-instruct \
  --verbose
```

Outputs:

```text
data/
├── raw_cord_cache/                  # HuggingFace cache/save dir
├── normalized/cord_validation.jsonl # normalized original docs
├── tampered_images/*.png            # visually edited images
├── tasks/split_A_template.jsonl     # deterministic template Qs
├── tasks/split_B_llm_paraphrase.jsonl
├── tasks/split_C_llm_fraud_reasoning.jsonl
└── tasks/all_tasks.jsonl
```

## Run without LLM

```bash
python -m cord_fraud_bench.cli build --out-dir data --split validation --max-docs 50 --variants-per-doc 2 --verbose
```

Split B/C will use deterministic fallback wording.

## Inspect examples

```bash
python -m cord_fraud_bench.cli inspect --tasks data/tasks/split_C_llm_fraud_reasoning.jsonl --n 5
```

## Important methodology

The LLM is **not used to produce gold labels**.

- Visual changes are made by deterministic programs.
- Gold answers are computed from the original annotation + exact injected fraud metadata.
- The LLM is only used to phrase natural questions given the known fraud operation.

This gives you controlled labels while still producing more natural QnA prompts.
