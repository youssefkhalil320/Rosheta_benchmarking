#!/usr/bin/env python3
"""Extract prescription medications from images with local Hugging Face models."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import predict_medications_openrouter as shared

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback for minimal environments
    tqdm = None

HF_PROMPT = shared.PROMPT + """

For this local Hugging Face run, you must return exactly one JSON object with
this top-level shape:
{
  "medications": [
    {
      "medication_name": string or null,
      "dose": string or null,
      "dosage_instructions": string or null,
      "route_of_administration": string or null,
      "dosage_form": string or null,
      "frequency": string or null,
      "duration": string or null,
      "special_instructions": string or null
    }
  ]
}

Do not return a bare array. Do not use markdown. Do not add explanations.
If no medication is visible, return {"medications": []}.
"""


class PredictionFormatError(RuntimeError):
    def __init__(self, message: str, raw_text: str, parsed: Any | None = None) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.parsed = parsed


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    root = script_dir.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="Hugging Face model ID")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=root / "HF_CACHE")
    parser.add_argument("--env-file", type=Path, default=root / ".env")
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--min-pixels", type=int, default=0)
    parser.add_argument("--max-pixels", type=int, default=768 * 768)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--attn-implementation", default="")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--profile", action="store_true", help="print per-image timing")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def configure_hf_cache(cache_dir: Path) -> None:
    cache = cache_dir.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_HUB_CACHE", str(cache / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache / "transformers"))


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_model(model_id: str, args: argparse.Namespace, token: str | None) -> tuple[Any, Any]:
    import torch

    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Missing transformers in ar_pres_eval. Install dependencies with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    try:
        from transformers import AutoModelForImageTextToText as AutoVisionModel
    except ImportError:
        try:
            from transformers import AutoModelForVision2Seq as AutoVisionModel
        except ImportError as exc:
            raise RuntimeError(
                "Install or upgrade transformers in ar_pres_eval; this HF predictor "
                "needs AutoModelForImageTextToText or AutoModelForVision2Seq."
            ) from exc

    if args.device_map == "auto" and torch.cuda.is_available():
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            print(
                "GPU memory before load: "
                f"{free_bytes / 1024**3:.2f} GB free / {total_bytes / 1024**3:.2f} GB total"
            )
        except RuntimeError:
            pass

    kwargs: dict[str, Any] = {
        "cache_dir": str(args.cache_dir.expanduser().resolve()),
        "device_map": args.device_map,
        "torch_dtype": args.torch_dtype,
        "token": token,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.attn_implementation:
        kwargs["attn_implementation"] = args.attn_implementation

    processor_kwargs: dict[str, Any] = {
        "cache_dir": str(args.cache_dir.expanduser().resolve()),
        "token": token,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.min_pixels > 0:
        processor_kwargs["min_pixels"] = args.min_pixels
    if args.max_pixels > 0:
        processor_kwargs["max_pixels"] = args.max_pixels
    processor = AutoProcessor.from_pretrained(model_id, **processor_kwargs)
    model = AutoVisionModel.from_pretrained(model_id, **kwargs)
    model.eval()
    hf_device_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_device_map, dict):
        placements: dict[str, int] = {}
        for device in hf_device_map.values():
            placements[str(device)] = placements.get(str(device), 0) + 1
        print(f"Model device map placements: {placements}")
        if any(str(device) in {"cpu", "disk"} for device in hf_device_map.values()):
            warnings.warn(
                "Model is split onto CPU/disk. Generation will be very slow; use a "
                "smaller or quantized model, free VRAM, or use multiple/larger GPUs.",
                RuntimeWarning,
            )
    return processor, model


def model_device(model: Any) -> Any:
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def first_json_value(text: str) -> Any:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    decoder = json.JSONDecoder()
    for start, character in enumerate(cleaned):
        if character not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            continue
        return value
    raise PredictionFormatError(f"Model returned no JSON value: {text[:500]}", text)


def coerce_medication(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if not any(field in value for field in shared.FIELDS):
        return None
    medication: dict[str, Any] = {}
    for field in shared.FIELDS:
        raw = value.get(field)
        medication[field] = raw if isinstance(raw, str) or raw is None else str(raw)
    return medication


def coerce_prediction(value: Any, raw_text: str) -> dict[str, Any]:
    if isinstance(value, dict) and isinstance(value.get("medications"), list):
        medications = value["medications"]
    elif isinstance(value, list):
        medications = value
    elif isinstance(value, dict):
        medications = None
        for key in ("medication", "medicine", "medicines", "drugs", "prescriptions"):
            if isinstance(value.get(key), list):
                medications = value[key]
                break
        if medications is None:
            medication = coerce_medication(value)
            if medication is not None:
                medications = [value]
            else:
                raise PredictionFormatError(
                    "Prediction must contain a medications array or medication fields",
                    raw_text,
                    value,
                )
    else:
        raise PredictionFormatError("Prediction JSON must be an object or array", raw_text, value)

    coerced = [medication for item in medications if (medication := coerce_medication(item)) is not None]
    if len(coerced) != len(medications):
        raise PredictionFormatError(
            "Prediction contains non-medication items",
            raw_text,
            value,
        )
    prediction = {"medications": coerced}
    shared.validate_prediction(prediction)
    return prediction


def parse_prediction_text(text: str) -> dict[str, Any]:
    value = first_json_value(text)
    return coerce_prediction(value, text)


def build_inputs(processor: Any, prompt: str, image: Image.Image, device: Any) -> Any:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    return inputs.to(device)


def generate_prediction(
    processor: Any, model: Any, model_id: str, image_path: Path, args: argparse.Namespace
) -> tuple[dict[str, Any], dict[str, Any], str]:
    try:
        import torch
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Missing Hugging Face prediction dependencies in ar_pres_eval. "
            "Install them with: python -m pip install -r requirements.txt"
        ) from exc

    started = time.monotonic()
    image = Image.open(image_path).convert("RGB")
    opened_at = time.monotonic()
    inputs = build_inputs(processor, HF_PROMPT, image, model_device(model))
    prepared_at = time.monotonic()
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
    }
    if args.do_sample:
        generation_kwargs["temperature"] = args.temperature
    with torch.inference_mode():
        generated = model.generate(**inputs, **generation_kwargs)
    generated_at = time.monotonic()
    input_length = inputs["input_ids"].shape[-1]
    generated = generated[:, input_length:]
    text = processor.batch_decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    decoded_at = time.monotonic()
    prediction = parse_prediction_text(text)
    completed_at = time.monotonic()
    usage = {
        "runtime_seconds": completed_at - started,
        "image_open_seconds": opened_at - started,
        "preprocess_seconds": prepared_at - opened_at,
        "generate_seconds": generated_at - prepared_at,
        "decode_parse_seconds": completed_at - generated_at,
        "input_tokens": int(input_length),
        "completion_tokens": int(generated.shape[-1]),
    }
    return prediction, usage, model_id


def main() -> int:
    args = parse_args()
    if args.limit < 0:
        raise SystemExit("--limit must be non-negative")
    configure_hf_cache(args.cache_dir)

    args.images_dir = args.images_dir.expanduser().resolve()
    annotations_path = args.annotations.expanduser().resolve()
    gold = shared.load_gold_index(annotations_path)
    images = shared.select_images(args, gold)
    print(f"Loaded {len(gold)} gold cases from {annotations_path}")
    print(f"Selected {len(images)} images from {args.images_dir}")
    print(f"Hugging Face cache: {args.cache_dir.expanduser().resolve()}")
    if args.dry_run:
        for image in images:
            print(image.name)
        return 0

    shared.load_env_file(args.env_file.expanduser())
    token = os.environ.get(args.token_env)
    if not token:
        raise SystemExit(f"Set {args.token_env} in {args.env_file} or export it")

    args.output_dir = args.output_dir.expanduser().resolve()
    raw_dir = args.output_dir / "raw"
    logs_dir = args.output_dir / "logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    failures = 0

    for model_id in args.model:
        output_path = raw_dir / shared.model_filename(model_id)
        failure_log_path = logs_dir / f"{output_path.stem}.hf_failures.jsonl"
        results = shared.load_existing(output_path, model_id)
        if shared.backfill_metadata(results, gold):
            shared.atomic_json_dump(output_path, results)
            print(f"Backfilled trusted case metadata in {output_path}")
        completed = {item["image_filename"] for item in results}
        pending = [image for image in images if image.name not in completed]
        print(f"\n{model_id}: {len(completed)} saved, {len(pending)} pending -> {output_path}")
        load_started = time.monotonic()
        processor, model = load_model(model_id, args, token)
        print(f"Loaded model in {time.monotonic() - load_started:.1f}s")

        progress = (
            tqdm(pending, desc=model_id, unit="image", dynamic_ncols=True)
            if tqdm is not None
            else pending
        )
        for image in progress:
            if tqdm is not None:
                progress.set_postfix_str(image.name[:60])
            try:
                prediction, usage, response_model = generate_prediction(
                    processor, model, model_id, image, args
                )
            except Exception as exc:
                failures += 1
                failure_row: dict[str, Any] = {
                    **shared.case_metadata(image.name, gold),
                    "model": model_id,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
                if isinstance(exc, PredictionFormatError):
                    failure_row["raw_text_preview"] = exc.raw_text[:2000]
                    failure_row["parsed"] = exc.parsed
                append_jsonl(failure_log_path, failure_row)
                message = f"ERROR {model_id} | {image.name}: {exc}"
                if tqdm is not None:
                    tqdm.write(message, file=sys.stderr)
                else:
                    print(message, file=sys.stderr)
                continue
            results.append(
                {
                    **shared.case_metadata(image.name, gold),
                    "model": model_id,
                    "response_model": response_model,
                    "medications": prediction["medications"],
                    "usage": usage,
                }
            )
            shared.atomic_json_dump(output_path, results)
            if args.profile:
                print(
                    "TIMING "
                    f"{image.name}: total={usage['runtime_seconds']:.2f}s "
                    f"preprocess={usage['preprocess_seconds']:.2f}s "
                    f"generate={usage['generate_seconds']:.2f}s "
                    f"decode_parse={usage['decode_parse_seconds']:.2f}s "
                    f"input_tokens={usage['input_tokens']} "
                    f"completion_tokens={usage['completion_tokens']}"
                )

        if output_path.is_file():
            normalized_path = shared.normalize_prediction_file(output_path, args.output_dir, model_id)
            print(f"Normalized predictions -> {normalized_path}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
