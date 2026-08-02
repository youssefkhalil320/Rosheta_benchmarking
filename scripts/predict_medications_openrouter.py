#!/usr/bin/env python3
"""Extract prescription medications from images with OpenRouter vision models."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import normalize_medication_json as normalization
import prompts

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback for minimal environments
    tqdm = None


API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
FIELDS = [
    "medication_name",
    "dose",
    "dosage_instructions",
    "route_of_administration",
    "dosage_form",
    "frequency",
    "duration",
    "special_instructions",
]
IDENTIFIER_FIELDS = [
    "annotator_id",
    "global_image_index",
    "image_index",
    "assigned_case_number",
    "shard_pos",
]
_SUPPORTED_PARAMETERS_BY_MODEL: dict[str, set[str] | None] = {}
# PROMPT = """Read this prescription image and extract every prescribed medication.

# Rules:
# - Return one array item per medication. There may be zero, one, or many medications.
# - Transcribe medication names as written; do not silently substitute a different drug.
# - Use null when a field is absent, unreadable, or uncertain.
# - Do not infer dose, route, form, frequency, duration, or instructions unless supported by the image.
# - Do not include diagnoses, physician details, or patient details.
# - Return only data matching the provided JSON schema.
# - Write the data in english even if the prescription is in another language. so for example if they are in arabic translate them to english.
# """


BASELINE_PROMPT = """Read this prescription image and extract every prescribed
medication. Return one medication object for each actual
medication. Do not duplicate the same medication.
Field definitions:
medication_name: only the medication or brand name.
Do not include strength, dosage form, quantity, or in-
structions. Preserve the visible brand name and do not
replace it with a generic drug. If written only in Arabic
script, transliterate the name into Latin characters without
translating it to a different drug.
dose_value: numeric value of the medication strength or
concentration only, such as "500" or "100". Do not
include the unit or the number of tablets, spoonfuls, or
doses here.
dose_unit: unit of the medication strength or concentra-
tion only, such as "mg" or "mg/5 ml". Do not include
the numeric value or the number of tablets, spoonfuls, or
doses here.
dosage_instructions: amount or action per adminis-
tration, such as "take 1 tablet", "5 ml", or
"apply a thin layer". Do not include frequency,
duration, or meal/bedtime timing here.
route_of_administration: route only, such as oral, topi-
cal, IV, IM, nasal, ophthalmic, or inhalation.
dosage_form: physical form only, such as tablet, capsule,
syrup, cream, drops, spray, vial, or ampoule.
frequency: how often the medication is used, such as
once daily, every 8 hours, or as needed.
duration: total treatment duration only, such as for 3
days.
special_instructions: additional timing, preparation, or
conditional instructions not represented above, such as
before meals, after lunch, before sleep, or mix with yogurt.
Translate non-name instruction text into concise English.
Do not translate a brand name into a generic medication
name. Place each piece of information in only one ap-
propriate field. Do not repeat frequency, duration, dose,
or dosage instructions in special_instructions. Use null
when information is absent, unreadable, uncertain, or can-
not be assigned confidently. Do not infer information
that is not visible. Return only data matching the JSON
schema. 
"""
PROMPT = BASELINE_PROMPT


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    root = script_dir.parent
    dataset = root / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="OpenRouter model ID; repeat to benchmark multiple models",
    )
    parser.add_argument("--images-dir", type=Path, default=dataset / "images")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help=(
            "Gold annotations JSON file or directory containing annotations_*.json. "
            "This is the preferred option for normalized merged gold files."
        ),
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=None,
        help="Deprecated alias for a directory containing annotations_*.json.",
    )
    parser.add_argument(
        "--annotator-id",
        action="append",
        help="process only this annotator ID; repeat to include multiple annotators",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=script_dir / "or_models_prediction",
        help="prediction root containing raw/, normalized/, and normalization_logs/",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="maximum annotated images to process; use 0 for all (default: 0)",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=42,
        help="shuffle deterministically before applying --limit (default: 42)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1800)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--prompt-key",
        default="baseline",
        choices=["baseline", *sorted(prompts.PROMPTS)],
        help="prompt variant to use; baseline is the original prompt in this script",
    )
    parser.add_argument(
        "--selection-order",
        choices=("shuffled", "sorted"),
        default="shuffled",
        help="case order before --limit; default keeps existing shuffled behavior",
    )
    parser.add_argument(
        "--api-key-env", default="OPENROUTER_API_KEY", help="API-key environment variable"
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=root / ".env",
        help=f"environment file to load (default: {root / '.env'})",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def medication_schema() -> dict[str, Any]:
    nullable_string = {"type": ["string", "null"]}
    properties = {field: nullable_string for field in FIELDS}
    return {
        "type": "object",
        "properties": {
            "medications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": properties,
                    "required": FIELDS,
                    "additionalProperties": False,
                },
            }
        },
        "required": ["medications"],
        "additionalProperties": False,
    }


def load_gold_records(path: Path) -> list[dict[str, Any]]:
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not load {path}: {exc}") from exc
    if not isinstance(records, list):
        raise RuntimeError(f"Expected a JSON array in {path}")
    return [record for record in records if isinstance(record, dict)]


def load_gold_index(path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    if path.is_file():
        annotation_files = [path]
    elif path.is_dir():
        annotation_files = sorted(path.glob("annotations_*.json"))
        if not annotation_files:
            raise RuntimeError(f"No annotations_*.json files found in {path}")
    else:
        raise RuntimeError(f"Annotations path does not exist: {path}")

    for annotation_file in annotation_files:
        records = load_gold_records(annotation_file)
        for record in records:
            filename = record.get("image_filename")
            if not isinstance(filename, str) or not filename:
                continue
            if filename in index:
                raise RuntimeError(f"Duplicate gold image_filename: {filename}")
            index[filename] = record
    if not index:
        raise RuntimeError(f"No usable gold records with image_filename found in {path}")
    return index


def select_images(
    args: argparse.Namespace, gold: dict[str, dict[str, Any]]
) -> list[Path]:
    missing = sorted(name for name in gold if not (args.images_dir / name).is_file())
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(f"{len(missing)} gold images are missing; first: {preview}")
    images = [args.images_dir / name for name in sorted(gold)]
    if args.selection_order == "shuffled":
        random.Random(args.shuffle_seed).shuffle(images)
    return images if args.limit == 0 else images[: args.limit]


def case_metadata(filename: str, gold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Copy trusted identifiers locally; never ask the model to generate them."""
    if filename not in gold:
        raise RuntimeError(f"No gold metadata found for image: {filename}")
    record = gold[filename]
    return {
        "case_id": filename,
        "image_filename": filename,
        **{field: record.get(field) for field in IDENTIFIER_FIELDS},
    }


def backfill_metadata(
    results: list[dict[str, Any]], gold: dict[str, dict[str, Any]]
) -> bool:
    changed = False
    for result in results:
        filename = result.get("image_filename")
        if not isinstance(filename, str) or not filename:
            raise RuntimeError("Existing prediction has no valid image_filename")
        for field, value in case_metadata(filename, gold).items():
            if result.get(field) != value:
                result[field] = value
                changed = True
    return changed


def model_filename(model: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "__", model).strip("._-")
    return f"{safe or 'model'}.json"


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE entries without replacing exported variables."""
    if not path.is_file():
        return
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise RuntimeError(f"Invalid .env line {line_number} in {path}")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise RuntimeError(f"Invalid .env key on line {line_number} in {path}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def load_existing(path: Path, model: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not resume {path}: {exc}") from exc
    if not isinstance(data, list):
        raise RuntimeError(f"Expected a JSON array in {path}")
    for item in data:
        if not isinstance(item, dict) or item.get("model") != model:
            raise RuntimeError(f"Unexpected record or model in {path}")
    return data


def atomic_json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_jsonl_dump(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def classify_failure(error: Exception) -> str:
    text = f"{type(error).__name__} {error}".lower()
    if "refusal" in text or "i cannot" in text or "i can't" in text:
        return "refusal"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if (
        "jsondecodeerror" in text
        or "invalid json" in text
        or "prediction must" in text
        or "unexpected fields" in text
        or "medications array" in text
        or "schema" in text
    ):
        return "invalid_json_or_schema"
    if (
        "http " in text
        or "openrouter" in text
        or "provider" in text
        or "rate limit" in text
        or "no endpoints found" in text
        or "urlerror" in text
        or "connection" in text
    ):
        return "api_provider_failure"
    return "runtime_unknown"


def normalize_prediction_file(raw_path: Path, output_root: Path, model: str) -> Path:
    """Create the normalized copy and model-specific audit files atomically."""
    normalized_dir = output_root / "normalized"
    logs_dir = output_root / "normalization_logs"
    normalized_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    normalized_path = normalized_dir / raw_path.name

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{raw_path.stem}.normalizing-", suffix=".json", dir=normalized_dir
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        file_summary, events, flags = normalization.process_file(raw_path, temporary)
        temporary.replace(normalized_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    stem = raw_path.stem
    atomic_jsonl_dump(logs_dir / f"{stem}.events.jsonl", events)
    atomic_jsonl_dump(logs_dir / f"{stem}.flags.jsonl", flags)
    summary = {
        "model": model,
        "prompt": PROMPT,
        "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
        "raw_prediction_file": str(raw_path.resolve()),
        "normalized_prediction_file": str(normalized_path.resolve()),
        "records": file_summary["records"],
        "medications": file_summary["medications"],
        "normalizations": len(events),
        "flags": len(flags),
        "normalizations_by_field": dict(Counter(row["field"] for row in events)),
        "normalizations_by_type": dict(
            Counter(row["normalization_type"] for row in events)
        ),
        "flags_by_field": dict(Counter(row["field"] for row in flags)),
        "flags_by_error_type": dict(Counter(row["error_type"] for row in flags)),
    }
    atomic_json_dump(logs_dir / f"{stem}.summary.json", summary)
    return normalized_path


def image_data_url(path: Path) -> str:
    image_mimes = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    mime = image_mimes.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0]
    if not mime or not mime.startswith("image/"):
        raise RuntimeError(f"Unsupported image type for {path.name}: {mime or 'unknown'}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def request_prediction(
    image_path: Path, model: str, api_key: str, args: argparse.Namespace
) -> tuple[dict[str, Any], dict[str, Any], str]:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url(image_path), "detail": "high"},
                    },
                ],
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "prescription_medications",
                "strict": True,
                "schema": medication_schema(),
            },
        },
        "provider": {"require_parameters": True},
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    drop_unsupported_optional_parameters(payload, model)
    request = Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost/ar-en-prescription",
            "X-Title": "Prescription Medication Benchmark",
        },
        method="POST",
    )
    with urlopen(request, timeout=args.timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected OpenRouter response: {body}") from exc
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str):
        raise RuntimeError(f"Unexpected response content: {content!r}")
    try:
        prediction = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Model returned invalid JSON: {content[:500]}") from exc
    validate_prediction(prediction)
    return prediction, body.get("usage") or {}, body.get("model") or model


def supported_parameters_for_model(model: str) -> set[str] | None:
    if model in _SUPPORTED_PARAMETERS_BY_MODEL:
        return _SUPPORTED_PARAMETERS_BY_MODEL[model]
    try:
        with urlopen(MODELS_URL, timeout=30.0) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (OSError, json.JSONDecodeError):
        _SUPPORTED_PARAMETERS_BY_MODEL[model] = None
        return None
    for row in body.get("data", []):
        if isinstance(row, dict) and row.get("id") == model:
            parameters = row.get("supported_parameters")
            if isinstance(parameters, list):
                supported = {str(parameter) for parameter in parameters}
                _SUPPORTED_PARAMETERS_BY_MODEL[model] = supported
                return supported
            break
    _SUPPORTED_PARAMETERS_BY_MODEL[model] = None
    return None


def drop_unsupported_optional_parameters(payload: dict[str, Any], model: str) -> None:
    supported = supported_parameters_for_model(model)
    if supported is None:
        return
    for parameter in ("temperature",):
        if parameter in payload and parameter not in supported:
            payload.pop(parameter)


def validate_prediction(prediction: Any) -> None:
    if not isinstance(prediction, dict) or not isinstance(prediction.get("medications"), list):
        raise RuntimeError("Prediction must be an object containing a medications array")
    for index, medication in enumerate(prediction["medications"]):
        if not isinstance(medication, dict):
            raise RuntimeError(f"Medication {index} is not an object")
        if set(medication) != set(FIELDS):
            raise RuntimeError(f"Medication {index} has unexpected fields: {sorted(medication)}")
        for field in FIELDS:
            if medication[field] is not None and not isinstance(medication[field], str):
                raise RuntimeError(f"Medication {index}.{field} must be a string or null")


def predict_with_retries(
    image: Path, model: str, api_key: str, args: argparse.Namespace
) -> tuple[dict[str, Any], dict[str, Any], str]:
    for attempt in range(args.retries + 1):
        try:
            return request_prediction(image, model, api_key, args)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            error: Exception = RuntimeError(f"HTTP {exc.code}: {detail}")
            retryable = exc.code == 429 or exc.code >= 500
        except (URLError, TimeoutError) as exc:
            error = exc
            retryable = True
        if attempt >= args.retries or not retryable:
            raise error
        delay = min(30, 2**attempt)
        print(f"  retry {attempt + 1}/{args.retries} in {delay}s: {error}", file=sys.stderr)
        time.sleep(delay)
    raise AssertionError("unreachable")


def is_unsupported_request_error(error: Exception) -> bool:
    text = str(error)
    return "HTTP 404:" in text and "No endpoints found" in text


def main() -> int:
    global PROMPT
    args = parse_args()
    if args.limit < 0 or args.retries < 0:
        raise SystemExit("--limit and --retries must be non-negative")
    PROMPT = BASELINE_PROMPT if args.prompt_key == "baseline" else prompts.PROMPTS[args.prompt_key]

    annotations_path = args.annotations or args.annotations_dir
    if annotations_path is None:
        annotations_path = Path(__file__).resolve().parent.parent / "data/gold.json"

    args.images_dir = args.images_dir.expanduser().resolve()
    annotations_path = annotations_path.expanduser().resolve()
    gold = load_gold_index(annotations_path)
    if args.annotator_id:
        annotator_ids = set(args.annotator_id)
        gold = {
            filename: record
            for filename, record in gold.items()
            if str(record.get("annotator_id")) in annotator_ids
        }
        if not gold:
            raise SystemExit(
                "No annotations matched --annotator-id "
                + ", ".join(sorted(annotator_ids))
            )
        print(
            f"Filtered to {len(gold)} cases for annotator ID(s): "
            + ", ".join(sorted(annotator_ids))
        )
    images = select_images(args, gold)
    print(f"Loaded {len(gold)} gold cases from {annotations_path}")
    print(f"Selected {len(images)} images from {args.images_dir}")
    if args.dry_run:
        for image in images:
            print(image.name)
        return 0

    load_env_file(args.env_file.expanduser())
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(
            f"Set {args.api_key_env} in {args.env_file} or export it before running paid API requests"
        )

    args.output_dir = args.output_dir.expanduser().resolve()
    raw_dir = args.output_dir / "raw"
    logs_dir = args.output_dir / "logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for model in args.model:
        output_path = raw_dir / model_filename(model)
        failure_log_path = logs_dir / f"{output_path.stem}.failures.jsonl"
        results = load_existing(output_path, model)
        try:
            if backfill_metadata(results, gold):
                atomic_json_dump(output_path, results)
                print(f"Backfilled trusted case metadata in {output_path}")
            completed = {item["image_filename"] for item in results}
            pending = [image for image in images if image.name not in completed]
            print(f"\n{model}: {len(completed)} saved, {len(pending)} pending -> {output_path}")
            progress = (
                tqdm(
                    pending,
                    desc=model,
                    unit="image",
                    dynamic_ncols=True,
                    initial=0,
                    total=len(pending),
                )
                if tqdm is not None
                else pending
            )
            for image in progress:
                if tqdm is not None:
                    progress.set_postfix_str(image.name[:60])
                try:
                    prediction, usage, response_model = predict_with_retries(
                        image, model, api_key, args
                    )
                except Exception as exc:
                    if is_unsupported_request_error(exc):
                        raise SystemExit(
                            f"{model} cannot handle this prediction request on OpenRouter. "
                            "The request uses image input plus strict JSON schema output "
                            "with provider.require_parameters=true, and OpenRouter returned: "
                            f"{exc}"
                        ) from exc
                    failures += 1
                    append_jsonl(
                        failure_log_path,
                        {
                            **case_metadata(image.name, gold),
                            "attempted_at_utc": utc_now(),
                            "model": model,
                            "prompt_key": args.prompt_key,
                            "failure_category": classify_failure(exc),
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                    message = f"ERROR {model} | {image.name}: {exc}"
                    if tqdm is not None:
                        tqdm.write(message, file=sys.stderr)
                    else:
                        print(message, file=sys.stderr)
                    continue
                results.append(
                    {
                        **case_metadata(image.name, gold),
                        "model": model,
                        "response_model": response_model,
                        "medications": prediction["medications"],
                        "usage": usage,
                    }
                )
                atomic_json_dump(output_path, results)
        finally:
            if output_path.is_file():
                normalized_path = normalize_prediction_file(
                    output_path, args.output_dir, model
                )
                print(f"Normalized predictions -> {normalized_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
