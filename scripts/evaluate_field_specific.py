#!/usr/bin/env python3
"""Evaluate normalized medication JSON with a field-specific metric policy."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import normalize_medication_json as normalization


API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-5.6-sol"
FIELDS = (
    "medication_name",
    "dose",
    "dosage_instructions",
    "route_of_administration",
    "dosage_form",
    "frequency",
    "duration",
    "special_instructions",
)
SCORED_FIELDS = (
    "dose_value",
    "dose_unit",
    "dosage_instructions",
    "route_of_administration",
    "dosage_form",
    "frequency",
    "duration",
    "special_instructions",
)
CHRF_FIELDS = {"duration"}
JUDGE_FIELDS = {"dosage_instructions", "frequency", "special_instructions"}
EXACT_FIELDS = {"dose_value", "dose_unit", "route_of_administration", "dosage_form"}
CROSS_FIELD_RECALL_THRESHOLD = 0.90
MISPLACEMENT_FIELDS = (
    "dose_value",
    "dose_unit",
    "dosage_instructions",
    "route_of_administration",
    "dosage_form",
    "frequency",
    "duration",
    "special_instructions",
)
MISSING_VALUES = {
    "", "not provided", "missing", "none", "null", "n/a", "na", "nil", "-", "--", "on===",
}


def symmetric_pairs(*pairs: tuple[str, str]) -> frozenset[tuple[str, str]]:
    return frozenset(
        directed
        for left, right in pairs
        for directed in ((left, right), (right, left))
    )


ALLOWED_CROSS_FIELD_PAIRS = symmetric_pairs(
    ("dose_value", "dosage_instructions"),
    ("dose_unit", "dosage_instructions"),
    ("route_of_administration", "dosage_form"),
    ("route_of_administration", "dosage_instructions"),
    ("dosage_form", "dosage_instructions"),
    ("frequency", "duration"),
    ("frequency", "special_instructions"),
    ("frequency", "dosage_instructions"),
    ("duration", "dosage_instructions"),
    ("duration", "special_instructions"),
    ("dosage_instructions", "special_instructions"),
)

DOSE_PROMPT = """Split each normalized prescription dose into exactly two components.

Rules:
- dose_value is the leading numeric expression only. It may be an integer, decimal,
  fraction, ratio, range, or expression such as 3x5.
- dose_unit is all meaningful text after that leading numeric expression, unchanged
  except for trimming and whitespace collapse.
- For "4 mg/2 ml", return dose_value "4" and dose_unit "mg/2 ml".
- For "10/28 mg", return dose_value "10/28" and dose_unit "mg".
- For "625 mg", return dose_value "625" and dose_unit "mg".
- For "457", return dose_value "457" and dose_unit null.
- Do not convert units, calculate expressions, or infer missing units.
- Use parse_status "unparsed" with null components when no leading numeric expression
  can be extracted confidently.
- Return one result for every input_id and copy each input_id exactly.
"""

JUDGE_PROMPT = """Decide whether text A and text B are semantically equivalent for the
specified prescription field.

Apply a strict clinical-equivalence rule. Mark equivalent only when both texts preserve
the same clinically relevant action, amount, timing, condition, preparation, and other
constraints expressed in that field. Harmless wording differences, word order, and
minor transcription errors may be equivalent. A broader or narrower instruction, or
an added, removed, or changed clinical detail, is not equivalent.

The pair is deliberately anonymous: do not assume either A or B is the reference.
Return only the boolean equivalence decision for every pair_id and copy each pair_id
exactly. Do not provide a reason or explanation.
"""


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True, help="normalized gold JSON array")
    parser.add_argument("--predictions", type=Path, required=True, help="normalized prediction JSON array")
    parser.add_argument("--output-dir", type=Path, required=True, help="new output directory")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace --output-dir if it already exists",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model for parsing and judging")
    parser.add_argument("--cache-dir", type=Path, default=script_dir / "field_specific_cache")
    parser.add_argument("--env-file", type=Path, default=script_dir.parent / ".env")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--dose-batch-size", type=int, default=50)
    parser.add_argument("--judge-batch-size", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--cross-field-threshold",
        type=float,
        default=CROSS_FIELD_RECALL_THRESHOLD,
        help="minimum cross-field character n-gram recall (default: 0.90)",
    )
    parser.add_argument(
        "--skip-normalization-check",
        action="store_true",
        help="do not verify that both inputs are unchanged by the normalization script",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate inputs and report required cached/API work without writing or calling the API",
    )
    return parser.parse_args()


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise RuntimeError(f"Invalid .env line {line_number}: {path}")
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise RuntimeError(f"Invalid .env key on line {line_number}: {path}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def atomic_json(path: Path, value: Any) -> None:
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


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_cases(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array: {path}")
    for case_index, case in enumerate(data):
        if not isinstance(case, dict) or not isinstance(case.get("medications"), list):
            raise ValueError(f"Invalid case {case_index}: {path}")
        for med_index, medication in enumerate(case["medications"]):
            if not isinstance(medication, dict) or set(medication) != set(FIELDS):
                raise ValueError(
                    f"Medication {case_index}.{med_index} must contain exactly {list(FIELDS)}: {path}"
                )
            for field in FIELDS:
                if medication[field] is not None and not isinstance(medication[field], str):
                    raise ValueError(f"Medication {case_index}.{med_index}.{field} is not string/null")
    return data


def assert_normalized(path: Path, original: list[dict[str, Any]]) -> None:
    with tempfile.TemporaryDirectory(prefix="prescription-normalization-check-") as directory:
        normalized_path = Path(directory) / "normalized.json"
        normalization.process_file(path, normalized_path)
        normalized = json.loads(normalized_path.read_text(encoding="utf-8"))
    if normalized != original:
        raise ValueError(
            f"Input is not fully normalized according to normalize_medication_json.py: {path}. "
            "Normalize it first or use --skip-normalization-check intentionally."
        )


def case_key(case: dict[str, Any]) -> str:
    value = case.get("global_image_id") or case.get("image_filename") or case.get("case_id")
    if value is None:
        raise ValueError("A case has no global_image_id, image_filename, or case_id")
    return str(value)


def index_cases(cases: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for case in cases:
        key = case_key(case)
        if key in result:
            raise ValueError(f"Duplicate {label} case identifier: {key}")
        result[key] = case
    return result


def text_value(value: Any) -> str | None:
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value).strip())
    return None if text.lower() in MISSING_VALUES else text


def normalized_name(value: Any) -> str | None:
    text = text_value(value)
    if text is None:
        return None
    return re.sub(r"\s+", " ", re.sub(r"[-_]", " ", text.lower())).strip() or None


def match_medications(
    gold: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    by_name: dict[str | None, deque[int]] = defaultdict(deque)
    for index, medication in enumerate(predictions):
        by_name[normalized_name(medication.get("medication_name"))].append(index)
    matched: list[tuple[int, int]] = []
    missing: list[int] = []
    used: set[int] = set()
    for index, medication in enumerate(gold):
        name = normalized_name(medication.get("medication_name"))
        if name is not None and by_name[name]:
            prediction_index = by_name[name].popleft()
            matched.append((index, prediction_index))
            used.add(prediction_index)
        else:
            missing.append(index)
    hallucinated = [index for index in range(len(predictions)) if index not in used]
    return matched, missing, hallucinated


class ChrfScorer:
    def __init__(self) -> None:
        try:
            import importlib.metadata
            from sacrebleu.metrics import CHRF
        except ImportError as exc:
            raise RuntimeError("Install final_scripts/evaluation_requirements.txt") from exc
        self.metric = CHRF()
        self.version = importlib.metadata.version("sacrebleu")

    def score(self, gold: str, prediction: str) -> float:
        return self.metric.sentence_score(prediction, [gold]).score / 100.0

    def recall(self, gold: str, prediction: str) -> float:
        """Average character n-gram recall over SacreBLEU's effective orders."""
        reference = self.metric._extract_reference_info([gold])
        statistics = self.metric._compute_segment_statistics(prediction, reference)
        recalls: list[float] = []
        for order in range(self.metric.char_order):
            predicted_count, gold_count, match_count = statistics[3 * order:3 * order + 3]
            if predicted_count > 0 and gold_count > 0:
                recalls.append(match_count / gold_count)
        return safe_divide(sum(recalls), len(recalls))

    def configuration(self) -> dict[str, Any]:
        return {
            "library": "sacrebleu",
            "version": self.version,
            "metric": "chrF",
            "scale": "0-1",
            "arguments": {
                "char_order": self.metric.char_order,
                "word_order": self.metric.word_order,
                "beta": self.metric.beta,
                "lowercase": self.metric.lowercase,
                "whitespace": self.metric.whitespace,
                "eps_smoothing": self.metric.eps_smoothing,
            },
        }


def dose_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "input_id": {"type": "string"},
                        "dose_value": {"type": ["string", "null"]},
                        "dose_unit": {"type": ["string", "null"]},
                        "parse_status": {"type": "string", "enum": ["parsed", "unparsed"]},
                    },
                    "required": ["input_id", "dose_value", "dose_unit", "parse_status"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    }


def judge_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "pair_id": {"type": "string"},
                        "equivalent": {"type": "boolean"},
                    },
                    "required": ["pair_id", "equivalent"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    }


class OpenRouterClient:
    def __init__(
        self, api_key: str, model: str, timeout: float, retries: int, max_tokens: int,
        call_log_path: Path | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.max_tokens = max_tokens
        self.call_log_path = call_log_path
        self.calls: list[dict[str, Any]] = []

    def request(self, prompt: str, data: Any, schema_name: str, schema: dict[str, Any], purpose: str) -> Any:
        reasoning_effort = "minimal" if purpose == "dose_parser" else "low"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
            "provider": {"require_parameters": True},
            "reasoning": {"effort": reasoning_effort},
            "usage": {"include": True},
            "max_completion_tokens": self.max_tokens,
        }
        for attempt in range(self.retries + 1):
            body: Any | None = None
            try:
                request = Request(
                    API_URL,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": "https://localhost/ar-en-prescription",
                        "X-Title": "Prescription Field-Specific Evaluation",
                    },
                    method="POST",
                )
                with urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                if "choices" not in body:
                    detail = json.dumps(body, ensure_ascii=False)[:1000]
                    raise RuntimeError(f"OpenRouter response has no choices: {detail}")
                content = body["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") for part in content if isinstance(part, dict)
                    )
                result = json.loads(content)
                usage = body.get("usage") or {}
                call = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "purpose": purpose,
                    "requested_model": self.model,
                    "response_model": body.get("model") or self.model,
                    "response_id": body.get("id"),
                    "usage": usage,
                }
                self.calls.append(call)
                if self.call_log_path is not None:
                    append_jsonl(self.call_log_path, call)
                return result
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                error: Exception = RuntimeError(f"HTTP {exc.code}: {detail}")
                retryable = exc.code == 429 or exc.code >= 500
            except (URLError, TimeoutError) as exc:
                error = exc
                retryable = True
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                detail = (
                    json.dumps(body, ensure_ascii=False)[:1000]
                    if body is not None
                    else "response body unavailable"
                )
                error = RuntimeError(f"Invalid OpenRouter response: {exc}; body: {detail}")
                retryable = False
            except RuntimeError as exc:
                error = exc
                retryable = "OpenRouter response has no choices" in str(exc)
            if attempt >= self.retries or not retryable:
                raise error
            time.sleep(min(30, 2**attempt))
        raise AssertionError("unreachable")


def load_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Cache is not a JSON object: {path}")
    return value


def batches(values: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start:start + size]


def dose_cache_key(model: str, dose: str) -> str:
    return stable_hash(json.dumps([model, stable_hash(DOSE_PROMPT), dose], ensure_ascii=False))


def judge_cache_key(model: str, field: str, left: str, right: str) -> str:
    a, b = sorted((left, right))
    return stable_hash(json.dumps([model, stable_hash(JUDGE_PROMPT), field, a, b], ensure_ascii=False))


def parse_doses(
    doses: list[str], client: OpenRouterClient, cache: dict[str, Any], cache_path: Path, batch_size: int
) -> dict[str, dict[str, Any]]:
    resolved: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    for dose in sorted(set(doses)):
        cached = cache.get(dose_cache_key(client.model, dose))
        if cached is None:
            pending.append(dose)
        else:
            resolved[dose] = cached["result"]
    for batch_number, batch in enumerate(batches(pending, batch_size), 1):
        items = [{"input_id": str(index), "dose": dose} for index, dose in enumerate(batch)]
        response = client.request(DOSE_PROMPT, {"doses": items}, "dose_components", dose_schema(), "dose_parser")
        rows = response.get("results")
        if not isinstance(rows, list) or len(rows) != len(items):
            raise RuntimeError(f"Dose batch {batch_number} returned the wrong result count")
        by_id = {row.get("input_id"): row for row in rows if isinstance(row, dict)}
        if set(by_id) != {item["input_id"] for item in items}:
            raise RuntimeError(f"Dose batch {batch_number} returned invalid input IDs")
        for item in items:
            row = by_id[item["input_id"]]
            result = {
                "dose_value": text_value(row.get("dose_value")),
                "dose_unit": text_value(row.get("dose_unit")),
                "parse_status": row.get("parse_status"),
            }
            if result["parse_status"] == "parsed" and result["dose_value"] is None:
                raise RuntimeError(f"Parsed dose has no dose_value: {item['dose']!r}")
            dose = item["dose"]
            resolved[dose] = result
            cache[dose_cache_key(client.model, dose)] = {
                "model": client.model, "prompt_sha256": stable_hash(DOSE_PROMPT),
                "input": dose, "result": result,
            }
        atomic_json(cache_path, cache)
    return resolved


def derive_doses(cases: list[dict[str, Any]], parses: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    derived = copy.deepcopy(cases)
    for case in derived:
        for medication in case["medications"]:
            dose = text_value(medication.get("dose"))
            parsed = parses.get(dose) if dose is not None else None
            medication["dose_value"] = parsed.get("dose_value") if parsed else None
            medication["dose_unit"] = parsed.get("dose_unit") if parsed else None
            medication["dose_parse_status"] = parsed.get("parse_status") if parsed else "not_applicable"
    return derived


def collect_judge_pairs(
    gold_by_key: dict[str, dict[str, Any]], pred_by_key: dict[str, dict[str, Any]]
) -> list[tuple[str, str, str]]:
    pairs: set[tuple[str, str, str]] = set()
    for key, pred_case in pred_by_key.items():
        gold_meds, pred_meds = gold_by_key[key]["medications"], pred_case["medications"]
        matched, _, _ = match_medications(gold_meds, pred_meds)
        for gold_index, pred_index in matched:
            for field in JUDGE_FIELDS:
                gold = text_value(gold_meds[gold_index].get(field))
                pred = text_value(pred_meds[pred_index].get(field))
                if gold is not None and pred is not None and gold != pred:
                    left, right = sorted((gold, pred))
                    pairs.add((field, left, right))
    return sorted(pairs)


def judge_pairs(
    pairs: list[tuple[str, str, str]], client: OpenRouterClient, cache: dict[str, Any],
    cache_path: Path, batch_size: int,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    resolved: dict[tuple[str, str, str], dict[str, Any]] = {}
    pending: list[tuple[str, str, str]] = []
    for field, left, right in pairs:
        key = judge_cache_key(client.model, field, left, right)
        if key in cache:
            resolved[(field, left, right)] = cache[key]["result"]
        else:
            pending.append((field, left, right))
    for batch_number, batch in enumerate(batches(pending, batch_size), 1):
        items = [
            {"pair_id": str(index), "field": field, "text_a": left, "text_b": right}
            for index, (field, left, right) in enumerate(batch)
        ]
        response = client.request(JUDGE_PROMPT, {"pairs": items}, "field_equivalence", judge_schema(), "llm_judge")
        rows = response.get("results")
        if not isinstance(rows, list) or len(rows) != len(items):
            raise RuntimeError(f"Judge batch {batch_number} returned the wrong result count")
        by_id = {row.get("pair_id"): row for row in rows if isinstance(row, dict)}
        if set(by_id) != {item["pair_id"] for item in items}:
            raise RuntimeError(f"Judge batch {batch_number} returned invalid pair IDs")
        for item, pair in zip(items, batch):
            row = by_id[item["pair_id"]]
            result = {
                "equivalent": bool(row["equivalent"]),
            }
            resolved[pair] = result
            key = judge_cache_key(client.model, *pair)
            cache[key] = {
                "model": client.model, "prompt_sha256": stable_hash(JUDGE_PROMPT),
                "field": pair[0], "text_a": pair[1], "text_b": pair[2], "result": result,
            }
        atomic_json(cache_path, cache)
    return resolved


def compare_missing(gold: str | None, prediction: str | None) -> tuple[bool, str, float | None]:
    if gold is None and prediction is None:
        return False, "correct_missing", None
    if gold is not None and prediction is None:
        return True, "missing_subfield", 0.0
    if gold is None and prediction is not None:
        return True, "hallucinated_subfield", 0.0
    return True, "present_both", None


def boundary_contains(gold_value: str, predicted_value: str) -> bool:
    gold = re.sub(r"\s+", " ", gold_value.strip().lower())
    prediction = re.sub(r"\s+", " ", predicted_value.strip().lower())
    return re.search(r"(?<!\w)" + re.escape(gold) + r"(?!\w)", prediction) is not None


def requires_token_boundary(value: str) -> bool:
    alphanumeric = re.sub(r"\W", "", value, flags=re.UNICODE)
    return len(alphanumeric) < 4 or value.strip().isdigit()


def recall_match(
    gold_value: str, predicted_value: str, chrf: ChrfScorer, threshold: float,
) -> tuple[bool, float, bool]:
    recall = chrf.recall(gold_value, predicted_value)
    boundary_required = requires_token_boundary(gold_value)
    boundary_ok = not boundary_required or boundary_contains(gold_value, predicted_value)
    return recall >= threshold and boundary_ok, recall, boundary_ok


def detect_cross_field_errors(
    context: dict[str, Any],
    gold_meds: list[dict[str, Any]],
    pred_meds: list[dict[str, Any]],
    matched: list[tuple[int, int]],
    chrf: ChrfScorer,
    threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Find misplaced or duplicated gold information in allowed predicted fields."""
    misplacements: list[dict[str, Any]] = []
    leakages: list[dict[str, Any]] = []
    for gold_index, pred_index in matched:
        gold_med = gold_meds[gold_index]
        pred_med = pred_meds[pred_index]
        for source_field in MISPLACEMENT_FIELDS:
            gold_value = text_value(gold_med.get(source_field))
            source_prediction = text_value(pred_med.get(source_field))
            if gold_value is None:
                continue
            source_correct = source_prediction is not None and gold_value == source_prediction
            same_field_chrf = (
                chrf.score(gold_value, source_prediction) if source_prediction is not None else 0.0
            )
            for target_field in MISPLACEMENT_FIELDS:
                if (source_field, target_field) not in ALLOWED_CROSS_FIELD_PAIRS:
                    continue
                target_prediction = text_value(pred_med.get(target_field))
                if target_prediction is None:
                    continue
                matched_elsewhere, target_recall, boundary_ok = recall_match(
                    gold_value, target_prediction, chrf, threshold
                )
                if not matched_elsewhere:
                    continue

                gold_target_value = text_value(gold_med.get(target_field))
                gold_target_support = 0.0
                gold_target_boundary_ok = True
                if gold_target_value is not None:
                    _, gold_target_support, gold_target_boundary_ok = recall_match(
                        gold_value, gold_target_value, chrf, threshold
                    )
                if gold_target_support >= threshold and gold_target_boundary_ok:
                    continue

                error_type = "cross_field_leakage" if source_correct else "schema_misplacement"
                event = {
                    **context,
                    "error_type": error_type,
                    "gold_medication_index": gold_index,
                    "predicted_medication_index": pred_index,
                    "gold_medication_name": gold_med.get("medication_name"),
                    "predicted_medication_name": pred_med.get("medication_name"),
                    "source_field": source_field,
                    "target_field": target_field,
                    "gold_source_value": gold_value,
                    "predicted_source_value": source_prediction,
                    "predicted_target_value": target_prediction,
                    "gold_target_value": gold_target_value,
                    "source_field_exact": source_correct,
                    "same_field_chrf": same_field_chrf,
                    "cross_field_recall": target_recall,
                    "cross_field_chrf": chrf.score(gold_value, target_prediction),
                    "gold_target_support_recall": gold_target_support,
                    "short_value_boundary_required": requires_token_boundary(gold_value),
                    "short_value_boundary_passed": boundary_ok,
                }
                (leakages if source_correct else misplacements).append(event)
    return misplacements, leakages


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    return {"precision": precision, "recall": recall, "f1": safe_divide(2 * precision * recall, precision + recall)}


def call_cost_summary(calls: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for call in calls:
        groups[call["purpose"]].append(call)

    def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
        usages = [call.get("usage") or {} for call in group]
        return {
            "calls": len(group),
            "prompt_tokens": sum(int(usage.get("prompt_tokens") or 0) for usage in usages),
            "completion_tokens": sum(int(usage.get("completion_tokens") or 0) for usage in usages),
            "reasoning_tokens": sum(
                int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                for usage in usages
            ),
            "total_tokens": sum(int(usage.get("total_tokens") or 0) for usage in usages),
            "cost_usd": sum(float(usage.get("cost") or 0.0) for usage in usages),
        }

    per_purpose = {purpose: summarize(group) for purpose, group in sorted(groups.items())}
    return {"this_run": summarize(calls), "by_purpose": per_purpose, "calls": calls}


def main() -> int:
    args = parse_args()
    if args.dose_batch_size < 1 or args.judge_batch_size < 1 or args.retries < 0:
        raise SystemExit("Batch sizes must be positive and --retries must be non-negative")
    if not 0.0 <= args.cross_field_threshold <= 1.0:
        raise SystemExit("--cross-field-threshold must be between 0 and 1")
    gold_path = args.gold.expanduser().resolve()
    pred_path = args.predictions.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    if output.exists() and not args.dry_run and not args.overwrite:
        raise SystemExit(f"Output directory already exists: {output}")

    gold_cases, pred_cases = read_cases(gold_path), read_cases(pred_path)
    if not args.skip_normalization_check:
        assert_normalized(gold_path, gold_cases)
        assert_normalized(pred_path, pred_cases)
    gold_by_key, pred_by_key = index_cases(gold_cases, "gold"), index_cases(pred_cases, "prediction")
    extra_predictions = sorted(set(pred_by_key) - set(gold_by_key))
    if extra_predictions:
        raise ValueError(f"Prediction cases absent from gold: {extra_predictions[:5]}")

    dose_cache_path = cache_dir / "dose_parses.json"
    judge_cache_path = cache_dir / "llm_judgments.json"
    dose_cache, judge_cache = load_cache(dose_cache_path), load_cache(judge_cache_path)
    all_doses = sorted({
        dose
        for cases in (gold_cases, pred_cases)
        for case in cases
        for medication in case["medications"]
        if (dose := text_value(medication.get("dose"))) is not None
    })
    pairs = collect_judge_pairs(gold_by_key, pred_by_key)
    uncached_doses = sum(dose_cache_key(args.model, dose) not in dose_cache for dose in all_doses)
    uncached_pairs = sum(judge_cache_key(args.model, *pair) not in judge_cache for pair in pairs)
    if args.dry_run:
        print(json.dumps({
            "normalized_inputs_verified": not args.skip_normalization_check,
            "cases": len(pred_cases), "unique_doses": len(all_doses),
            "uncached_doses": uncached_doses, "judge_pairs": len(pairs),
            "uncached_judge_pairs": uncached_pairs,
            "estimated_api_calls": (
                (uncached_doses + args.dose_batch_size - 1) // args.dose_batch_size
                + (uncached_pairs + args.judge_batch_size - 1) // args.judge_batch_size
            ),
        }, indent=2))
        return 0

    load_env_file(args.env_file.expanduser())
    api_key = os.environ.get(args.api_key_env, "")
    if (uncached_doses or uncached_pairs) and not api_key:
        raise SystemExit(f"Set {args.api_key_env} in {args.env_file} or export it")
    client = OpenRouterClient(
        api_key, args.model, args.timeout, args.retries, args.max_tokens,
        call_log_path=cache_dir / "api_calls.jsonl",
    )
    parses = parse_doses(all_doses, client, dose_cache, dose_cache_path, args.dose_batch_size)
    judgments = judge_pairs(pairs, client, judge_cache, judge_cache_path, args.judge_batch_size)
    derived_gold, derived_pred = derive_doses(gold_cases, parses), derive_doses(pred_cases, parses)

    chrf = ChrfScorer()
    comparisons: list[dict[str, Any]] = []
    missed_medications: list[dict[str, Any]] = []
    hallucinated_medications: list[dict[str, Any]] = []
    schema_misplacements: list[dict[str, Any]] = []
    cross_field_leakage: list[dict[str, Any]] = []
    per_case: list[dict[str, Any]] = []
    gold_derived_by_key = index_cases(derived_gold, "derived gold")
    pred_derived_by_key = index_cases(derived_pred, "derived prediction")

    for key, pred_case in pred_derived_by_key.items():
        gold_case = gold_derived_by_key[key]
        gold_meds, pred_meds = gold_case["medications"], pred_case["medications"]
        matched, missing, hallucinated = match_medications(gold_meds, pred_meds)
        context = {
            "case_id": pred_case.get("case_id") or gold_case.get("case_id") or key,
            "image_filename": pred_case.get("image_filename") or gold_case.get("image_filename"),
            "global_image_id": pred_case.get("global_image_id") or gold_case.get("global_image_id"),
            "annotator_id": gold_case.get("annotator_id") or pred_case.get("annotator_id"),
            "model": pred_case.get("model") or pred_case.get("response_model") or pred_path.stem,
        }
        for index in missing:
            missed_medications.append({**context, "gold_medication_index": index, "gold_medication": gold_meds[index]})
        for index in hallucinated:
            hallucinated_medications.append({**context, "predicted_medication_index": index, "predicted_medication": pred_meds[index]})
        case_misplacements, case_leakages = detect_cross_field_errors(
            context, gold_meds, pred_meds, matched, chrf, args.cross_field_threshold
        )
        schema_misplacements.extend(case_misplacements)
        cross_field_leakage.extend(case_leakages)

        case_rows: list[dict[str, Any]] = []
        for gold_index, pred_index in matched:
            gold_med, pred_med = gold_meds[gold_index], pred_meds[pred_index]
            for field in SCORED_FIELDS:
                gold_value, pred_value = text_value(gold_med.get(field)), text_value(pred_med.get(field))
                active, comparison_type, score = compare_missing(gold_value, pred_value)
                metric = "exact_match" if field in EXACT_FIELDS else "chrf" if field in CHRF_FIELDS else "llm_judge"
                exact = gold_value == pred_value if active and gold_value is not None and pred_value is not None else None
                judge = None
                if comparison_type == "present_both":
                    if metric == "exact_match":
                        score = float(exact)
                    elif metric == "chrf":
                        score = chrf.score(gold_value, pred_value)
                    elif exact:
                        score = 1.0
                        comparison_type = "exact_match_auto_pass"
                    else:
                        left, right = sorted((gold_value, pred_value))
                        judge = judgments[(field, left, right)]
                        score = float(judge["equivalent"])
                        comparison_type = "llm_judged"
                row = {
                    **context, "gold_medication_index": gold_index,
                    "predicted_medication_index": pred_index,
                    "gold_medication_name": gold_med.get("medication_name"),
                    "predicted_medication_name": pred_med.get("medication_name"),
                    "field": field, "metric": metric, "gold_value": gold_value,
                    "predicted_value": pred_value, "active": active,
                    "comparison_type": comparison_type, "exact_match": exact, "score": score,
                    "judge_result": judge,
                }
                comparisons.append(row)
                case_rows.append(row)
        active_case_rows = [row for row in case_rows if row["active"]]
        per_case.append({
            **context, "gold_medications": len(gold_meds), "predicted_medications": len(pred_meds),
            "matched_medications": len(matched), "missed_medications": len(missing),
            "hallucinated_medications": len(hallucinated), "active_field_comparisons": len(active_case_rows),
            "schema_misplacements": len(case_misplacements),
            "cross_field_leakages": len(case_leakages),
        })

    per_field: dict[str, Any] = {}
    for field in SCORED_FIELDS:
        rows = [row for row in comparisons if row["field"] == field]
        active = [row for row in rows if row["active"]]
        present_both = [row for row in active if row["gold_value"] is not None and row["predicted_value"] is not None]
        per_field[field] = {
            "metric": "exact_match" if field in EXACT_FIELDS else "chrf" if field in CHRF_FIELDS else "llm_judge",
            "support": len(active),
            "score": sum(row["score"] for row in active) / len(active) if active else None,
            "exact_matches": sum(row["exact_match"] is True for row in active),
            "exact_match_rate_present_both": (
                sum(row["exact_match"] is True for row in present_both) / len(present_both)
                if present_both else None
            ),
            "missing_subfields": sum(row["comparison_type"] == "missing_subfield" for row in rows),
            "hallucinated_subfields": sum(row["comparison_type"] == "hallucinated_subfield" for row in rows),
            "correct_missing": sum(row["comparison_type"] == "correct_missing" for row in rows),
            "llm_judged": sum(row["comparison_type"] == "llm_judged" for row in rows),
        }

    tp = sum(case["matched_medications"] for case in per_case)
    fn, fp = len(missed_medications), len(hallucinated_medications)
    summary = {
        "model": next((case.get("model") for case in pred_cases if case.get("model")), pred_path.stem),
        "judge_and_dose_parser_model": args.model,
        "evaluated_cases": len(pred_cases),
        "medication_item": {"tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn)},
        "conditional_fields": per_field,
        "dose_parse_failures": sum(result["parse_status"] != "parsed" for result in parses.values()),
        "llm_judgments": sum(value["llm_judged"] for value in per_field.values()),
        "schema_misplacements": len(schema_misplacements),
        "cross_field_leakages": len(cross_field_leakage),
        "api_cost_this_run_usd": call_cost_summary(client.calls)["this_run"]["cost_usd"],
    }
    configuration = {
        "evaluator": str(Path(__file__).resolve()), "evaluator_sha256": file_hash(Path(__file__).resolve()),
        "inputs": {
            "gold": str(gold_path), "gold_sha256": file_hash(gold_path),
            "predictions": str(pred_path), "predictions_sha256": file_hash(pred_path),
            "normalization_verified_idempotent": not args.skip_normalization_check,
        },
        "case_selection": "prediction cases only; each must exist in gold",
        "medication_matching": "one-to-one exact match of normalized medication_name",
        "unmatched_medication_subfields": "excluded; medication counted once as FN or FP",
        "field_metrics": {
            "dose_value": "exact match", "dose_unit": "exact match",
            "dosage_instructions": "LLM strict equivalence judge",
            "route_of_administration": "exact match", "dosage_form": "exact match",
            "frequency": "LLM strict equivalence judge", "duration": "chrF",
            "special_instructions": "LLM strict equivalence judge",
        },
        "missingness": {
            "both_missing": "inactive and excluded", "gold_present_prediction_missing": 0,
            "gold_missing_prediction_present": 0,
        },
        "dose_parser": {
            "model": args.model, "prompt": DOSE_PROMPT, "prompt_sha256": stable_hash(DOSE_PROMPT),
            "rule": "leading numeric expression is dose_value; all remaining text is dose_unit; no conversion",
        },
        "llm_judge": {
            "model": args.model, "prompt": JUDGE_PROMPT, "prompt_sha256": stable_hash(JUDGE_PROMPT),
            "exact_pairs": "automatic score 1 without API call",
            "missingness": "handled deterministically without API call",
            "nonexact_present_pairs": "anonymous symmetric A/B strict clinical-equivalence judgment",
        },
        "cross_field_analysis": {
            "scope": "exact-name-matched medications only",
            "fields_searched": list(MISPLACEMENT_FIELDS),
            "threshold": args.cross_field_threshold,
            "similarity": "average SacreBLEU character n-gram recall over effective orders 1-6",
            "schema_misplacement": "source field is not exact and its gold value is found in an allowed predicted target field",
            "cross_field_leakage": "source field is exact and its gold value is duplicated in an allowed predicted target field",
            "gold_target_filter": "exclude when the gold target field itself supports the source value",
            "short_value_rule": "values shorter than four alphanumeric characters and numeric-only values require token boundaries",
            "allowed_source_target_pairs": [list(pair) for pair in sorted(ALLOWED_CROSS_FIELD_PAIRS)],
        },
        "openrouter": {
            "dose_parser_reasoning_effort": "minimal",
            "llm_judge_reasoning_effort": "low",
            "max_completion_tokens": args.max_tokens,
            "temperature": "not sent because the available GPT-5.6 Sol endpoints do not support it",
            "structured_output": "strict JSON Schema",
            "require_parameters": True,
        },
        "chrf": chrf.configuration(),
        "overall_aggregation": "disabled; report each field independently because metric scales differ",
    }

    if output.exists() and args.overwrite:
        if not output.is_dir():
            raise SystemExit(f"Output path exists and is not a directory: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "per_field.json", per_field)
    atomic_json(output / "per_case.json", per_case)
    atomic_json(output / "configuration.json", configuration)
    atomic_json(output / "cost_summary.json", call_cost_summary(client.calls))
    atomic_json(output / "derived_inputs" / "gold_with_dose_components.json", derived_gold)
    atomic_json(output / "derived_inputs" / "predictions_with_dose_components.json", derived_pred)
    write_jsonl(output / "field_comparisons.jsonl", comparisons)
    write_jsonl(output / "logs" / "missed_medications.jsonl", missed_medications)
    write_jsonl(output / "logs" / "hallucinated_medications.jsonl", hallucinated_medications)
    atomic_json(output / "logs" / "schema_misplacements.json", schema_misplacements)
    write_jsonl(output / "logs" / "schema_misplacements.jsonl", schema_misplacements)
    atomic_json(output / "logs" / "cross_field_leakage.json", cross_field_leakage)
    write_jsonl(output / "logs" / "cross_field_leakage.jsonl", cross_field_leakage)
    write_jsonl(output / "logs" / "dose_parses.jsonl", [
        {"dose": dose, **parses[dose]} for dose in sorted(parses)
    ])
    write_jsonl(output / "logs" / "llm_judgments.jsonl", [
        {"field": field, "text_a": left, "text_b": right, **judgments[(field, left, right)]}
        for field, left, right in sorted(judgments)
    ])
    write_jsonl(output / "logs" / "field_errors.jsonl", [
        row for row in comparisons if row["active"] and row["score"] < 1.0
    ])
    print(f"Evaluation saved to {output}")
    print(f"API cost this run: ${summary['api_cost_this_run_usd']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
