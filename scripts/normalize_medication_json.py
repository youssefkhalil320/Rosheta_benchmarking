#!/usr/bin/env python3
"""Normalize prescription annotations using the medical-safety rubric."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


MISSING_VALUES = {"", "not provided", "missing", "none", "null", "n/a", "na", "nil", "-", "--", "on==="}
TARGET_FIELDS = ("route_of_administration", "dosage_form", "frequency", "duration")
BASIC_FIELDS = ("dosage_instructions",)
DOSE_UNIT_RE = re.compile(
    r"(?<=\d)(?=(?:micrograms?|mcg|[\u00b5\u03bc]g|ug|mg|gm|g|ml|l|iu|u|cc|units?)\b)",
    re.IGNORECASE,
)
TIME_UNITS = {
    "min": "minutes", "mins": "minutes", "minute": "minutes", "minutes": "minutes",
    "h": "hours", "hr": "hours", "hrs": "hours", "hour": "hours", "hours": "hours",
    "d": "days", "day": "days", "days": "days",
    "wk": "weeks", "wks": "weeks", "week": "weeks", "weeks": "weeks",
    "mo": "months", "month": "months", "months": "months", "monthe": "months",
    "yr": "years", "year": "years", "years": "years",
    "minths": "months", "wees": "weeks", "hourse": "hours",
}
NUMBER_WORDS = {
    "zero": 0, "one": 1, "a": 1, "an": 1, "two": 2, "tow": 2,
    "three": 3, "tree": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30,
}

ROUTE_MAP = {
    "oral": "oral", "orally": "oral", "ora;l": "oral", "orsl": "oral", "pral": "oral", "orap": "oral", "po": "oral",
    "topical": "topical", "tobical": "topical", "topica": "topical", "topoical": "topical", "tpoical": "topical",
    "im": "im", "i.m": "im", "i.m.": "im", "i m": "im", "intramuscular": "im", "intramascular": "im",
    "iv": "iv", "i.v": "iv", "i.v.": "iv", "1v": "iv", "intravenous": "iv",
    "iv infusion": "iv infusion", "i.v infusion": "iv infusion", "ivinfusion": "iv infusion", "iv. infusion": "iv infusion",
    "sc": "sc", "subcutaneous": "sc", "subcutaneously": "sc", "injection under skin": "sc",
    "nasal": "nasal", "nasel": "nasal", "nose": "nasal", "intranasal": "nasal", "intranasel": "nasal", "intra nasal": "nasal", "intra nasel": "nasal",
    "ocular": "ophthalmic", "occular": "ophthalmic", "ophthalmic": "ophthalmic", "eye": "ophthalmic", "eyes": "ophthalmic",
    "at ear": "otic", "otic": "otic",
    "vaginal": "vaginal", "vaginally": "vaginal", "intravaginal": "vaginal", "intra vaginal": "vaginal",
    "inhalation": "inhalation", "inhalation by mouth": "inhalation",
    "sublingual": "sublingual", "rectal": "rectal", "oromucosal": "oromucosal",
}
ROUTE_WRONG_FIELD = {
    "ampoule", "eye drop", "eye dp", "nasal drops", "nasal spray", "nose drops", "spray",
    "suppositories", "topical cream", "vaginal cream", "vaginal douch", "vag douche", "injection", "injetion",
}
ROUTE_AMBIGUOUS = {"anal", "mouth wash", "intra eye", "in", "in infusion", "mdi", "otal", "topical on nise"}
ROUTE_MULTIPLE = {"iv or im", "iv ir im"}

FORM_MAP = {
    "tablet": "tablet", "tab": "tablet", "tabs": "tablet", "tabet": "tablet", "tabket": "tablet", "taby": "tablet", "tabelt": "tablet", "teblet": "tablet",
    "capsule": "capsule", "caps": "capsule", "cap": "capsule", "capsulse": "capsule", "caspule": "capsule",
    "syrup": "syrup", "syrub": "syrup", "sysrup": "syrup", "syp": "syrup",
    "ampoule": "ampoule", "ampule": "ampoule", "amp": "ampoule", "amp.": "ampoule", "ampoul": "ampoule", "ampoules": "ampoule", "ampouls": "ampoule",
    "vial": "vial", "vail": "vial", "vials": "vial", "vila": "vial",
    "cream": "cream", "crem": "cream", "cram": "cream", "gel": "gel", "jel": "gel",
    "ointment": "ointment", "oint": "ointment", "oimtment": "ointment", "ointemint": "ointment", "lotion": "lotion",
    "drop": "drops", "drops": "drops", "dps": "drops",
    "eye drop": "eye drops", "eye drops": "eye drops", "eye dropa": "eye drops",
    "ear drop": "ear drops", "ear drops": "ear drops",
    "nasal drop": "nasal drops", "nasal drops": "nasal drops", "nasel drops": "nasal drops", "nose drops": "nasal drops", "nos edrop": "nasal drops",
    "oral drop": "oral drops", "oral drops": "oral drops",
    "spray": "spray", "spary": "spray", "sprayer": "spray",
    "nasal spray": "nasal spray", "nasel spray": "nasal spray", "nose spray": "nasal spray",
    "suspension": "suspension", "susp": "suspension", "suspention": "suspension",
    "solution": "solution", "sol": "solution",
    "injection": "injection", "injecion": "injection", "ingectable": "injection",
    "injectable solution": "injectable solution",
    "supp": "suppository", "supp.": "suppository", "suppository": "suppository", "suppositories": "suppository", "supositry": "suppository", "suppsitories": "suppository",
    "vag supp": "vaginal suppository", "vaginal supp": "vaginal suppository", "vaginal suppository": "vaginal suppository",
    "sachet": "sachet", "sachets": "sachet", "effervescent sachet": "effervescent sachet", "effervescent sachets": "effervescent sachet",
    "eff tabs": "effervescent tablet", "effervescent tablet": "effervescent tablet",
    "odf": "oral dispersible film", "oral disbersible film": "oral dispersible film", "oral dispersible film (odf)": "oral dispersible film", "oral dispersible film odf": "oral dispersible film", "oral dispersible film": "oral dispersible film",
    "inhaler": "inhaler", "inhalar": "inhaler", "gummy": "gummy", "gummies": "gummy",
    "patch": "patch", "shampoo": "shampoo", "soap": "soap", "cleanser": "cleanser", "mouth wash": "mouth wash",
    "vaginal wash": "vaginal wash", "vaginal douche": "vaginal douche", "powder": "powder", "granules": "granules", "lozenge": "lozenge",
}
FORM_WRONG_FIELD = {"im", "oral", "topical", "iv. infusion", "iv infusion"}
FORM_MIXED_RE = re.compile(r"\b(take|morning|evening|before bed|after meal|washing)\b|gelwashing")
FORM_UNCLEAR = {"o", "tan", "tap", "batches", "disks", "oil replacement", "powder solution"}

FREQ_ONCE_DAILY = {
    "once daily", "once dialy", "omce daily", "ince daily", "once daliy", "once daly", "once daialy",
    "once dailt", "once dauily", "once saily", "once. daily", "one daily", "take once daily", "every day",
}
FREQ_TWICE_DAILY = {
    "twice daily", "twice a day", "2 times daily", "2 times a day", "2 time daily", "twice aday",
    "teice daily", "twice daaily", "twice daily,morning and evening",
}
FREQ_THREE_DAILY = {
    "three times daily", "3 times daily", "3times daily", "3 time daily", "3 times a day", "three times a day",
    "three time daily", "three time a day", "three times per day", "tree times daily", "three tomes daily",
}
FREQ_AS_NEEDED = {"as needed", "when needed", "when required", "when necessary", "when need"}
FREQ_OTHER_DAY = {"day after day", "day by day", "day after another", "every other day", "once day after day"}
FREQ_WRONG_FIELD = {"im", "syrup"}
FREQ_INCOMPLETE = {"three times", "3 times", "4 times", "5 times", "every 13", "every 3", "every 4 times", "once", "weekly", "monthly", "daily"}
DOSE_TOKEN_RE = re.compile(r"\b(?:\d+(?:\.\d+)?|one|two|three|half|1/2)\s*(?:tablets?|capsules?|caps?|sprays?|units?|drops?|sachets?|ampoules?|amps?|cm)\b")
DURATION_IN_FREQ_RE = re.compile(r"\bfor\s+(?:\d+|one|two|three|four|five|six|seven|a)\s*(?:minutes?|hours?|days?|weeks?|months?|years?|mins?|hrs?|wks?)\b")
ROUTE_IN_FREQ_RE = re.compile(r"\b(?:intramuscular|by mouth|in mouth|oral|topical|nasal|vaginal|rectal)\b")
INSTRUCTION_FREQ_RE = re.compile(r"\b(?:apply|moisturize|during shower|before exposure|leave it on|gently rub)\b")
COMPLEX_RE = re.compile(r"\b(?:then|followed by|taper|repeat(?:ed)?|day after day then)\b|\+")

DURATION_WRONG_RE = re.compile(r"^(?:once|twice|three|3)\s+(?:daily|times?|time)|^every\s+\d+\s*(?:hours?|hrs?|days?)$")
DURATION_QUANTITY_RE = re.compile(r"\b\d+\s*(?:ampoules?|amps?|tablets?|capsules?)\b")
DURATION_MIXED_RE = re.compile(r"\b(?:tablet|capsule|drops?|cm)\b.*\b(?:daily|every|times?)\b")
DURATION_COMPLEX_RE = re.compile(r"\b(?:then|repeated|repeat after|from .+ to|every month)\b|\+")
DURATION_TIMING_RE = re.compile(r"\b(?:after ?breakfast|during period|difference)\b")
DURATION_INCOMPLETE_RE = re.compile(r"^(?:for|every)\s+(?:months?|weeks?|hours?|days?)$")

LONG_THRESHOLDS = {
    "route_of_administration": (4, 35),
    "dosage_form": (5, 45),
    "frequency": (12, 80),
    "duration": (8, 60),
}


def match_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def is_missing(value: Any) -> bool:
    return value is None or match_text(value) in MISSING_VALUES


def make_result(value: Any, normalized: str | None = None, kind: str | None = None, error: str | None = None) -> dict[str, Any]:
    return {"value": value if normalized is None else normalized, "normalization_type": kind, "error_type": error}


def common_surface_kind(original: Any, normalized: str, semantic_kind: str) -> str:
    text = str(original)
    if text.strip().lower() == normalized and text != normalized:
        return "case_normalized" if text.strip() == text else "whitespace_normalized"
    return semantic_kind


def too_long(field: str, text: str) -> bool:
    words, chars = LONG_THRESHOLDS[field]
    return len(text.split()) > words or len(text) > chars


def normalize_route(value: Any) -> dict[str, Any]:
    if is_missing(value):
        return make_result(value, "missing", "missing_value_normalized")
    text = match_text(value)
    if text in ROUTE_MULTIPLE:
        return make_result(value, error="multiple_route_options")
    if text in ROUTE_AMBIGUOUS:
        return make_result(value, error="ambiguous_or_clinically_sensitive_route")
    if text in ROUTE_WRONG_FIELD:
        return make_result(value, error="possible_value_in_wrong_field")
    if too_long("route_of_administration", text):
        return make_result(value, error="long_field_possible_mixed_instruction")
    if text in ROUTE_MAP:
        normalized = ROUTE_MAP[text]
        return make_result(value, normalized, common_surface_kind(value, normalized, "spelling_normalized"))
    return make_result(value, error="unrecognized_value")


def normalize_form(value: Any) -> dict[str, Any]:
    if is_missing(value):
        return make_result(value, "missing", "missing_value_normalized")
    text = match_text(value)
    if text in FORM_WRONG_FIELD:
        return make_result(value, error="possible_value_in_wrong_field")
    if FORM_MIXED_RE.search(text):
        return make_result(value, error="mixed_dose_or_instruction_in_dosage_form")
    if too_long("dosage_form", text):
        return make_result(value, error="long_field_possible_mixed_instruction")
    if text in FORM_UNCLEAR:
        return make_result(value, error="unrecognized_value")
    if text in FORM_MAP:
        normalized = FORM_MAP[text]
        kind = "abbreviation_normalized" if text in {"tab", "tabs", "cap", "caps", "amp", "amp.", "supp", "supp.", "susp", "sol", "odf", "dps"} else "spelling_normalized"
        return make_result(value, normalized, common_surface_kind(value, normalized, kind))
    return make_result(value, error="unrecognized_value")


def number_value(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    return NUMBER_WORDS.get(token)


def canonical_unit(unit: str, number: int) -> str:
    plural = TIME_UNITS[unit]
    return plural[:-1] if number == 1 else plural


def normalize_frequency(value: Any) -> dict[str, Any]:
    if is_missing(value):
        return make_result(value, "missing", "missing_value_normalized")
    text = match_text(value)
    if text in FREQ_WRONG_FIELD:
        return make_result(value, error="possible_value_in_wrong_field")
    if COMPLEX_RE.search(text):
        return make_result(value, error="complex_or_tapered_regimen")
    has_dose = bool(DOSE_TOKEN_RE.search(text))
    has_duration = bool(DURATION_IN_FREQ_RE.search(text))
    has_route = bool(ROUTE_IN_FREQ_RE.search(text))
    if has_dose and has_duration:
        return make_result(value, error="mixed_dose_frequency_duration")
    if has_dose:
        return make_result(value, error="mixed_dose_frequency")
    if has_duration:
        return make_result(value, error="mixed_frequency_duration")
    if has_route:
        return make_result(value, error="mixed_route_frequency")
    if INSTRUCTION_FREQ_RE.search(text):
        return make_result(value, error="instruction_text_in_structured_field")
    if too_long("frequency", text):
        return make_result(value, error="long_field_possible_mixed_instruction")
    if text in FREQ_INCOMPLETE:
        return make_result(value, error="incomplete_frequency")
    if text.startswith("when ") and text not in FREQ_AS_NEEDED:
        return make_result(value, error="condition_embedded_in_frequency")
    if text in FREQ_ONCE_DAILY:
        return make_result(value, "once daily", common_surface_kind(value, "once daily", "frequency_times_per_day_normalized"))
    if text in FREQ_TWICE_DAILY:
        return make_result(value, "twice daily", common_surface_kind(value, "twice daily", "frequency_times_per_day_normalized"))
    if text in FREQ_THREE_DAILY:
        return make_result(value, "3 times daily", common_surface_kind(value, "3 times daily", "frequency_times_per_day_normalized"))
    if text in FREQ_AS_NEEDED:
        return make_result(value, "as needed", common_surface_kind(value, "as needed", "spelling_normalized"))
    if text in FREQ_OTHER_DAY:
        return make_result(value, "every other day", common_surface_kind(value, "every other day", "frequency_interval_normalized"))
    if text in {"once only", "now only", "once weekly", "twice weekly", "once monthly"}:
        return make_result(value, text, common_surface_kind(value, text, "case_normalized"))

    cleaned = re.sub(r"^(?:avery|evey|evwery|ever)\b", "every", text)
    cleaned = re.sub(r"^every(?=\d)", "every ", cleaned)
    cleaned = re.sub(r"(?<=\d)(?=[a-z])", " ", cleaned)
    interval = re.fullmatch(r"(once\s+)?every\s+(\d+|[a-z]+)\s+(min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days|wk|wks|week|weeks|mo|month|months)", cleaned)
    if interval:
        prefix, number_token, unit = interval.groups()
        number = number_value(number_token)
        if number is None:
            return make_result(value, error="ambiguous_number_or_unit")
        normalized = f"{'once every ' if prefix else 'every '}{number} {canonical_unit(unit, number)}"
        return make_result(value, normalized, "frequency_interval_normalized")

    times = re.fullmatch(r"(\d+|[a-z]+)\s+times?\s+(?:daily|a day|per day)", text)
    if times:
        number = number_value(times.group(1))
        if number is None:
            return make_result(value, error="ambiguous_number_or_unit")
        normalized = "once daily" if number == 1 else "twice daily" if number == 2 else f"{number} times daily"
        return make_result(value, normalized, "frequency_times_per_day_normalized")

    weekly = re.fullmatch(r"(\d+)(?:\s*times)?\s*/?\s*(?:a\s+)?week(?:ly)?", text)
    if weekly:
        number = int(weekly.group(1))
        normalized = "once weekly" if number == 1 else "twice weekly" if number == 2 else f"{number} times weekly"
        return make_result(value, normalized, "frequency_weekly_monthly_normalized")
    range_weekly = re.fullmatch(r"(\d+\s*-\s*\d+)\s*/?\s*(?:a\s+)?week", text)
    if range_weekly:
        normalized = re.sub(r"\s+", "", range_weekly.group(1)) + " times weekly"
        return make_result(value, normalized, "frequency_weekly_monthly_normalized")
    weekly_words = {"once a week": "once weekly", "once every week": "once weekly", "once/week": "once weekly", "twice a week": "twice weekly", "3 times / week": "3 times weekly", "3 times a week": "3 times weekly"}
    if text in weekly_words:
        return make_result(value, weekly_words[text], "frequency_weekly_monthly_normalized")
    monthly = re.fullmatch(r"(\d+)\s*/\s*month", text)
    if monthly:
        number = int(monthly.group(1))
        normalized = "once monthly" if number == 1 else f"{number} times monthly"
        return make_result(value, normalized, "frequency_weekly_monthly_normalized")
    monthly_words = {"once every month": "once monthly", "once in month": "once monthly", "once monthely": "once monthly", "every month": "once monthly"}
    if text in monthly_words:
        return make_result(value, monthly_words[text], "frequency_weekly_monthly_normalized")
    return make_result(value, error="unrecognized_value")


def normalize_duration(value: Any) -> dict[str, Any]:
    if is_missing(value):
        return make_result(value, "missing", "missing_value_normalized")
    text = match_text(value)
    if DURATION_COMPLEX_RE.search(text):
        return make_result(value, error="complex_duration_schedule")
    if DURATION_MIXED_RE.search(text):
        return make_result(value, error="mixed_dose_frequency_duration")
    if DURATION_QUANTITY_RE.search(text):
        return make_result(value, error="quantity_in_duration_field")
    if DURATION_WRONG_RE.search(text):
        return make_result(value, error="possible_value_in_wrong_field")
    if DURATION_TIMING_RE.search(text):
        return make_result(value, error="timing_or_condition_in_duration_field")
    if too_long("duration", text):
        return make_result(value, error="long_field_possible_mixed_instruction")
    if DURATION_INCOMPLETE_RE.fullmatch(text) or text in {"for month", "for week", "for monthe"}:
        return make_result(value, error="incomplete_duration")
    indefinite = {"lifetime": "lifetime", "continuously": "continuous", "continuous": "continuous", "till the next visit": "until next visit", "until next visit": "until next visit", "as needed": "as needed"}
    if text in indefinite:
        normalized = indefinite[text]
        return make_result(value, normalized, common_surface_kind(value, normalized, "spelling_normalized"))

    cleaned = text.replace("3o days", "30 days")
    cleaned = re.sub(r"(?<=\d)(?=[a-z])", " ", cleaned)
    duration = re.fullmatch(r"(?:for\s+)?(\d+|[a-z]+)(?:\s*-\s*(\d+|[a-z]+))?\s+(min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days|wk|wks|week|weeks|mo|month|months|monthe|yr|year|years|minths|wees|hourse)", cleaned)
    if duration:
        first_token, second_token, unit = duration.groups()
        first = number_value(first_token)
        second = number_value(second_token) if second_token else None
        if first is None or (second_token and second is None):
            return make_result(value, error="ambiguous_number_or_unit")
        number_text = f"{first}-{second}" if second is not None else str(first)
        agreement_number = second if second is not None else first
        normalized = f"for {number_text} {canonical_unit(unit, agreement_number)}"
        return make_result(value, normalized, "duration_number_unit_normalized")
    return make_result(value, error="unrecognized_value")


NORMALIZERS: dict[str, Callable[[Any], dict[str, Any]]] = {
    "route_of_administration": normalize_route,
    "dosage_form": normalize_form,
    "frequency": normalize_frequency,
    "duration": normalize_duration,
}


def normalize_medication_name(value: Any) -> Any:
    if value is None:
        return None
    text = re.sub(r"[-_]", " ", str(value).strip().lower())
    return re.sub(r"\s+", " ", text).strip() or None


def normalize_basic_field(value: Any) -> Any:
    """Apply the lightweight normalizer without changing meaningful punctuation."""
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value).strip().lower())
    return None if text in MISSING_VALUES else text


def normalize_dose(value: Any) -> Any:
    """Normalize dose surface text and separate numbers from recognized units."""
    text = normalize_basic_field(value)
    if text is None:
        return None
    return DOSE_UNIT_RE.sub(" ", text)


def normalize_special_instructions(value: Any) -> Any:
    if is_missing(value):
        return "missing"
    text = re.sub(r"\s+", " ", str(value).strip())
    return re.sub(r"\s+([,.;:])", r"\1", text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="JSON file or annotation directory; repeat as needed")
    parser.add_argument("--output-dir", type=Path, required=True, help="new output directory; must not exist")
    return parser.parse_args()


def collect_files(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for value in inputs:
        source = value.expanduser().resolve()
        if source.is_file():
            files.append(source)
        elif source.is_dir():
            ignored = {
                "normalization_report.json",
                "normalization_summary.json",
                "summary.json",
                "annotation_duplicates.json",
                "image_duplicates.json",
                "image_manifest.json",
                "invalid_annotation_records.json",
                "missing_images.json",
            }
            files.extend(
                sorted(
                    path
                    for path in source.glob("*.json")
                    if path.name not in ignored
                )
            )
        else:
            raise RuntimeError(f"Input not found: {source}")
    files = list(dict.fromkeys(files))
    if not files:
        raise RuntimeError("No input JSON files found")
    by_name: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        by_name[path.name].append(path)
    collisions = {name: paths for name, paths in by_name.items() if len(paths) > 1}
    if collisions:
        raise RuntimeError("Output filename collision: " + ", ".join(collisions))
    return files


def jsonl_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def process_file(source: Path, destination: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RuntimeError(f"Expected JSON array in {source}")
    events: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []
    medications_count = 0
    for record_index, record in enumerate(data):
        if not isinstance(record, dict) or not isinstance(record.get("medications"), list):
            raise RuntimeError(f"Invalid record {record_index} in {source}")
        case_id = record.get("image_filename") or f"{source.name}:{record_index}"
        for medication_index, medication in enumerate(record["medications"]):
            if not isinstance(medication, dict):
                raise RuntimeError(f"Invalid medication {medication_index} in {case_id}")
            medications_count += 1
            medication_id = f"{case_id}#medication_{medication_index + 1}"
            for field in TARGET_FIELDS:
                if field not in medication:
                    continue
                original = medication[field]
                result = NORMALIZERS[field](original)
                context = {"source_file": str(source), "case_id": case_id, "medication_id": medication_id, "field": field, "original_value": original}
                if result["error_type"]:
                    flags.append({**context, "error_type": result["error_type"], "severity": "review"})
                    continue
                normalized = result["value"]
                medication[field] = normalized
                if original != normalized:
                    events.append({**context, "normalized_value": normalized, "normalization_type": result["normalization_type"]})

            if "medication_name" in medication:
                original = medication["medication_name"]
                normalized = normalize_medication_name(original)
                medication["medication_name"] = normalized
                if original != normalized:
                    events.append({"source_file": str(source), "case_id": case_id, "medication_id": medication_id, "field": "medication_name", "original_value": original, "normalized_value": normalized, "normalization_type": "case_normalized"})
            for field in BASIC_FIELDS:
                if field not in medication:
                    continue
                original = medication[field]
                normalized = normalize_basic_field(original)
                medication[field] = normalized
                if original != normalized:
                    events.append({"source_file": str(source), "case_id": case_id, "medication_id": medication_id, "field": field, "original_value": original, "normalized_value": normalized, "normalization_type": "case_normalized" if str(original).strip() == str(original) else "whitespace_normalized"})
            if "dose" in medication:
                original = medication["dose"]
                basic = normalize_basic_field(original)
                normalized = normalize_dose(original)
                medication["dose"] = normalized
                if original != normalized:
                    if normalized is None:
                        normalization_type = "missing_value_normalized"
                    elif basic != normalized:
                        normalization_type = "dose_unit_spacing_normalized"
                    else:
                        normalization_type = (
                            "case_normalized"
                            if str(original).strip() == str(original)
                            else "whitespace_normalized"
                        )
                    events.append({
                        "source_file": str(source),
                        "case_id": case_id,
                        "medication_id": medication_id,
                        "field": "dose",
                        "original_value": original,
                        "normalized_value": normalized,
                        "normalization_type": normalization_type,
                    })
            if "special_instructions" in medication:
                original = medication["special_instructions"]
                normalized = normalize_special_instructions(original)
                medication["special_instructions"] = normalized
                if original != normalized:
                    events.append({"source_file": str(source), "case_id": case_id, "medication_id": medication_id, "field": "special_instructions", "original_value": original, "normalized_value": normalized, "normalization_type": "whitespace_normalized" if normalized != "missing" else "missing_value_normalized"})

    destination.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"source": str(source), "output": destination.name, "records": len(data), "medications": medications_count, "normalizations": len(events), "flags": len(flags)}, events, flags


def main() -> int:
    args = parse_args()
    sources = collect_files(args.input)
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        print(f"ERROR: output directory exists: {output}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    try:
        results = [process_file(source, temporary / source.name) for source in sources]
        summaries = [result[0] for result in results]
        events = [row for result in results for row in result[1]]
        flags = [row for result in results for row in result[2]]
        jsonl_write(temporary / "normalization_events.jsonl", events)
        jsonl_write(temporary / "normalization_flags.jsonl", flags)
        summary = {
            "output_directory": str(output),
            "files": len(sources),
            "records": sum(item["records"] for item in summaries),
            "medications": sum(item["medications"] for item in summaries),
            "normalizations": len(events),
            "flags": len(flags),
            "normalizations_by_field": dict(Counter(row["field"] for row in events)),
            "normalizations_by_type": dict(Counter(row["normalization_type"] for row in events)),
            "flags_by_field": dict(Counter(row["field"] for row in flags)),
            "flags_by_error_type": dict(Counter(row["error_type"] for row in flags)),
            "file_details": summaries,
        }
        (temporary / "normalization_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.rename(output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())