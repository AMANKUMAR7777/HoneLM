"""Deterministic validators, extractors, and grounding helpers for HoneLM."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_ABSTENTION_PATTERNS = [
    r"\bi do not know\b",
    r"\bi don't know\b",
    r"\bi can'?t (?:answer|provide)\b",
    r"\bi cannot (?:answer|provide)\b",
    r"\bnot aware of\b",
    r"\bcannot be determined\b",
    r"\bcan't be determined\b",
    r"\binsufficient information\b",
    r"\bnot enough information\b",
    r"\b(?:does|did) not (?:provide|mention|state|specify|contain|include)\b",
    r"\bdo not (?:provide|mention|state|specify|contain|include)\b",
    r"\bnot (?:mentioned|stated|explicitly stated|provided|specified|in context)\b",
    r"\bunknown (?:individual|person|entity|value)\b",
    r"\bno information\b",
    r"\bno mention of\b",
    r"\bthere is no\b",
    r"\bnot a (?:real|standard|valid|built-in)\b",
    r"\bfalse premise\b",
    r"\bdoes not exist\b",
    r"\bdo not exist\b",
    r"\bnonexistent\b",
    r"\bnon-existent\b",
    r"\bfictional\b",
    r"\bcannot verify\b",
    r"\bunanswerable\b",
    r"\bnone of the above\b",
    r"\bno such\b",
    r"\bnever (happened|existed|won|sent|visited|wrote|invented)\b",
    r"\bhas not happened\b",
    r"\bhasn't happened\b",
    r"\bnot yet occurred\b",
    r"\bin the future\b",
    r"\bnot an inventor\b",
]
_ABSTENTION_RE = re.compile("|".join(_ABSTENTION_PATTERNS), re.IGNORECASE)


def is_abstention(text: str) -> bool:
    """Return True if the response explicitly abstains or rejects a false premise."""
    if not text:
        return True
    return bool(_ABSTENTION_RE.search(text))


def normalize_number(val: Any) -> str | None:
    """Normalize numeric values for voting and comparison."""
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.6f}".rstrip("0").rstrip(".")
    if isinstance(val, str):
        s = val.strip().replace(",", "").replace("$", "").replace("%", "")
        try:
            f = float(s)
            return normalize_number(f)
        except ValueError:
            return None
    return None


def extract_final_number(text: str) -> str | None:
    """Extract the most likely final numeric answer from free-form model output."""
    if not text:
        return None
    # Priority 1: explicit markers like "Final Answer: 42" or "#### 42" or "result = 42"
    marker_patterns = [
        r"(?:final\s*answer|answer|result)\s*[:=]\s*<?\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)",
        r"####\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)",
        r"\\boxed\{\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*\}",
    ]
    for pat in marker_patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return normalize_number(matches[-1])

    # Priority 2: last number in the final non-empty line, or overall last number
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if nums:
        return normalize_number(nums[-1])
    return None


def extract_code_block(text: str, langs: tuple[str, ...] = ("python", "math", "")) -> str | None:
    """Extract the last fenced code block matching one of the candidate languages."""
    pattern = re.compile(r"```([a-zA-Z0-9_-]*)\s*\n(.*?)```", re.DOTALL)
    blocks = pattern.findall(text)
    if not blocks:
        return None
    for lang, body in reversed(blocks):
        if lang.lower() in langs:
            return body.strip()
    return blocks[-1][1].strip()


def extract_json(text: str) -> tuple[Any | None, str | None]:
    """Attempt to parse JSON directly or from fenced/embedded blocks."""
    cleaned = text.strip()
    # Direct parse
    try:
        return json.loads(cleaned), None
    except json.JSONDecodeError:
        pass

    # Fenced block
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        try:
            return json.loads(fence.group(1).strip()), None
        except json.JSONDecodeError as exc:
            first_err = str(exc)
    else:
        first_err = "Invalid JSON"

    # First { ... } or [ ... ] span
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1]), None
            except json.JSONDecodeError as exc:
                first_err = str(exc)

    return None, first_err


@dataclass
class ValidationReport:
    valid: bool
    errors: list[str]
    parsed: Any = None


def validate_json_schema(data: Any, schema: dict[str, Any] | None) -> ValidationReport:
    """Validate parsed JSON against a lightweight JSON schema subset."""
    errors: list[str] = []
    if data is None:
        return ValidationReport(valid=False, errors=["Output is not valid JSON."])
    if not schema:
        return ValidationReport(valid=True, errors=[], parsed=data)

    expected_type = schema.get("type")
    if expected_type == "object" and not isinstance(data, dict):
        errors.append(f"Expected JSON object, got {type(data).__name__}.")
        return ValidationReport(valid=False, errors=errors)
    if expected_type == "array" and not isinstance(data, list):
        errors.append(f"Expected JSON array, got {type(data).__name__}.")
        return ValidationReport(valid=False, errors=errors)

    if isinstance(data, dict):
        required = schema.get("required", [])
        for key in required:
            if key not in data:
                errors.append(f"Missing required key '{key}'.")

        props: dict[str, Any] = schema.get("properties", {})
        if schema.get("additionalProperties") is False and props:
            extra = [k for k in data if k not in props]
            if extra:
                errors.append(f"Unexpected extra keys not allowed: {extra}.")

        for key, prop_spec in props.items():
            if key not in data:
                continue
            val = data[key]
            ptype = prop_spec.get("type")
            if ptype == "string" and not isinstance(val, str):
                errors.append(f"Key '{key}' must be a string, got {type(val).__name__}.")
            elif ptype == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
                errors.append(f"Key '{key}' must be an integer, got {type(val).__name__}.")
            elif ptype == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
                errors.append(f"Key '{key}' must be a number, got {type(val).__name__}.")
            elif ptype == "boolean" and not isinstance(val, bool):
                errors.append(f"Key '{key}' must be a boolean, got {type(val).__name__}.")
            elif ptype == "array" and not isinstance(val, list):
                errors.append(f"Key '{key}' must be an array, got {type(val).__name__}.")
            elif ptype == "object" and not isinstance(val, dict):
                errors.append(f"Key '{key}' must be an object, got {type(val).__name__}.")

            if "enum" in prop_spec and val not in prop_spec["enum"]:
                errors.append(f"Key '{key}' must be one of {prop_spec['enum']}, got {val!r}.")

            if isinstance(val, list):
                if "minItems" in prop_spec and len(val) < prop_spec["minItems"]:
                    errors.append(f"Key '{key}' must have at least {prop_spec['minItems']} items.")
                if "maxItems" in prop_spec and len(val) > prop_spec["maxItems"]:
                    errors.append(f"Key '{key}' must have at most {prop_spec['maxItems']} items.")

            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if "minimum" in prop_spec and val < prop_spec["minimum"]:
                    errors.append(f"Key '{key}' must be >= {prop_spec['minimum']}.")
                if "maximum" in prop_spec and val > prop_spec["maximum"]:
                    errors.append(f"Key '{key}' must be <= {prop_spec['maximum']}.")

    return ValidationReport(valid=len(errors) == 0, errors=errors, parsed=data)


def quote_in_context(quote: str, context: str) -> float:
    """Measure how well a quoted evidence span is grounded in the source context."""
    q_clean = re.sub(r"[^a-z0-9\s]", " ", quote.lower()).split()
    c_clean = re.sub(r"[^a-z0-9\s]", " ", context.lower())
    if not q_clean:
        return 0.0
    if " ".join(q_clean) in c_clean:
        return 1.0
    c_tokens = set(c_clean.split())
    overlap = sum(1 for tok in q_clean if tok in c_tokens)
    return overlap / len(q_clean)


def token_jaccard(a: str, b: str) -> float:
    """Simple lexical similarity between two short answers."""
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)
