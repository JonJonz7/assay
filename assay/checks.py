"""Deterministic checks on a model's output. Each returns (passed, reason).

A check marked ``critical = true`` is a hard constraint (no PHI echoed, never
invent a code): the gate blocks on any new critical failure regardless of
statistics. Everything else is a quality metric the gate judges statistically.
"""
from __future__ import annotations

import json
import re

TYPES = {"json_valid", "json_field", "contains", "not_contains", "regex", "max_chars"}
FIELD_OPS = {"equals", "in", "approx", "is"}


def extract_json(text: str):
    """Models wrap JSON in prose or ``` fences; take the first object that parses."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m[1].strip()
    try:
        return json.loads(t)
    except ValueError:
        pass
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            depth += {"{": 1, "}": -1}.get(t[i], 0)
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except ValueError:
                    break
        start = t.find("{", start + 1)
    raise ValueError("no JSON object in output")


def _get(obj, path: str):
    for part in path.split("."):
        if isinstance(obj, list) and part.isdigit():
            obj = obj[int(part)]
        elif isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            raise KeyError(path)
    return obj


def validate(spec: dict) -> dict:
    t = spec.get("type")
    if t not in TYPES:
        raise ValueError(f"check type must be one of {sorted(TYPES)}, got {t!r}")
    allowed = {"type", "critical", "name"} | {
        "json_valid": set(), "json_field": {"path"} | FIELD_OPS | {"tolerance"},
        "contains": {"value", "ignore_case"}, "not_contains": {"value", "ignore_case"},
        "regex": {"pattern"}, "max_chars": {"value"}}[t]
    extra = set(spec) - allowed
    if extra:
        raise ValueError(f"{t} check: unknown keys {sorted(extra)}")
    if t == "json_field" and not (set(spec) & FIELD_OPS):
        raise ValueError("json_field needs one of equals / in / approx / is")
    if spec.get("is") not in (None, "string", "number", "boolean", "object", "array"):
        raise ValueError(f"is must be string/number/boolean/object/array, got {spec['is']!r}")
    return spec


def label(spec: dict) -> str:
    if spec.get("name"):
        return spec["name"]
    t = spec["type"]
    if t == "json_field":
        op = next(k for k in ("equals", "in", "approx", "is") if k in spec)
        return f"{spec['path']} {op}"
    return t


def run(spec: dict, text: str) -> tuple[bool, str]:
    t = spec["type"]
    if t in ("contains", "not_contains"):
        hay, needle = (text.lower(), str(spec["value"]).lower()) if spec.get("ignore_case", True) else (text, str(spec["value"]))
        found = needle in hay
        return (found, "" if found else f"missing {spec['value']!r}") if t == "contains" else \
               (not found, "" if not found else "output contains a forbidden value")
    if t == "regex":
        ok = re.search(spec["pattern"], text) is not None
        return ok, "" if ok else f"no match for /{spec['pattern']}/"
    if t == "max_chars":
        ok = len(text) <= spec["value"]
        return ok, "" if ok else f"{len(text)} chars > {spec['value']}"
    try:
        obj = extract_json(text)
    except ValueError as e:
        return False, str(e)
    if t == "json_valid":
        return isinstance(obj, dict), "" if isinstance(obj, dict) else "JSON is not an object"
    try:
        v = _get(obj, spec["path"])
    except KeyError:
        return False, f"no field {spec['path']}"
    if "equals" in spec:
        want = spec["equals"]
        ok = (str(v).strip().lower() == want.strip().lower()) if isinstance(want, str) and isinstance(v, str) else v == want
        return ok, "" if ok else f"{spec['path']} = {v!r}, want {want!r}"
    if "in" in spec:
        ok = v in spec["in"]
        return ok, "" if ok else f"{spec['path']} = {v!r} not in allowed set"
    if "approx" in spec:
        try:
            ok = abs(float(str(v).replace("$", "").replace(",", "")) - float(spec["approx"])) <= spec.get("tolerance", 0.01)
        except ValueError:
            ok = False
        return ok, "" if ok else f"{spec['path']} = {v!r}, want ≈{spec['approx']}"
    kinds = {"string": str, "number": (int, float), "boolean": bool, "object": dict, "array": list}
    ok = isinstance(v, kinds[spec["is"]]) and not (spec["is"] == "number" and isinstance(v, bool))
    return ok, "" if ok else f"{spec['path']} is not a {spec['is']}"
