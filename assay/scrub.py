"""Redact obvious identifiers before anything is stored. Patterns are deliberately conservative:
a missed redaction is worse than an over-eager one in a trace store."""
from __future__ import annotations

import re

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE = re.compile(r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)")
DOB = re.compile(r"\b(?:DOB|date of birth)\s*:?\s*\d{1,4}[/-]\d{1,2}[/-]\d{1,4}", re.I)
MRN = re.compile(r"\b(?:MRN|member id|member)\s*[:#]?\s*[A-Z0-9-]{5,}\b", re.I)
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
SECRET = re.compile(r"\b(?:sk|pk|api|key|tok)[-_][A-Za-z0-9_-]{16,}\b")


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def scrub(text: str | None, names: tuple[str, ...] = ()) -> str | None:
    if text is None:
        return None
    text = EMAIL.sub("[email]", text)
    text = SSN.sub("[ssn]", text)
    text = DOB.sub("[dob]", text)
    text = MRN.sub("[member-id]", text)
    text = SECRET.sub("[secret]", text)
    text = CARD.sub(lambda m: "[card]" if luhn_ok(re.sub(r"\D", "", m[0])) else m[0], text)
    text = PHONE.sub("[phone]", text)
    for n in names:
        if n:
            text = re.sub(re.escape(n), "[name]", text, flags=re.I)
    return text
