"""Programmatic grading: find each gold value in the agent's answer text.

Numbers are pulled out of the prose ("$26,424", "12.8%", "4.41", "$26.4k") and a gold
value passes if any number in the answer is within its tolerance. Text values (a name,
a weekday) pass if they appear, case-insensitively.
"""
from __future__ import annotations

import re
from decimal import Decimal

TOLERANCE_TEXT = ("money within 0.3% (min 1 cent); pct within 0.15 points; count exact; "
                  "hours within 0.5; minutes within 1.5 (\"98 min\", \"1h 38m\" and \"1.63 hours\" all count); "
                  "score within 0.01; nps within 0.6 points; text must appear.")

# "1 hour 38 minutes", "1h 38m", "1 hr and 38 min", "1.6 hours"
DURATION = re.compile(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b(?:,?\s*(?:and\s*)?(\d+)\s*(?:minutes?|mins?|m)\b)?",
                      re.IGNORECASE)
NUMBER = re.compile(r"(?<![\w.])-?\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s?([kKmM])?(?![\w])")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUMBER.finditer(text):
        whole, frac, suffix = m.group(1), m.group(2) or "", m.group(3)
        value = float(whole.replace(",", "") + frac)
        if suffix:
            value *= 1_000 if suffix.lower() == "k" else 1_000_000
        if m.group(0).lstrip().startswith("-"):
            value = -value
        out.append(value)
    return out


def minutes_in(text: str) -> list[float]:
    """Candidate durations in minutes: every bare number, plus hour-based phrasings converted."""
    out = numbers_in(text)
    for m in DURATION.finditer(text):
        out.append(float(m.group(1)) * 60 + float(m.group(2) or 0))
    return out


def matches(kind: str, gold, candidate) -> bool:
    """Is candidate (a number, or a string for text) an acceptable rendering of gold?"""
    if candidate is None:
        return False
    if kind == "text":
        return str(gold).lower() in str(candidate).lower()
    g, x = float(gold if not isinstance(gold, Decimal) else float(gold)), float(candidate)
    if kind == "money":
        return abs(x - g) <= max(0.01, 0.003 * abs(g))
    if kind == "pct":
        return abs(x - g) <= 0.15
    if kind == "count":
        return round(x) == round(g) and abs(x - round(x)) < 1e-9
    if kind == "hours":
        return abs(x - g) <= 0.5
    if kind == "minutes":
        return abs(x - g) <= 1.5
    if kind == "score":
        return abs(x - g) <= 0.01
    if kind == "nps":
        return abs(x - g) <= 0.6
    raise ValueError(f"unknown value kind {kind!r}")


def grade_values(answer: str, gold: dict, kinds: dict[str, str]) -> dict[str, bool]:
    """Per gold column: does the answer contain an acceptable value?"""
    nums, mins = numbers_in(answer), minutes_in(answer)
    result = {}
    for col, g in gold.items():
        kind = kinds[col]
        if kind == "text":
            result[col] = matches("text", g, answer)
        else:
            result[col] = any(matches(kind, g, n) for n in (mins if kind == "minutes" else nums))
    return result
