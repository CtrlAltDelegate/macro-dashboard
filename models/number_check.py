"""Does a piece of AI text use only numbers it was given? Reusable: pass the text and whatever data the AI saw."""
from __future__ import annotations

import re
from typing import Any

# A leading minus counts only at the start of a number ("-8%"), not in a range or a date ("25-50", "2027-01-27")
_NUMBER = re.compile(r"(?<![\d.,])(?:(?<![\w)])[-\u2212](?=\d))?\d+(?:,\d{3})*(?:\.\d+)?")
_COUNT = "one|two|three|four|five|six|seven|eight|nine|ten"
# Odds in words would slip past a check on digits
_WORDS = re.compile(rf"\b(?:(?:{_COUNT}) (?:in|out of) (?:{_COUNT}|a hundred)|(?:one|two|three)[- ](?:thirds?|quarters?|fourths?|fifths?)|"
                    r"half (?:the )?(?:chance|odds|time)|coin[- ](?:flip|toss)|fifty[- ]fifty|"
                    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ]\w+)? percent)\b", re.IGNORECASE)


def _numbers(text: str) -> list[tuple[str, float]]:
    return [(m, float(m.replace(",", "").replace("\u2212", "-"))) for m in _NUMBER.findall(text)]


def supplied_numbers(data: Any) -> set[float]:
    """Every number in nested data, including those inside its text and labels."""
    if isinstance(data, bool) or data is None:
        return set()
    if isinstance(data, (int, float)):
        return {float(data)}
    if isinstance(data, dict):
        return set().union(*(supplied_numbers(k) | supplied_numbers(v) for k, v in data.items()))
    if isinstance(data, (list, tuple, set)):
        return set().union(*(supplied_numbers(v) for v in data))
    return {value for _, value in _numbers(str(data))}


def unsupported_numbers(text: str, data: Any) -> list[str]:
    """The numbers in `text` that match nothing in `data` after rounding to the precision written. "fell 8%" may match -8, but "-8%" can't
    match 8. This checks values, not meaning: a real number used for the wrong thing still passes."""
    known, bad = supplied_numbers(data), []
    for written, value in _numbers(text):
        half = 0.5 * 10 ** -len(written.partition(".")[2]) + 1e-9
        signed = written[0] in "-\u2212"
        if not any(abs(v - value) <= half or (not signed and abs(abs(v) - value) <= half) for v in known):
            bad.append(written)
    return bad + _WORDS.findall(text)
