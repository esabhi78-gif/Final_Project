"""Pull the final number out of a model reply and compare it with the truth."""
from __future__ import annotations

import re

from .skills import TOL, Problem

_NUM = r"(-?[\d,]*\.?\d+)"
_PATTERN = re.compile(
    r"answer[\s*_]*[:=][\s*_]*(?:about|approximately|approx\.?|around|~)?\s*"
    r"(?:[$€£₹]|rs\.?|usd)?\s*" + _NUM,
    re.IGNORECASE,
)


def parse_answer(reply: str):
    """Value after the LAST 'Answer:' in the reply, or None if there is none."""
    text = reply.replace("\u2212", "-").replace("\u2013", "-")  # unicode minus / en dash
    matches = _PATTERN.findall(text)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def grade(reply: str, problem: Problem):
    """Return (label, value). Labels: correct, unparseable, wrong: <mistake>, wrong: other."""
    value = parse_answer(reply)
    if value is None:
        return "unparseable", None
    if abs(value - problem.truth) <= TOL + 1e-9:
        return "correct", value
    for label, wrong_value in problem.wrong.items():
        if abs(value - wrong_value) <= TOL + 1e-9:
            return f"wrong: {label}", value
    return "wrong: other", value
