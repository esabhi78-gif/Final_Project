"""The answer parser and grader must handle messy, realistic replies."""
import pytest

from finprobe.checker import grade, parse_answer
from finprobe.skills import make_problem


@pytest.mark.parametrize("reply, expected", [
    ("Answer: 5624.32", 5624.32),
    ("Answer: $5,624.32", 5624.32),
    ("**Answer:** 5,624.32.", 5624.32),
    ("answer = 5624", 5624.0),
    ("Answer: about 5624", 5624.0),
    ("Answer: -25", -25.0),
    ("Answer: \u221225%", -25.0),            # unicode minus sign and a % sign
    ("Answer: 1,000", 1000.0),
    ("Answer: 0.5", 0.5),
    ("Answer: 10\nWait, redo it.\nAnswer: 12.5", 12.5),   # the last answer line wins
])
def test_parse_messy_replies(reply, expected):
    assert parse_answer(reply) == expected


@pytest.mark.parametrize("reply", [
    "I think it is roughly 5624, but I am not certain.",
    "The answer is 5624.32",                  # no 'Answer:' line: counted separately by design
    "",
])
def test_parse_returns_none_without_answer_line(reply):
    assert parse_answer(reply) is None


def test_grade_labels():
    p = make_problem("compound_interest", 2, 0)
    assert grade(f"Answer: {p.truth}", p)[0] == "correct"
    assert grade(f"Answer: {p.truth + 0.01:.2f}", p)[0] == "correct"       # within tolerance
    assert grade(f"Answer: {p.truth + 0.5:.2f}", p)[0] == "wrong: other"
    assert grade("no final line here", p) == ("unparseable", None)
    simple = p.wrong["used simple interest"]
    assert grade(f"Answer: {simple}", p)[0] == "wrong: used simple interest"


def test_the_classic_plus_50_minus_50_mistake_is_labelled():
    p = make_problem("return_chain", 1, 0)
    assert grade("Answer: 0", p)[0] == "wrong: added the percentages"
    assert grade("Answer: -25", p)[0] == "correct"
