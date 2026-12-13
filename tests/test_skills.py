"""The solvers must be right: a solver bug looks exactly like a model failure.

1. Hand-worked answers (calculated by hand or with a calculator).
2. A second, independent implementation (loops, bisection, exact fractions)
   that must agree with the generator on thousands of random problems.
"""
from fractions import Fraction

import pytest

from finprobe.skills import (ALL_SKILLS, LEVELS, SUFFIX, TOL, make_problem, solve_chain,
                             solve_compound, solve_inflation, solve_loan_payment,
                             solve_profit_return)

N_PROBLEMS = 200  # per skill and level


# ---------------------------------------------------------- hand-worked
def test_compound_hand_worked():
    assert round(solve_compound(5000, 4, 3, 1), 2) == 5624.32      # 5000 x 1.04^3
    assert round(solve_compound(1000, 12, 1, 12), 2) == 1126.83    # 1000 x 1.01^12


def test_loan_hand_worked():
    assert round(solve_loan_payment(10000, 12, 12), 2) == 888.49
    assert round(solve_loan_payment(20000, 6, 60), 2) == 386.66


def test_inflation_hand_worked():
    assert round(solve_inflation(1000, [5], [10]), 2) == 613.91    # 1000 / 1.05^10


def test_profit_hand_worked():
    assert round(solve_profit_return([(100, 80)], 92, 0), 2) == 15.0
    assert round(solve_profit_return([(100, 80)], 92, 20), 2) == 14.75   # (1200 - 20) / 8000


def test_chain_hand_worked():
    assert round(solve_chain([50, -50]), 2) == -25.0               # not 0
    assert round(solve_chain([10, 10]), 2) == 21.0


def test_live_demo_problem_is_plus_50_minus_50():
    p = make_problem("return_chain", 1, 0)
    assert p.truth == -25.0 and "+50%" in p.text and "-50%" in p.text
    assert p.wrong["added the percentages"] == 0.0


# ---------------------------------------------- independent implementations
def indep_compound(P, r, years, freq):
    bal = Fraction(P)
    for _ in range(years * freq):
        bal *= 1 + Fraction(r, 100 * freq)
    return float(bal)


def indep_loan(P, r, n):
    """Bisection: find the payment that leaves a zero balance after n months."""
    i = r / 1200
    lo, hi = 0.0, float(P)
    for _ in range(60):
        pay = (lo + hi) / 2
        bal = P
        for _ in range(n):
            bal = bal * (1 + i) - pay
        lo, hi = (pay, hi) if bal > 0 else (lo, pay)
    return (lo + hi) / 2


def indep_inflation(X, rates, years):
    value = Fraction(X)
    for r, y in zip(rates, years):
        for _ in range(y):
            value /= 1 + Fraction(r, 100)
    return float(value)


def indep_profit(lots, sell, fee):
    cost = sum(Fraction(s * b) for s, b in lots)
    proceeds = sum(s for s, _ in lots) * Fraction(sell)
    return float((proceeds - cost - fee * len(lots)) / cost * 100)


def indep_chain(changes):
    v = Fraction(1)
    for c in changes:
        v *= 1 + Fraction(c, 100)
    return float((v - 1) * 100)


INDEP = {
    "compound_interest": lambda p: indep_compound(**p),
    "loan_payment": lambda p: indep_loan(**p),
    "inflation": lambda p: indep_inflation(**p),
    "profit_loss": lambda p: indep_profit(**p),
    "return_chain": lambda p: indep_chain(**p),
}


@pytest.mark.parametrize("skill", ALL_SKILLS)
def test_two_independent_solvers_agree(skill):
    for level in LEVELS:
        for pid in range(N_PROBLEMS):
            p = make_problem(skill, level, pid)
            other = INDEP[skill](p.params)
            assert abs(p.truth - other) <= TOL, (skill, level, pid, p.truth, other)


# ------------------------------------------------------------ properties
@pytest.mark.parametrize("skill", ALL_SKILLS)
def test_wrong_answers_are_distinct_from_truth_and_each_other(skill):
    for level in LEVELS:
        for pid in range(N_PROBLEMS):
            p = make_problem(skill, level, pid)
            vals = list(p.wrong.values())
            assert all(abs(v - p.truth) > TOL for v in vals)
            assert all(abs(a - b) > TOL for i, a in enumerate(vals) for b in vals[i + 1:])


@pytest.mark.parametrize("skill", ALL_SKILLS)
def test_deterministic_and_well_formed(skill):
    for level in LEVELS:
        a, b = make_problem(skill, level, 3), make_problem(skill, level, 3)
        assert (a.text, a.truth, a.wrong) == (b.text, b.truth, b.wrong)
        assert a.text.endswith(SUFFIX)


def test_unknown_skill_and_level_rejected():
    with pytest.raises(ValueError):
        make_problem("nope", 1, 0)
    with pytest.raises(ValueError):
        make_problem("inflation", 9, 0)
