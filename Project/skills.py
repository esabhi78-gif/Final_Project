"""Everyday-finance problem generators with exact solvers.

Every problem comes from a template with random numbers. The correct answer
is computed by ordinary code (the solve_* functions), never by a model.
`level` (1-5) is the difficulty knob. The same (skill, level, problem_id)
always gives the same problem, so every run is repeatable.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from math import prod

SUFFIX = " Round to 2 decimals. End with 'Answer: <number>'."
TOL = 0.01  # a reply is correct if it is within 0.01 of the exact answer


@dataclass
class Problem:
    skill: str
    level: int
    problem_id: int
    text: str
    truth: float
    wrong: dict = field(default_factory=dict)  # mistake label -> wrong value
    params: dict = field(default_factory=dict)  # raw inputs, used by the tests


# ---------------------------------------------------------------- solvers
def solve_compound(P, r, years, freq):
    return P * (1 + r / 100 / freq) ** (freq * years)


def solve_loan_payment(P, r, n_months):
    i = r / 1200
    return P * i / (1 - (1 + i) ** -n_months)


def solve_inflation(X, rates, years):
    return X / prod((1 + r / 100) ** y for r, y in zip(rates, years))


def solve_profit_return(lots, sell, fee):
    shares = sum(s for s, _ in lots)
    cost = sum(s * b for s, b in lots)
    return (shares * sell - cost - fee * len(lots)) / cost * 100


def solve_chain(changes):
    return (prod(1 + c / 100 for c in changes) - 1) * 100


# ---------------------------------------------------------------- helpers
def _rng(skill, level, pid):
    return random.Random(f"finprobe|{skill}|{level}|{pid}")


def _finish(skill, level, pid, body, truth, wrong, params):
    truth = round(truth, 2)
    clean = {}
    for label, v in wrong.items():
        v = round(v, 2)
        # keep only mistakes whose value differs from the truth and from each other,
        # so an automatic label is never ambiguous
        if abs(v - truth) > TOL and all(abs(v - u) > TOL for u in clean.values()):
            clean[label] = v
    return Problem(skill, level, pid, body + SUFFIX, truth, clean, params)


# ---------------------------------------------------------------- skills
def profit_loss(level, pid):
    rng = _rng("profit_loss", level, pid)
    lots = [(rng.randrange(10, 201, 10), rng.randrange(20, 201, 5)) for _ in range(level)]
    fee = 0 if level == 1 else rng.choice([5, 10, 20])
    shares = sum(s for s, _ in lots)
    cost = sum(s * b for s, b in lots)
    sell = round(cost / shares * rng.uniform(0.8, 1.3))
    if level == 1:
        buys = f"You bought {lots[0][0]} shares at {lots[0][1]} each"
    else:
        buys = f"You bought {level} lots of shares: " + ", ".join(f"{s} shares at {b}" for s, b in lots)
    body = f"{buys}, then sold all your shares at {sell} each."
    if fee:
        body += f" The broker charged {fee} per purchase."
    body += " What is the percentage return on the total purchase cost" + (", after fees?" if fee else "?")
    proceeds = shares * sell
    wrong = {}
    if fee:
        wrong["ignored fees"] = (proceeds - cost) / cost * 100
    if level > 1:
        mean_b = sum(b for _, b in lots) / level
        c2 = mean_b * shares
        wrong["used unweighted average buy price"] = (proceeds - c2 - fee * level) / c2 * 100
    truth = solve_profit_return(lots, sell, fee)
    return _finish("profit_loss", level, pid, body, truth, wrong, dict(lots=lots, sell=sell, fee=fee))


COMPOUND_LEVELS = {1: (2, 1), 2: (5, 1), 3: (10, 1), 4: (10, 12), 5: (20, 12)}  # (years, per year)


def compound_interest(level, pid):
    rng = _rng("compound_interest", level, pid)
    years, freq = COMPOUND_LEVELS[level]
    P = rng.randrange(1000, 20001, 500)
    r = rng.choice([2, 3, 4, 5, 6, 8])
    how = "yearly" if freq == 1 else "monthly"
    body = f"You invest {P} at {r}% per year for {years} years, compounded {how}. What is the final balance?"
    wrong = {"used simple interest": P * (1 + r / 100 * years)}
    if freq > 1:
        wrong["ignored monthly compounding"] = P * (1 + r / 100) ** years
    truth = solve_compound(P, r, years, freq)
    return _finish("compound_interest", level, pid, body, truth, wrong, dict(P=P, r=r, years=years, freq=freq))


LOAN_MONTHS = {1: 12, 2: 24, 3: 36, 4: 60, 5: 120}


def loan_payment(level, pid):
    rng = _rng("loan_payment", level, pid)
    n = LOAN_MONTHS[level]
    P = rng.randrange(5000, 50001, 1000)
    r = rng.choice([6, 8, 9, 10, 12, 15])
    body = (f"You take a loan of {P} at {r}% per year, repaid in equal monthly payments over {n} months, "
            "with interest charged monthly at one twelfth of the yearly rate. What is the monthly payment?")
    wrong = {"ignored interest": P / n, "used simple interest": P * (1 + r / 100 * n / 12) / n}
    truth = solve_loan_payment(P, r, n)
    return _finish("loan_payment", level, pid, body, truth, wrong, dict(P=P, r=r, n=n))


INFLATION_YEARS = {1: [2], 2: [5], 3: [10], 4: [5, 5], 5: [5, 10, 5]}


def inflation(level, pid):
    rng = _rng("inflation", level, pid)
    years = INFLATION_YEARS[level]
    X = rng.randrange(500, 5001, 100)
    rates = [rng.choice([2, 3, 4, 5, 6]) for _ in years]
    if len(rates) > 1 and len(set(rates)) == 1:
        rates[-1] += 1
    total = sum(years)
    if len(years) == 1:
        body = f"Inflation is {rates[0]}% per year for {years[0]} years."
    else:
        words = ["the first", "the next", "the final"][: len(years)]
        parts = [f"{r}% per year for {w} {y} years" for r, w, y in zip(rates, words, years)]
        body = "Inflation is " + ", then ".join(parts) + "."
    body += f" What will {X} received after {total} years be worth in today's money?"
    growth = prod((1 + r / 100) ** y for r, y in zip(rates, years))
    wrong = {"multiplied instead of dividing": X * growth,
             "subtracted inflation linearly": X * (1 - sum(r * y for r, y in zip(rates, years)) / 100)}
    truth = solve_inflation(X, rates, years)
    return _finish("inflation", level, pid, body, truth, wrong, dict(X=X, rates=rates, years=years))


CHAIN_LEN = {1: 2, 2: 3, 3: 4, 4: 6, 5: 8}


def return_chain(level, pid):
    rng = _rng("return_chain", level, pid)
    if level == 1 and pid == 0:
        changes = [50, -50]  # the classic live-demo example
    else:
        changes = [rng.choice([-1, 1]) * rng.randrange(10, 61, 5) for _ in range(CHAIN_LEN[level])]
    seq = ", then ".join(f"{c:+d}%" for c in changes)
    body = (f"A stock's price changes by {seq} in consecutive periods. "
            "What is the total percentage change in price from start to end?")
    wrong = {"added the percentages": sum(changes), "averaged the percentages": sum(changes) / len(changes)}
    truth = solve_chain(changes)
    return _finish("return_chain", level, pid, body, truth, wrong, dict(changes=changes))


SKILLS = {"profit_loss": profit_loss, "compound_interest": compound_interest,
          "loan_payment": loan_payment, "inflation": inflation, "return_chain": return_chain}
ALL_SKILLS = list(SKILLS)
SKILL_NAMES = {"profit_loss": "Profit and loss", "compound_interest": "Compound interest",
               "loan_payment": "Loan monthly payment", "inflation": "Inflation",
               "return_chain": "Average vs actual return"}
LEVELS = [1, 2, 3, 4, 5]


def make_problem(skill: str, level: int, problem_id: int) -> Problem:
    if skill not in SKILLS:
        raise ValueError(f"unknown skill {skill!r}; choose from {ALL_SKILLS}")
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    return SKILLS[skill](level, problem_id)
