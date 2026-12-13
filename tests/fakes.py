"""TEST DOUBLES, not real models. Used only by the tests, never for results.

SimModel imitates typical mistakes, and FakeBackend lets the run loop, the resume logic and the
report be tested without a GPU. The accuracy numbers are invented and say nothing about any real model.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from finprobe.skills import Problem

PERCENT_SKILLS = {"profit_loss", "return_chain"}
MONEY_FORMATS = ["Let me work it out step by step.\nAnswer: {v:.2f}",
                 "Working through the formula, I get {v:,.2f}.\nAnswer: ${v:,.2f}",
                 "**Answer:** {v:,.2f}",
                 "Answer: {v:,.2f}."]
PERCENT_FORMATS = ["Let me work it out step by step.\nAnswer: {v:.2f}",
                   "Answer: {v:.2f}%",
                   "**Answer:** {v:.2f}"]


@dataclass(frozen=True)
class SimModel:
    name: str
    precision: str            # "16bit" or "4bit"
    base: float               # accuracy at level 1
    decay: float              # accuracy lost per extra level
    skill_bias: dict = field(default_factory=dict)
    quant_hit: dict = field(default_factory=dict)   # extra accuracy lost at 4-bit

    def p_correct(self, skill, level):
        p = self.base - self.decay * (level - 1) + self.skill_bias.get(skill, 0.0)
        if self.precision == "4bit":
            p -= self.quant_hit.get(skill, 0.03)
        return min(0.99, max(0.03, p))

    def reply(self, problem: Problem, rng: random.Random) -> str:
        v = problem.truth
        if rng.random() >= self.p_correct(problem.skill, problem.level):
            u = rng.random()
            if u < 0.10:                       # forgets the 'Answer:' line
                return f"I think the result is roughly {problem.truth:.0f}, but I am not certain."
            if problem.wrong and u < 0.75:     # a known, named mistake
                v = rng.choice(list(problem.wrong.values()))
            else:                              # some other wrong number
                v = round(problem.truth * (1 + rng.choice([-1, 1]) * rng.uniform(0.03, 0.30)), 2)
                if abs(v - problem.truth) <= 0.02:
                    v = problem.truth + 1.0
        formats = PERCENT_FORMATS if problem.skill in PERCENT_SKILLS else MONEY_FORMATS
        return rng.choice(formats).format(v=v)


_SMALL = dict(base=0.90, decay=0.17,
              skill_bias={"loan_payment": -0.25, "return_chain": -0.05, "profit_loss": 0.03},
              quant_hit={"compound_interest": 0.09, "loan_payment": 0.05, "inflation": 0.05,
                         "profit_loss": 0.02, "return_chain": 0.03})
_LARGE = dict(base=0.96, decay=0.10,
              skill_bias={"loan_payment": -0.15, "return_chain": -0.03},
              quant_hit={"compound_interest": 0.05, "loan_payment": 0.04, "inflation": 0.02,
                         "profit_loss": 0.02, "return_chain": 0.02})

SIM_MODELS = [SimModel("sim-small", "16bit", **_SMALL), SimModel("sim-small", "4bit", **_SMALL),
              SimModel("sim-large", "16bit", **_LARGE), SimModel("sim-large", "4bit", **_LARGE)]


class FakeBackend:
    """Same interface as finprobe.backends.HFBackend, answering from a SimModel."""
    simulated = True

    def __init__(self, problems, model=None):
        self.model = model or SIM_MODELS[0]
        self.name, self.precision = self.model.name, self.model.precision
        self.lookup = {p.text: p for p in problems}
        self.calls = 0

    def generate(self, texts, n):
        self.calls += 1
        return [[self.model.reply(self.lookup[t], random.Random(f"fake|{t}|{i}")) for i in range(n)]
                for t in texts]
