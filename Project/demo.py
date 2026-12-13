"""Terminal helper for the live demo.

  python -m finprobe.demo --skill return_chain --level 1 --id 0
        show a problem, its exact answer and the mistakes the checker recognises
  python -m finprobe.demo --skill compound_interest --level 4 --interactive
        YOU answer, and the checker marks you
  python -m finprobe.demo --skill loan_payment --level 2 --reply "Answer: 123.45"
        grade any reply you pasted
  python -m finprobe.demo --failures results/results.jsonl --skill compound_interest
        show real model failures from a results file
"""
from __future__ import annotations

import argparse

from .checker import grade
from .skills import ALL_SKILLS, LEVELS, SKILL_NAMES, make_problem
from .store import read_rows


def show(p):
    print(f"\n[{SKILL_NAMES[p.skill]} | level {p.level} | problem {p.problem_id}]")
    print(p.text)


def show_failures(path, skill, limit=5):
    shown = 0
    for r in read_rows(path):
        if r["label"] == "correct" or (skill and r["skill"] != skill):
            continue
        p = make_problem(r["skill"], r["level"], r["problem_id"])
        show(p)
        tail = r["reply"].strip().splitlines()[-1] if r["reply"].strip() else "(empty)"
        print(f"Model: {r['model']} ({r['precision']})\nReply ends: {tail!r}")
        print(f"Exact answer: {p.truth:,.2f}\nChecker: {r['label']}")
        shown += 1
        if shown >= limit:
            break
    if not shown:
        print("no failures found for that filter")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skill", default=None, choices=ALL_SKILLS)
    ap.add_argument("--level", type=int, default=1, choices=LEVELS)
    ap.add_argument("--id", type=int, default=0, help="problem id (same id = same problem)")
    ap.add_argument("--reply", help="grade this reply text")
    ap.add_argument("--interactive", action="store_true", help="you type the answer")
    ap.add_argument("--failures", metavar="RESULTS", help="show failures from a results .jsonl file")
    a = ap.parse_args()

    if a.failures:
        return show_failures(a.failures, a.skill)
    p = make_problem(a.skill or "return_chain", a.level, a.id)
    show(p)
    if a.interactive:
        label, value = grade("Answer: " + input("\nYour answer: ").strip(), p)
        print(f"Checker: {label}   (you said {value}, exact answer {p.truth:,.2f})")
    elif a.reply:
        label, value = grade(a.reply, p)
        print(f"\nReply: {a.reply!r}\nChecker: {label}   (parsed value {value}, exact answer {p.truth:,.2f})")
    else:
        print(f"\nExact answer (computed by code, not by a model): {p.truth:,.2f}")
        print("Mistakes the checker recognises:", p.wrong or "none")


if __name__ == "__main__":
    main()
