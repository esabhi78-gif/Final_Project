"""Run one model at one precision on a grid of problems, saving every answer (resumable).

    python -m finprobe.run --model Qwen/Qwen3.5-0.8B --name Qwen3.5-0.8B --precision 4bit \
        --levels 1 3 5 --per-cell 1 --samples 3 --out results/results.jsonl

Run it once per model and precision with identical settings. Safe to stop and restart.
"""
from __future__ import annotations

import argparse
import json
import os

from .checker import grade
from .skills import ALL_SKILLS, LEVELS, make_problem
from .store import load_keys


def problem_grid(skills=ALL_SKILLS, levels=LEVELS, per_cell=10):
    return [make_problem(s, l, i) for s in skills for l in levels for i in range(per_cell)]


def run_problems(backend, problems, out, samples=3, batch=4, log=print):
    """Answer every problem `samples` times and append one JSON line per answer. Returns answers written."""
    done = load_keys(out)
    name, prec = backend.name, backend.precision
    pending = [p for p in problems
               if not all((name, prec, p.skill, p.level, p.problem_id, s) in done for s in range(samples))]
    written = 0
    with open(out, "a") as f:
        for b in range(0, len(pending), batch):
            chunk = pending[b:b + batch]
            replies = backend.generate([p.text for p in chunk], samples)
            for p, rs in zip(chunk, replies):
                for s, reply in enumerate(rs):
                    if (name, prec, p.skill, p.level, p.problem_id, s) in done:
                        continue
                    label, value = grade(reply, p)
                    f.write(json.dumps(dict(
                        model=name, precision=prec, skill=p.skill, level=p.level, problem_id=p.problem_id,
                        sample=s, reply=reply, label=label, value=value, truth=p.truth,
                        simulated=bool(getattr(backend, "simulated", False)))) + "\n")
                    written += 1
            f.flush()
            log(f"{min(b + batch, len(pending))}/{len(pending)} problems")
    return written


def main():
    from .backends import HFBackend

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face model ID (verify it on the Hub)")
    ap.add_argument("--name", required=True, help="short name stored in the results")
    ap.add_argument("--precision", required=True, choices=["16bit", "4bit"])
    ap.add_argument("--skills", nargs="+", default=ALL_SKILLS, choices=ALL_SKILLS)
    ap.add_argument("--levels", nargs="+", type=int, default=LEVELS)
    ap.add_argument("--per-cell", type=int, default=10, help="problems per skill and level")
    ap.add_argument("--samples", type=int, default=3, help="answers per problem")
    ap.add_argument("--batch", type=int, default=4, help="problems per generate() call; lower it if memory runs out")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--thinking", action="store_true", help="enable thinking mode (keep identical for every model)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-run-answers", type=int, default=12000, help="planned total, for the time estimate")
    ap.add_argument("--out", default="results/results.jsonl")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    be = HFBackend(a.model, a.name, a.precision, thinking=a.thinking, max_new=a.max_new,
                   temperature=a.temperature, seed=a.seed)
    n = run_problems(be, problem_grid(a.skills, a.levels, a.per_cell), a.out, a.samples, a.batch)

    stats = dict(be.meta(), answers_written=n, tokens=be.tokens, seconds=round(be.seconds, 1),
                 peak_gb=round(be.peak_gb, 2))
    if n and be.seconds:
        stats["tokens_per_s"] = round(be.tokens / be.seconds, 1)
        stats["sec_per_answer"] = round(be.seconds / n, 3)
        stats["est_hours_full_run_this_config"] = round(stats["sec_per_answer"] * a.full_run_answers / 8 / 3600, 2)
    with open(os.path.join(os.path.dirname(a.out) or ".", "runs.jsonl"), "a") as f:
        f.write(json.dumps(stats) + "\n")
    print(json.dumps(stats, indent=2))
    be.close()


if __name__ == "__main__":
    main()
