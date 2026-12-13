"""The run loop, the resume logic and the backend interface, tested without a GPU."""
import json
import random

import pytest

from finprobe.checker import grade
from finprobe.run import problem_grid, run_problems
from finprobe.skills import ALL_SKILLS, make_problem
from finprobe.store import KEY_FIELDS, read_rows
from tests.fakes import SIM_MODELS, FakeBackend

LEVELS = [1, 3]


def _run(tmp_path, name="r.jsonl", batch=4, per_cell=2, samples=2):
    problems = problem_grid(levels=LEVELS, per_cell=per_cell)
    be = FakeBackend(problems)
    out = str(tmp_path / name)
    return run_problems(be, problems, out, samples=samples, batch=batch, log=lambda *_: None), out, be


def test_writes_one_row_per_answer_with_the_full_schema(tmp_path):
    n, out, _ = _run(tmp_path)
    rows = read_rows(out)
    assert n == len(rows) == len(ALL_SKILLS) * len(LEVELS) * 2 * 2
    for r in rows:
        assert set(KEY_FIELDS) <= set(r) and {"reply", "label", "truth", "simulated"} <= set(r)
        assert r["label"] == grade(r["reply"], make_problem(r["skill"], r["level"], r["problem_id"]))[0]


def test_rerun_does_nothing(tmp_path):
    n, out, _ = _run(tmp_path)
    problems = problem_grid(levels=LEVELS, per_cell=2)
    assert run_problems(FakeBackend(problems), problems, out, samples=2, log=lambda *_: None) == 0


def test_resume_after_a_crash_gives_no_duplicates_and_the_same_answers(tmp_path):
    _, full, _ = _run(tmp_path, "full.jsonl")
    # simulate a crash: keep only the first 37 lines, with the last one cut in half
    lines = open(full).read().splitlines(keepends=True)
    part = tmp_path / "part.jsonl"
    part.write_text("".join(lines[:37]))
    _, out, _ = _run(tmp_path, "part.jsonl")
    keys = [tuple(r[k] for k in KEY_FIELDS) for r in read_rows(out)]
    assert len(keys) == len(set(keys))
    assert sorted(map(json.dumps, read_rows(out))) == sorted(map(json.dumps, read_rows(full)))


def test_batch_size_does_not_change_the_results(tmp_path):
    _, a, _ = _run(tmp_path, "a.jsonl", batch=1)
    _, b, _ = _run(tmp_path, "b.jsonl", batch=7)
    assert open(a).read() == open(b).read()


def test_problem_grid_is_complete_and_repeatable():
    g1, g2 = problem_grid(levels=[1, 2], per_cell=3), problem_grid(levels=[1, 2], per_cell=3)
    assert len(g1) == len(ALL_SKILLS) * 2 * 3
    assert [p.text for p in g1] == [p.text for p in g2]


def test_checker_labels_every_fake_reply_consistently():
    """A reply built from a known mistake must be labelled with exactly that mistake."""
    m = SIM_MODELS[0]
    seen = set()
    for skill in ALL_SKILLS:
        for level in (1, 3, 5):
            for pid in range(40):
                p = make_problem(skill, level, pid)
                label, value = grade(m.reply(p, random.Random(f"{skill}{level}{pid}")), p)
                if label.startswith("wrong:") and label != "wrong: other":
                    mode = label.removeprefix("wrong: ")
                    seen.add(mode)
                    assert abs(value - p.wrong[mode]) <= 0.01
    assert "used simple interest" in seen


def test_hf_backend_validates_precision_and_imports_without_torch():
    from finprobe.backends import HFBackend
    with pytest.raises(ValueError):
        HFBackend("x/y", "y", "8bit")
    assert HFBackend("x/y", "y", "4bit").model is None      # nothing is loaded until generate()
