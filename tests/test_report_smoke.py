from finprobe.report import build_html, load_df
from finprobe.run import problem_grid, run_problems
from tests.fakes import SIM_MODELS, FakeBackend


def test_report_builds_from_a_results_file(tmp_path):
    problems = problem_grid(levels=[1, 3, 5], per_cell=3)
    out = str(tmp_path / "r.jsonl")
    for m in SIM_MODELS:                       # 4 configurations: 2 models x 2 precisions
        run_problems(FakeBackend(problems, m), problems, out, samples=2, log=lambda *_: None)
    page = build_html(load_df(out), "r.jsonl")
    assert "<table" in page and "data:image/png;base64," in page
    assert "SIMULATED RESULTS" in page          # fake data must always carry the warning banner
