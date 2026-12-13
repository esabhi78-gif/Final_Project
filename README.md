# FinProbe: finding where small language models fail at finance

Generates everyday finance problems with exact answers, asks small models (16-bit and 4-bit) to solve them,
checks every reply with ordinary code, and reports where each model breaks.
See `PROGRESS.md` for what is done and what is not.

## Layout

    finprobe/skills.py     problem generators and exact solvers (5 skills, levels 1-5)
    finprobe/checker.py    pulls the final number from a reply, labels it correct / wrong: <mistake> / unparseable
    finprobe/store.py      one JSON line per answer; makes every run resumable
    finprobe/backends.py   HFBackend: loads a real model in 16-bit or 4-bit (NOT yet run on a GPU)
    finprobe/run.py        runs one model and precision over a grid of problems and logs speed and memory
    finprobe/report.py     builds the HTML dashboard from a results file
    finprobe/demo.py       small terminal helper for live demos
    tests/                 45 tests; tests/fakes.py holds test doubles used ONLY by the tests
    notebooks/colab_runs.ipynb   Colab runner (T4)
    results/               your real results go here (git-ignored)

## Setup and tests (no GPU needed)

    python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m pytest -q                                    # all tests must pass before any run

## Run a real model (GPU: Colab T4, or your own GPU)

    pip install torch transformers accelerate bitsandbytes          # Colab already has torch
    python -m finprobe.run --model Qwen/Qwen3.5-0.8B --name Qwen3.5-0.8B --precision 4bit \
        --levels 1 3 5 --per-cell 1 --samples 3 --out results/results.jsonl
    python -m finprobe.report --results results/results.jsonl --out results/dashboard.html

Verify each model ID on Hugging Face first. Use identical settings for every model and precision.
Each run appends to `results/runs.jsonl` the speed, peak memory, versions and settings.
On Windows, check that your `bitsandbytes` version supports 4-bit before relying on it locally.

## Rules that keep the results honest

* A wrong number from the checker is a bug until proven otherwise: the solvers are tested against
  hand-worked answers and independent second implementations.
* Unparseable replies are counted separately, never mixed into math errors.
* Confidence intervals use problems, not samples, as the unit.
* Never show test-double data as a result. Fake data carries a warning banner.
* Results describe these models, tasks and settings only. Nothing here is trading or investment advice.
