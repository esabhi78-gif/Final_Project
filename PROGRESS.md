# Progress: 13 December 2026 (deadline 25 December, 12 days left)

## 1. How much of the plan exists

Plan = the handover document (stages 1 to 9, skills, models, timeline, expected results).
Scoring: done = 1, partly = 0.5, not started = 0. This is a count of plan items, not of effort.

| # | Plan item | Status | Credit |
|---|---|---|---|
| 1 | Problem generators and exact solvers (plan lists 8 skills) | 5 of 8 built and tested. Missing: regular savings, weighted portfolio, break-even | 0.5 |
| 2 | Solver verification (hand-worked and independent solvers) | Done: 2 independent solvers agree on 5,000 random problems per skill | 1 |
| 3 | Checker and automatic mistake labels | Done and tested on messy replies | 1 |
| 4 | Resumable saving, one JSON line per answer | Done, resume-after-crash tested | 1 |
| 5 | Loading 16-bit and 4-bit (NF4) models | `HFBackend` written, not run on a GPU | 0.5 |
| 6 | Pilot with timing and memory | `finprobe.run` and notebook written, not run | 0.5 |
| 7 | Baseline: 4 models, 2 precisions | Not run | 0 |
| 8 | Difficulty sweeps and breaking points | Report code done, no real data yet | 0.5 |
| 9 | Accuracy tables, bootstrap intervals, 4-bit effect | Report code done | 1 |
| 10 | Wording variants and missing-information tests | Not started | 0 |
| 11 | MCTS probing vs random probing | Not started | 0 |
| 12 | Failure modes grouped and validated on 100 fresh problems; consistency across samples | Not started | 0 |
| 13 | Dashboard | Static HTML report built; interactive version (Streamlit) not built | 0.5 |
| 14 | Report and documentation | Abstract, handover, README done; final report not written | 0.5 |
| 15 | Stretch tier (bonds, options, drawdown, Sharpe) | Not started | 0 |

**Total: 7 of 15 items, about 47%.** Month 1 of the plan (generators, tests, both precisions, Colab pilot) is
about 80% done in code, but nothing has run on a real model yet. The remaining items are the heavier ones:
real runs, MCTS, wording tests and failure-mode validation. Results-dependent items stay at 0 until Colab runs happen.

## 2. What changed in this update

* Demo files removed: simulated results, simulated dashboard and the simulated runner are gone from the project.
* The simulator now lives in `tests/fakes.py` as a test double only. It is used to test the run loop, resume
  logic and report without a GPU, and fake data always carries a warning banner.
* New `finprobe/backends.py` (real Hugging Face runner) and `finprobe/run.py` (command-line runner that records
  speed, memory, versions and settings). The notebook now just calls it, one process per model.
* New tests: 45 pass (was 39). Added run-loop, crash-resume, batch-size-independence and report smoke tests.
* `finprobe.demo --failures results.jsonl` shows real model failures for the live demo.

## 3. Schedule to 25 December

| Dates | Code | Colab / real runs |
|---|---|---|
| 13 to 14 Dec | Wording and missing-information variants | Request Llama 3.2 access. Pilot Qwen3.5-0.8B in 16-bit and 4-bit. Fix loading problems |
| 15 to 16 Dec | MCTS probe and random baseline (on a saved grid) | Pilot the other three models. Choose final problem counts from the measured speed |
| 17 to 19 Dec | Failure-mode grouping and validation | Run the baseline, resuming after disconnects |
| 20 to 21 Dec | Dashboard additions | Run MCTS and validation data on one or two models |
| 22 to 23 Dec | Fixes found by real runs | Final dashboard from real results. Write the report |
| 24 Dec | Freeze the code | Buffer only |

## 4. Known limits and risks

* `HFBackend` is untested on a GPU. Qwen3.5 may need a different loader or newer libraries.
* Free Colab is not guaranteed, so sessions can end. Resume logic limits the damage.
* 5 of the 8 planned skills exist. Either add one or two, or state it as a limitation.
* Generation speed is unknown until the pilot, so problem counts are provisional.
* Model IDs are not verified. Llama 3.2 needs gated access.

## 5. Next actions (today)

1. Request Llama 3.2 access on Hugging Face.
2. Run the pilot on Qwen3.5-0.8B (16-bit and 4-bit) and keep the printed run statistics and any errors.
3. Check that the replies parse: look at `finprobe.demo --failures` and the unparseable rate.
