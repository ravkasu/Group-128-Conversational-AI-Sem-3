# Team plan — getting from this code to a submission (due Fri 11 Dec 2026, 11:59 PM)

## Ownership (one working part of code + one test/evaluation activity + one review each)
| Member | Owns (code) | Owns (evaluation) | Reviews |
|---|---|---|---|
| M1 (leader) | `servicemate/agent.py` (router, ReAct, baseline, confirmation gate, guard), `cli.py` | Task 3c ReAct vs baseline, Task 1d lifecycle, test plan T21–T28 | M2 |
| M2 | `servicemate/nlu.py`, `dates.py`, `prompts/` | Task 2 (`exp_nlu.py`, `exp_prompt.py`), Task 6 resolver | M3 |
| M3 | `servicemate/memory.py`, `state.py` | Task 4b/4c (`exp_memory.py`), returning customer R1, restart T39 | M4 |
| M4 | `servicemate/tools.py`, `db.py`, `budget.py`, `llm.py`, `logger.py` | Task 4e + 5 (`run_tests.py` variants, `analyze.py`, cost) | M1 |

Each member should commit **their own files from their own GitHub account** (first read and run them, and
make at least one real improvement), so the history shows who did what. Everyone must be able to explain
their part in the video — read the module docstrings first.

## Timeline
1. **Today (evening)** — each member: clone, `pip install -r requirements.txt`, `pytest -q`, chat once with the mock
   (`SM_BACKEND=mock python -m servicemate --customer C001 --date 2026-12-10 --reset-db`). Commit own modules.
2. **Tonight** — one machine with Ollama (or BITS Prayogshala): `ollama pull qwen2.5:3b-instruct llama3.2:3b`,
   delete `logs/` and `results/`, then run `python -m experiments.run_all --prefix qwen --model qwen2.5:3b-instruct --model-b llama3.2:3b`
   (≈60–90 min). Commit `logs/servicemate.jsonl` UNEDITED + `results/`.
3. **Tomorrow morning** — fill the ⟨…⟩ placeholders in `docs/REPORT_DRAFT.md` from `results/REPORT_TABLES.md`,
   take screenshots (Prayogshala + T21 confirmation, T37 failure, R1 restart memory), export `report.pdf`.
4. **Tomorrow afternoon** — record the 12–20 min video (each member ≈3.5 min: own commits, one design decision,
   run own component/test, one problem solved). Put the Stream link on page 1.
5. **Before 11:59 PM** — `git tag assignment-1 && git push --tags`, give faculty repo access, ZIP named
   `<BITS_ID>_V21_MP1.zip` with `report.pdf` + repo at the tag; upload on Taxila.

## If a real-model run shows failures
That is expected and good material for Task 7(b): look at the failing case in `results/tests_<tag>.json`
(transcript + failed checks), find the log lines (`case_id`), fix prompt/code, and rerun just that case:
`python -m experiments.run_tests --tag qwen_fix --cases T13`. Keep the final full run's log unedited.
