# Demo video plan (Task 8) — 16 minutes, Microsoft Stream

Each member gets about 3.5 minutes. Per the brief, everyone must, in their own share:
(1) show their own commits on GitHub, (2) explain one design decision, (3) run their component or a test,
(4) describe one technical problem they solved. Start the recording with the app launching.
Write down the start/end time of each share for the contribution matrix in the report.

Before recording, on the machine with Ollama:
```
cd Group-128-Conversational-AI-Sem-3 && source .venv/bin/activate
export SM_LOG=logs/demo.jsonl          # keep the submitted log untouched
```

| Time | Who | What to show |
|---|---|---|
| 0:00–2:00 | 2025AA05599 (lead) | Intro: problem, variant V21, architecture diagram (`docs/architecture.png`). Launch the app: `python -m servicemate --customer C001 --date 2026-12-10 --reset-db` and book a car with confirmation ("Book an automatic SUV at Bengaluru Airport from 26 Dec to 28 Dec", then "yes"). |
| 2:00–5:30 | 2025AA05599 | **Agent, ReAct, router** (`servicemate/agent.py`). Commits: GitHub → Commits. Design decision: dry-run then confirm, code takes the obvious first step (hybrid ReAct). Run: `python -m experiments.run_tests --tag demo --cases T21,T22,T39` (show the T39 crash-and-resume). Problem solved: the 3B planner kept searching with location "ANY" (run-2 log, T15/T22). |
| 5:30–9:00 | 2024AC05352 | **Understanding and prompts** (`servicemate/nlu.py`, `dates.py`, `prompts/`). Design decision: chain-of-thought prompting chosen from 2(b) (66% vs 61% frame accuracy). Run: `python -m pytest -q tests/test_unit.py -k dates` and in the chat type "I need a car next friday for 3 days". Problem solved: the model invented reservation ID R-1234 from our own prompt example (run-1 log, T08) → grounding check. |
| 9:00–12:30 | 2025AB05283 | **State, memory, privacy** (`servicemate/memory.py`, `state.py`). Design decision: forget removes the fact everywhere (facts, episodes, summaries, live state). Run the returning customer: `python -m servicemate --customer C006 --date 2026-12-10 --reset-db` ("I usually rent from Koramangala, please remember that", /quit), then `--date 2026-12-14` ("What do you remember about me?", "Forget that…"). Problem solved: "remember X" also produced a forget op that deleted X (run-1 log, R1). |
| 12:30–16:00 | 4th member | **Tools, token budget, models and cost** (`servicemate/tools.py`, `budget.py`, `llm.py`, `experiments/analyze.py`). Design decision: priority cutting vs FIFO (FIFO cut 15 tool results vs 1 at 1,500 tokens). Run: in the chat type `/budget`; `python -m experiments.run_tests --tag demo --cases T40`. Problem solved: placeholder arguments like "ANY" reaching tools → sanitised in `Toolbox.call`. |
| 16:00 | lead | Wrap-up: 38/41 final result, what we'd do next. |

Tip: share the screen at 1080p, increase the Terminal font size, and keep Ollama warm by sending one chat message before recording.
