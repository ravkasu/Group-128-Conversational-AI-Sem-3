# ServiceMate — Car Rental Assistant (AIMLCZG521 Assignment 1, Group 128, Variant V21)

**Domain:** Car rental · **Special challenge:** Small context window — the whole prompt, including
400 tokens kept for the reply, must fit in **3,000 tokens**, and the system shows what gets cut each turn.

ServiceMate understands the customer's request, carries it out with real tools on a SQLite database,
asks for confirmation before any change, remembers the customer across sessions, and never claims
an action that did not happen.

## 1. Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                    # edit the model settings if needed

# Local models (default back-end) - install Ollama from ollama.com, then:
ollama pull qwen2.5:3b-instruct         # model A (recommended)
ollama pull llama3.2:3b                 # model B (comparison)
ollama serve                            # if not already running
```

Hosted models work too: set `SM_BACKEND=openai`, `SM_BASE_URL=https://api.groq.com/openai`,
`SM_API_KEY=...` (any OpenAI-compatible server), or `SM_BACKEND=gemini` with a Gemini key.

## 2. Chat with ServiceMate

```bash
python -m servicemate --customer C001 --date 2026-12-10 --reset-db   # first run: seed the database
python -m servicemate --customer C001 --date 2026-12-14              # later session = new process, new date
```
In-chat commands: `/budget` (token use and what was cut), `/state` (conversation state),
`/memory` (what is stored for this customer), `/quit` (ends the session and saves a summary).

Synthetic customers: `C001` Asha (gold), `C002` Vikram (22, no luxury), `C003` Meera (licence
expires 2027-01-05), `C004` Rohan (19, under age), `C005` Kabir (blocked), `C006` Nisha.

## 3. Reproduce every number in the report

```bash
pytest -q                                        # 15 unit tests (mock model, no GPU needed)
python -m experiments.run_all --prefix qwen \
       --model qwen2.5:3b-instruct --model-b llama3.2:3b   # all experiments, ~60-90 min on a laptop
```
`run_all` runs the fixed test plan (`tests/test_plan.yaml`, 41 cases) and every experiment, then
writes `results/REPORT_TABLES.md` and `results/figures/*.png`. Every LLM call and tool call goes to
`logs/servicemate.jsonl`; all report numbers are computed from that file. Single steps:

| Command | Report task |
|---|---|
| `python -m experiments.run_tests --tag qwen_final` | 1d, 3, 4, 6, 7 (full test plan) |
| `python -m experiments.exp_nlu --tag qwen_modes --modes zeroshot,fewshot,cot` | 2b prompting methods |
| `python -m experiments.exp_prompt --tag qwen_prompt --versions v1,v2` | 2a system prompt v1→v2 |
| `python -m experiments.exp_nlu --tag qwen_temp --modes fewshot --temps 0,0.7 --repeats 3` | 2d settings |
| `SM_AGENT_MODE=baseline python -m experiments.run_tests --tag qwen_baseline --category multi_step,business_rule,failure` | 3c baseline |
| `python -m experiments.exp_memory --tag qwen_mem` | 4b, 4c memory |
| `SM_BUDGET_STRATEGY=fifo python -m experiments.run_tests --tag qwen_fifo` | 4e budget strategies |
| `SM_FAST_PATH=0 python -m experiments.run_tests --tag qwen_nofast` | 5b optimisation |
| `SM_DATE_RESOLVER=0 python -m experiments.run_tests --tag qwen_noresolver` | 6 own improvement |
| `python -m experiments.analyze --primary qwen_final --secondary qwen_modelB_final --prefix qwen` | tables + figures |

Reproducibility settings: seed 42, temperatures per turn type in `.env`, Ollama `num_ctx=3000`,
the active configuration is written into the log at every session start (`session_start` event).

## 4. Repository map

| Path | What it does |
|---|---|
| `servicemate/agent.py` | conversation manager: router (no-agent / workflow / ReAct), ReAct loop, baseline, confirmation gate, reply guard |
| `servicemate/nlu.py` | structured JSON understanding, format + business-rule checks, repair/re-ask/fallback recovery |
| `servicemate/tools.py` | 8 tools, input validation, ownership checks, business rules, idempotency, failure injection |
| `servicemate/memory.py` | short-term (window / summary+window) and long-term memory (facts, episodes, summaries), forget-everywhere |
| `servicemate/state.py` | conversation state outside the LLM, saved after every step, restart/resume |
| `servicemate/budget.py` | 3,000-token budget, priority vs FIFO cutting, cut report |
| `servicemate/llm.py` | Ollama / OpenAI-compatible / Gemini / mock clients, token counting, per-call logging |
| `servicemate/dates.py` | deterministic date resolver (own improvement) |
| `servicemate/logger.py` | JSONL log with PII redaction and pseudonymised customer ids |
| `prompts/` | system prompts v1/v2, NLU instructions, few-shot examples, ReAct and summary prompts |
| `tests/test_plan.yaml` | fixed test plan (41 cases incl. 3-session returning customer) |
| `experiments/` | test runner, experiments, analysis, price/workload assumptions |
| `docs/architecture.png` | architecture diagram labelled with file/function names |

## 5. Privacy

Synthetic data only. Personal preferences are saved only after the customer agrees (or explicitly
says "remember"). "What do you remember about me?" is answered straight from storage. All memory
queries are scoped by customer id. "Forget" deletes the fact and scrubs it from episodes, session
summaries and the live state. The log stores pseudonymised customer ids and redacts emails, phone
numbers, licence/card/PAN numbers and customer names.
