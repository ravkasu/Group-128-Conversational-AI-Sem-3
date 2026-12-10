# ServiceMate — Technical Report (draft)

**AIMLCZG521 Conversational AI — Group Assignment 1 — Group 128**
**Variant V21:** Car rental · Special challenge 1: Small context window
GitHub: https://github.com/ravkasu/Group-128-Conversational-AI-Sem-3 (tag `assignment-1`) · Demo video: `<Microsoft Stream link>`

**Variant calculation.** Group number 128 → row V21 of the variant table (Section 5.3 of the brief): domain 5 (Car rental), special challenge 1 (Small context window). BITS IDs: `<ID1>`, `<ID2>`, `<ID3>`, `<ID4>`.

> Numbers marked ⟨…⟩ are filled from `results/REPORT_TABLES.md`, which `experiments/analyze.py` computes from the unedited log `logs/servicemate.jsonl`.

---

## 1. Design (Task 1)

### 1(a) Service description
DriveEasy Car Rentals has four branches (Bengaluru Airport, Koramangala, Hitech City Hyderabad, Pune Station). **Users** are retail customers who rent self-drive cars by the day, mostly from a phone. ServiceMate's **three main jobs**: (1) find a suitable car and price for a branch and dates; (2) book, change or cancel the customer's own reservations, only after an explicit confirmation; (3) remember the customer across visits (preferred branch, car type, transmission, past bookings) to save them repeating themselves. It **must never**: claim a booking/change/cancellation that no tool confirmed; change anything without a "yes"; reveal or touch another customer's data; bend business rules (age 21+, luxury 25+, valid licence, 30-day limit, 2 active bookings, account holds); invent cars, prices or policies; or store preferences without permission.

### 1(b) Architecture
![architecture](architecture.png)

Main design choices and rejected alternatives:
* **Code owns safety, the LLM owns language.** Ownership, business rules, confirmation and idempotency live in `tools.py`/`agent.py`, not in the prompt. *Rejected:* prompt-only rules — a 3B model ignores them under pressure and every rule costs tokens we do not have.
* **Router before agent.** Simple requests skip the ReAct loop (`_route`). *Rejected:* "everything is an agent" — 2–3× more tokens and latency on FAQ-like turns, which matters in a 3,000-token budget.
* **Dry-run then confirm.** Write tools are first called with `confirmed=False`; all checks run, nothing changes; the summary is shown; only the next "yes" executes. *Rejected:* asking the LLM to "ask before acting" — not verifiable.
* **State outside the LLM in a JSON file per customer**, saved after every step. *Rejected:* keeping state only in the chat history — lost on restart and expensive in tokens.
* **SQLite** for data and long-term memory. *Rejected:* a vector DB — our memories are short, keyed facts; keyword+recency ranking is enough (Task 4c) and costs no embedding calls.

### 1(c) Choosing the right pattern
| Customer request | Pattern | Why |
|---|---|---|
| "What is your cancellation policy?" | **No agent** (one read tool, fixed answer) | single lookup, no decisions — an LLM plan adds cost and risk |
| "What do you remember about me?" | **No agent** (read from storage) | must be truthful, so answered from the database, not generated |
| "Any automatic SUVs at the airport 26–28 Dec?" | **Workflow** (search → list) | fixed sequence, only the wording needs the LLM |
| "How much is CAR-103 for 4 days?" | **Workflow** (quote) | one deterministic tool |
| "Book an automatic SUV at the airport 26–28 Dec" | **ReAct agent** | dependent steps: search → choose car → dry-run booking → confirm |
| "Book CAR-104 19–20 Dec" (car taken) | **ReAct agent** | must adapt after an error (offer alternatives) |
| "Cancel R-5001 and tell me the rules" | **Router + agent** | two requests: one needs a confirmed change, one is a lookup |

### 1(d) Agent lifecycle
Real output of case T21 (understand → plan → act → observe → respond, tokens per step): ⟨table "Task 1(d)" from REPORT_TABLES.md⟩.

## 2. Prompting and structured output (Task 2)

**2(a) System prompt.** `prompts/system_v1.txt` (2 sentences) was improved to `system_v2.txt`: explicit branch list and date, "only facts from tool results", "never say done before a tool shows it", "ask one question when a detail is missing", scope rule, 1–4 sentence plain-text replies. Measured on 8 fixed reply scenarios × 2 repeats: ⟨table 2(a)⟩. v2 costs ⟨+X⟩ prompt tokens but ⟨…⟩.

**2(b) Structured output.** Each turn is parsed into `{"intents":[{"intent","slots"}],"memory":[{"op","key","value"}],"out_of_scope"}` — a *list* of intents so several requests in one message are kept in order; memory operations are separate so preferences never get mixed with booking slots. Methods compared on the first turn of all 41 test cases: zero-shot, few-shot (5 examples), and few-shot + short chain-of-thought (`reasoning` field, removed before use). Metrics: *intent accuracy* (wrong intent ⇒ wrong action), *slot precision/recall/F1* on key slots (wrong slot ⇒ wrong car or date booked), *frame accuracy* (intent and all slots right — what the agent actually needs), *first-try validity*, and latency/tokens because of the budget. Reported overall and for the hard groups (missing details, several requests): ⟨table 2(b)⟩.

**2(c) Checks and recovery.** `nlu.check_and_repair` validates format (JSON, known intents/slots, ID and date formats, enums) and domain rules (known branch, pickup not in the past, return after pickup). Recovery in three levels: (1) deterministic repair (case, synonyms such as "auto"→automatic, dropping invented slots, date resolver); (2) re-ask the model with the exact error list (max 2); (3) safe fallback — treat as unclear and ask the customer. Past dates are *not* repaired silently: they become a question to the customer. Results: ⟨Task 2(c) line⟩.

**2(d) Generation settings.** Temperature is set per turn type: NLU 0.0 and ReAct 0.0 (decisions must be repeatable — measured consistency ⟨…⟩ at 0 vs ⟨…⟩ at 0.7), reply 0.3 (slightly more natural wording with no loss of grounding — ⟨reply table⟩). `max_tokens` = 300 (NLU), 250 (ReAct step), 400 (reply, the reserved budget), JSON mode on for NLU/ReAct, fixed seed 42.

## 3. Tools and ReAct (Task 3)

**3(a)** Eight tools (`tools.TOOL_SPECS`): `search_cars`, `get_quote`, `list_reservations`, `get_reservation`, `get_policy` (read) and `create_reservation`, `modify_reservation`, `cancel_reservation` (write). `Toolbox.call` checks required/unknown arguments, formats, enums, dates; every reservation lookup is filtered by the current `customer_id` and returns the same "not found" for foreign and missing IDs (no information leak). Write tools refuse to change data unless `confirmed=True`, which only `_execute_pending` sets after a "yes". Duplicates are prevented by an idempotency key (hash of customer, tool, arguments) stored in the `idempotency` table; repeated cancels/changes are no-ops (test T27, `test_idempotent_booking`).

**3(b)** `agent._react`: each step the model returns `{"thought","action","args"}` or `{"final"}`. Stopping rules: max 6 steps; a write tool stops the loop and asks for confirmation; a duplicate result stops it; an identical call that already failed is blocked and the model is told to change plan; two blocked repeats end the task with an honest message. Errors are fed back as observations, so the plan adapts (T22: requested car taken → search → offer alternatives).

**3(c)** Baseline = fixed workflow without LLM planning (search → first match → dry-run write). ⟨table 3(c)⟩. ⟨Explain one case each way, e.g. ReAct wins on T22 (adapts after "unavailable"); baseline is cheaper and as good on T24 (single known reservation).⟩

**3(d)** Likely failures tested: back-end down on booking (T37) and search (T38), business-rule refusals (T29–T36), foreign reservation (T34), past dates (T35), crash mid-task (T39: process killed after the first ReAct step; the next process reloads `state/C001.json`, continues the plan and asks for confirmation — the booking is made exactly once). The reply guard (`_guard`) replaces any LLM reply that claims a change no confirmed tool result supports (⟨guard_blocks⟩ blocks in the final run).

## 4. Conversation state and memory (Task 4)

**4(a)** `ConversationState` (status, task + slots, queue of further intents, pending action, pending memory, ReAct trace, last results shown, recent turns, summary). Example across turns for T26: ⟨paste 3 `state` snapshots from turn_start/turn_end events⟩.

**4(b)** ⟨table 4(b)⟩. Window N=2 is cheapest but forgets the booking details within the session; N=6 costs ⟨…⟩ more tokens without keeping more probes; summary+window(4) keeps ⟨…⟩ at the price of ⟨…⟩ summary tokens. We use **summary_window, N=4**: ⟨reason from numbers⟩.

**4(c)** Stored: preferences (key→value, versioned), episodes (bookings, cancellations, refusals) and short session summaries, in SQLite, always scoped by customer. Retrieval score = 0.5·keyword overlap + 0.3·recency (e^-days/30) + 0.2·importance (+0.2 for preferences), top-k=5. Alternatives: recency-only and "all memories": ⟨table 4(c)⟩. Each later session of R1 runs as a new process on its own date; 14 Dec shows Koramangala replaced by Pune Station and "manual" removed from facts, episodes, summaries and state (checked by `forgotten_everywhere`).

**4(d) Privacy rules.** Ask before saving inferred preferences (explicit "remember" counts as consent); "What do you remember about me?" answered from storage only; per-customer scoping in every query; forget = hard delete + scrub everywhere, without repeating the forgotten value; log keeps pseudonymised ids and redacts emails/phones/ID numbers/names.

**4(e) Token budget.** Window 3,000 = 400 reply reserve + 2,600 input. Planned split (max): system/rules ≈ 400–450, tool list ≈ 250, task state ≈ 100, long-term memory ≤ 5 items ≈ 100, summary ≤ 120, recent history ≈ 400–600, observations ≈ 600, user text ≤ 400; measured averages ⟨Fig. A⟩. **Priority strategy**: few-shot examples → old history → summary → low-ranked memories → compress then drop old observations → middle-truncate user text; rules, tools, task state and the latest user message are pinned. **FIFO** alternative drops whatever comes first after the system prompt. ⟨Compare from fifo / stress tables⟩.

## 5. Model, cost and reliability (Task 5)
**5(a)** ⟨Fig. B / table: qwen2.5:3b-instruct vs llama3.2:3b — pass rate, frame accuracy, median latency, tokens⟩. Recommendation: ⟨…⟩.
**5(b)** Optimisation: rule-based fast path (yes/no/greetings/"what do you remember") + deterministic replies for confirmations and refusals skip LLM calls: ⟨tokens and latency with/without⟩.
**5(c)** Monthly cost with 1,200 conversations/day × 30 days, measured tokens per conversation × 1.5, priced at gpt-oss-20b (Groq) rates ⟨table⟩ — before vs after optimisation.

## 6. Special challenge and own improvement (Task 6)
Small context window is implemented in code (`budget.py`, Ollama `num_ctx=3000`, cut report every turn, `/budget`). Edge cases: a ~3,000-token pasted message (T40) and a 1,500-token stress run. Expected vs actual: ⟨…⟩. Design decision forced by the challenge: ⟨e.g. ReAct prompt carries only the latest customer message + task state instead of chat history⟩.
Own improvement — deterministic date resolver (`dates.py`): ⟨table Task 6⟩.

## 7. Report items
**7(a) Response quality.** Sample of 30 replies from the final run, rated 1–5 on correctness, groundedness, helpfulness/next step, and tone by two members independently (disagreements discussed) — ⟨results⟩; plus the automatic checks of 2(a).
**7(b) Failures and lessons learned.** ⟨3 most important failures with log lines⟩. Next steps: ⟨…⟩.
**7(c) Evidence appendix.** Screenshots: confirmation before change (T21), recovery from failure (T37/T22), memory after restart (R1 session 2 and T39).

## Known limitations
⟨…⟩

## AI assistance disclosure
Parts of the code scaffold and this report draft were produced with the help of an AI assistant (Claude). All members reviewed, ran and modified the code they own, and can explain it; every result was produced by running our own code (log included).

## Contribution matrix
| BITS ID | Part owned | Files / functions | Commits / PRs | Video timestamps |
|---|---|---|---|---|
| ⟨ID1⟩ | Agent, ReAct, router, baseline (Tasks 1, 3) | `agent.py` | ⟨links⟩ | ⟨mm:ss–mm:ss⟩ |
| ⟨ID2⟩ | Understanding & prompting, date resolver (Tasks 2, 6b) | `nlu.py`, `dates.py`, `prompts/`, `exp_nlu.py`, `exp_prompt.py` | | |
| ⟨ID3⟩ | State & memory, privacy (Task 4a–d) | `state.py`, `memory.py`, `exp_memory.py` | | |
| ⟨ID4⟩ | Tools/DB, token budget, models & cost (Tasks 3a, 4e, 5, 6a) | `tools.py`, `db.py`, `budget.py`, `llm.py`, `analyze.py` | | |
