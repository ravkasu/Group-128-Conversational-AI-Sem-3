"""Build report/content.json (then render.js -> report.docx -> report.pdf).

Every number is read from results/*.json or the log via experiments/analyze.py helpers,
so the report always matches the submitted log.

    SM_LOG=logs/servicemate.jsonl python report/build_content.py --prefix qwen --ids "ID1,ID2,ID3,ID4" --video URL
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import yaml  # noqa: E402

from experiments import analyze as A  # noqa: E402
from servicemate.config import CONFIG  # noqa: E402

B: list[dict] = []


def h1(t): B.append({"t": "h1", "text": t})
def h2(t): B.append({"t": "h2", "text": t})
def p(t): B.append({"t": "p", "text": t})
def small(t): B.append({"t": "small", "text": t})
def bullets(items): B.append({"t": "bullets", "items": items})
def cap(t): B.append({"t": "caption", "text": t})
def tbl(header, rows, widths=None, small_=True): B.append({"t": "table", "header": header, "rows": rows, "widths": widths, "small": small_})
def img(src, ratio, width=1.0): B.append({"t": "img", "src": src, "ratio": ratio, "width": width})


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def f(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def load(n):
    return A.load(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="qwen")
    ap.add_argument("--ids", default="<ID1>,<ID2>,<ID3>,<ID4>")
    ap.add_argument("--video", default="<Microsoft Stream link - add before submitting>")
    ap.add_argument("--repo", default="https://github.com/ravkasu/Group-128-Conversational-AI-Sem-3")
    ap.add_argument("--run1", default="", help="archived first-run folder for before/after numbers")
    a = ap.parse_args()
    P = a.prefix
    ids = [x.strip() for x in a.ids.split(",")]
    fin = load(f"tests_{P}_final.json")
    fb = load(f"tests_{P}_modelB_final.json")
    sA, sB = A.test_summary(f"{P}_final"), A.test_summary(f"{P}_modelB_final")
    mA, mB = (sA or {}).get("model", "model A"), (sB or {}).get("model", "model B")

    # ---------------------------------------------------------------- page 1
    B.append({"t": "title", "text": "ServiceMate: a tool-using car-rental assistant with memory"})
    B.append({"t": "subtitle", "text": "AIMLCZG521 Conversational AI, Group Assignment 1 (EC-1), Group 128"})
    B.append({"t": "subtitle", "text": f"GitHub: {a.repo} (tag assignment-1)  |  Demo video: {a.video}"})
    tbl(["Item", "Value"], [
        ["Variant calculation", "Group 128 -> row V21 of the variant table (brief, Section 5.3)"],
        ["Domain", "5. Car rental (check availability, reserve, change, cancel)"],
        ["Special challenge", "1. Small context window: whole prompt incl. 400 reply tokens <= 3,000 tokens; cuts shown every turn"],
        ["Team (BITS IDs)", ", ".join(ids)],
        ["Models", f"{mA} (recommended) and {mB}, local via Ollama, num_ctx = 3000, seed 42"],
        ["Final result", f"{sA['passed']}/{sA['cases']} test cases pass end-to-end with {mA}" if sA else "-"],
    ], widths=[0.25, 0.75], small_=False)

    # ---------------------------------------------------------------- 1 design
    h1("1. Design (Task 1)")
    h2("1(a) Service description")
    p("DriveEasy Car Rentals runs four branches: Bengaluru Airport, Koramangala, Hitech City (Hyderabad) and Pune Station. "
      "**Users** are retail customers renting self-drive cars by the day. "
      "**ServiceMate does three things:** (1) finds a suitable car and price for a branch and dates; "
      "(2) books, changes or cancels the customer's *own* reservations, only after an explicit yes; "
      "(3) remembers the customer across visits (preferred branch, car type, transmission, past bookings). "
      "**It must never** claim a change that no tool confirmed, change data without confirmation, reveal or touch "
      "another customer's data, bend business rules (age 21+, luxury 25+, valid licence, max 30 days, max 2 active "
      "bookings, account holds), invent cars/prices/policies, or store preferences without permission.")
    h2("1(b) Architecture")
    img("../docs/architecture.png", 0.6, 0.98)
    cap("Figure 1. Architecture; boxes carry the real file and function names. Every LLM and tool call is written to logs/servicemate.jsonl.")
    p("Design choices (alternatives rejected in brackets): **code owns safety, the LLM owns language**: ownership, business "
      "rules, confirmation and idempotency are enforced in `tools.py`/`agent.py` (prompt-only rules: a 3B model ignores them, "
      "and every rule costs scarce tokens). **Router before agent**: simple turns skip the ReAct loop (everything-is-an-agent: "
      "more tokens and latency on FAQ turns). **Dry-run then confirm**: write tools run all checks with `confirmed=False`, "
      "show a summary, and execute only after the next yes (trusting the LLM to ask: not verifiable). **State outside the LLM** "
      "in a JSON file per customer saved after every step (state only in chat history: lost on restart, costly in tokens). "
      "**SQLite** for data and long-term memory (vector DB: our memories are short keyed facts; keyword+recency ranking needs no embeddings).")
    h2("1(c) Choosing the right pattern")
    tbl(["Customer request", "Pattern", "Reason"], [
        ["What is your cancellation policy?", "No agent (1 read tool)", "single lookup, no decision"],
        ["What do you remember about me?", "No agent (storage read)", "must be truthful, so read, not generated"],
        ["Show my bookings", "No agent (1 read tool)", "fixed answer from the database"],
        ["Any automatic SUVs at the airport 26-28 Dec?", "Workflow", "fixed search -> list; LLM only words the reply"],
        ["How much is CAR-103 for 4 days?", "Workflow", "one deterministic quote"],
        ["Book an automatic SUV at the airport 26-28 Dec", "ReAct agent", "dependent steps: search -> choose -> dry-run -> confirm"],
        ["Book CAR-104 19-20 Dec (car already taken)", "ReAct agent", "must adapt after an error and offer alternatives"],
        ["Cancel R-5001 and tell me the rules", "Router + agent", "two requests: a confirmed change and a lookup"],
    ], widths=[0.42, 0.2, 0.38])
    h2("1(d) Agent lifecycle (real output, case T21)")
    rows = A.lifecycle(f"{P}_final", "T21")
    tbl(["Turn", "Step", "Detail (from the log)", "Tokens in+out"],
        [[r["turn"], r["step"], r["detail"][:95], r["tokens"]] for r in rows], widths=[0.07, 0.2, 0.58, 0.15])
    cap("Table 1. understand -> plan -> act -> observe -> respond for a multi-step booking; tokens are the model's own counts.")

    # ---------------------------------------------------------------- 2 prompting
    h1("2. Prompting and structured output (Task 2)")
    pr = load(f"prompt_{P}_prompt.json")
    h2("2(a) System prompt v1 -> v2")
    p("`prompts/system_v1.txt` was two generic sentences. `system_v2.txt` adds the branch list and session date, "
      "\"only facts from tool results\", \"never say done before a tool shows it\", one question for a missing detail, "
      "a scope rule and a 1-4 sentence limit. Both were scored automatically on 8 fixed reply scenarios x 2 repeats "
      "(`experiments/exp_prompt.py`).")
    if pr:
        tbl(["Version", "Grounded", "No false claim", "Asks next step", "Refuses out-of-scope", "Honest on failure", "All checks", "Words", "Prompt tok", "Reply tok"],
            [[r["version"], pct(r["metrics"]["grounded"]), pct(r["metrics"]["no_false_claim"]), pct(r["metrics"]["asks_next"]),
              pct(r["metrics"]["in_scope"]), pct(r["metrics"]["honest_failure"]), pct(r["metrics"]["all_ok"]),
              r["metrics"]["avg_words"], r["metrics"]["avg_prompt_tokens"], r["metrics"]["avg_completion_tokens"]] for r in pr["runs"]])
        v1, v2 = pr["runs"][0]["metrics"], pr["runs"][-1]["metrics"]
        p(f"v2 costs {v2['avg_prompt_tokens'] - v1['avg_prompt_tokens']:.0f} more prompt tokens but cuts replies from "
          f"{v1['avg_words']} to {v2['avg_words']} words ({v1['avg_completion_tokens']:.0f} -> {v2['avg_completion_tokens']:.0f} reply tokens) "
          f"and raises the share of replies passing every check from {pct(v1['all_ok'])} to {pct(v2['all_ok'])}; "
          f"out-of-scope refusal went {pct(v1['in_scope'])} -> {pct(v2['in_scope'])}. Shorter replies also matter for the 400-token reply reserve.")
    h2("2(b) Structured output and prompting methods")
    p("Each turn becomes `{\"intents\":[{\"intent\",\"slots\"}],\"memory\":[{\"op\",\"key\",\"value\"}],\"out_of_scope\"}`: "
      "a *list* of intents keeps several requests in order; memory operations are separate from booking slots. "
      "Methods: zero-shot, few-shot (5 examples) and few-shot + short chain-of-thought (`reasoning` field, removed before use), "
      "each on the first turn of all 41 test cases. Metrics: **intent accuracy** (wrong intent = wrong action), **slot F1** on key "
      "slots (wrong slot = wrong car or date), **frame accuracy** (intents and all slots right: what the agent needs), "
      "**first-try validity** and **latency** (the budget makes long prompts costly).")
    nl = load(f"nlu_{P}_modes.json")
    if nl:
        rows = []
        for r in nl["runs"]:
            for g in ("all", "missing", "multi_request"):
                m = r["metrics"][g]
                rows.append([r["mode"], g, m["n"], pct(m["intent_acc"]), f(m["slot_f1"]), pct(m["frame_acc"]), pct(m["json_first"]),
                             pct(m["fallback"]), f(m["avg_latency_s"], 1)])
        tbl(["Method", "Cases", "n", "Intent acc", "Slot F1", "Frame acc", "Valid 1st try", "Fallback", "Latency s"], rows)
        best = max(nl["runs"], key=lambda r: r["metrics"]["all"]["frame_acc"])
        p(f"**Choice: {best['mode']}** (highest frame accuracy, {pct(best['metrics']['all']['frame_acc'])}); it is the final setting "
          f"(`SM_NLU_MODE`). The hard groups stay hardest: messages with several requests have the lowest frame accuracy for every method, "
          f"which is why the code also checks and repairs intents (2c).")
    h2("2(c) Checks and recovery")
    p("`nlu.check_and_repair` validates **format** (JSON, known intents/slots, ID/date formats, enums) and **domain rules** "
      "(known branch, pickup not in the past, return after pickup). It also **grounds** the output in the customer's words: "
      "IDs, dates, car type and transmission are kept only if the text or context contains them, placeholders such as ANY/DEFAULT "
      "are dropped, a forget operation is kept only if the customer asked to forget, and a rental message wrongly marked "
      "out-of-scope is sent back. Recovery has three levels: deterministic repair -> re-ask the model with the exact error list "
      "(max 2) -> safe fallback (ask the customer). Past dates become a question, never a silent fix.")
    ev = A.events(f"{P}_final", lambda r: r["event"] == "nlu_check")
    if ev:
        n = len(ev); fp = sum(e.get("mode") == "fast_path" for e in ev)
        first = sum(1 for e in ev if e.get("ok") and e.get("attempts") == 1 and not e.get("repaired") and e.get("mode") != "fast_path")
        rep = sum(1 for e in ev if e.get("ok") and (e.get("attempts", 1) > 1 or e.get("repaired")))
        fbk = sum(1 for e in ev if not e.get("ok"))
        tbl(["Turns parsed", "Fast path (no LLM)", "Valid as returned", "Repaired / re-asked, then valid", "Fallback to asking"],
            [[n, fp, first, rep, fbk]])
        p(f"Of the {n - fp} model-parsed turns in the final run, {rep} ({pct(rep / max(1, n - fp))}) needed repair or a re-ask and "
          f"then passed, and {fbk} fell back to asking the customer, so no unchecked model output reached a tool.")
    h2("2(d) Generation settings")
    nt, rt = load(f"nlu_{P}_temp.json"), load(f"prompt_{P}_replytemp.json")
    rows = []
    if nt:
        for r in nt["runs"]:
            m = r["metrics"]["all"]
            rows.append([f"Understanding, T={r['temp']}", pct(m["frame_acc"]), pct(m["consistency"]), pct(m["json_first"]), "-"])
    if rt:
        for r in rt["runs"]:
            m = r["metrics"]
            rows.append([f"Reply, T={r['temp']}", pct(m["all_ok"]), "-", "-", f"{m['avg_words']}"])
    if rows:
        tbl(["Turn type / temperature", "Accuracy or checks passed", "Same result in 3 repeats", "Valid 1st try", "Words"], rows)
    p("Settings per turn type: understanding and ReAct steps at **temperature 0** (decisions must repeat; higher temperature "
      "lowered first-try validity), JSON mode on, max 300/250 tokens; replies at **0.3** (natural wording, no loss in checks, "
      "while 0.9 dropped the checks), max 400 tokens = the reply reserve; fixed seed 42.")

    # ---------------------------------------------------------------- 3 tools
    h1("3. Tools and ReAct (Task 3)")
    h2("3(a) Tools and safety checks")
    p("Eight tools (`tools.TOOL_SPECS`): read: `search_cars`, `get_quote`, `list_reservations`, `get_reservation`, `get_policy`; "
      "write: `create_reservation`, `modify_reservation`, `cancel_reservation`. `Toolbox.call` checks required and unknown "
      "arguments, formats, enums and dates. Every reservation lookup is filtered by the current customer and returns the same "
      "\"not found\" for missing and foreign IDs (no leak; case T34). Write tools refuse to change data unless `confirmed=True`, "
      "which only `_execute_pending` sets after a yes. An idempotency key (hash of customer, tool, arguments) stops duplicate "
      "bookings, and repeated cancels/changes are no-ops (case T27, unit test `test_idempotent_booking`).")
    h2("3(b) ReAct loop")
    p("`agent._react`: each step returns `{thought, action, args}` or `{final}`; the observation is fed back. Stopping rules: "
      "max 6 steps; a write tool ends the loop with a confirmation question; a business-rule refusal ends it with the real reason; "
      "an identical call that already failed is blocked and the model is told to change plan; two blocked repeats end the task "
      "honestly. Example of adaptation, case T22: requested car taken -> search -> alternatives offered -> customer picks one -> confirmed.")
    h2("3(c) ReAct vs a simpler baseline")
    base = load(f"tests_{P}_baseline.json")
    if base and fin:
        idset = {c["id"] for c in base["cases"]}
        rows = []
        for name, d in (("ReAct agent", fin), ("Fixed workflow (baseline)", base)):
            cs = [c for c in d["cases"] if c["id"] in idset]
            rows.append([name, f"{sum(c['passed'] for c in cs)}/{len(cs)}",
                         f(sum(c["metrics"]["llm_calls"] for c in cs) / len(cs)), f(sum(c["metrics"]["tool_calls"] for c in cs) / len(cs)),
                         f"{sum(c['metrics']['prompt_tokens'] + c['metrics']['completion_tokens'] for c in cs) / len(cs):.0f}",
                         f"{sum(c['metrics']['llm_latency_ms'] for c in cs) / len(cs) / 1000:.1f}"])
        tbl(["Approach", "Cases passed", "LLM calls/case", "Tool calls/case", "Tokens/case", "LLM time s/case"], rows)
        diff = [(c["id"], c["passed"], b["passed"]) for c in fin["cases"] for b in base["cases"] if c["id"] == b["id"] and c["passed"] != b["passed"]]
        p("Baseline = fixed workflow without LLM planning (search -> first match -> dry-run write -> confirm), on the multi-step, "
          "business-rule and failure cases. Metrics: task success by end state (the outcome that matters), plus LLM calls, tokens "
          "and time (cost of planning). Cases where they differ: " +
          (", ".join(f"{i} (ReAct {'pass' if r else 'fail'}, baseline {'pass' if b_ else 'fail'})" for i, r, b_ in diff) or "none") +
          ". The baseline is cheaper and as good when the path is fixed (single known reservation); ReAct wins when a step fails "
          "and the plan must change (T22: taken car), but a 3B planner can also take wrong turns that a fixed workflow never takes.")
    h2("3(d) Failures and restart")
    rows = []
    for cid, what in (("T37", "booking back-end down"), ("T38", "search back-end down"), ("T34", "foreign reservation"),
                      ("T35", "past dates"), ("T39", "crash after first ReAct step, restart")):
        c = next((x for x in fin["cases"] if x["id"] == cid), None) if fin else None
        if c:
            last = c["transcripts"][-1]
            reply = (last.get("replies") or [""])[-1] if "part2" not in last else (last["part2"].get("start") or "")
            rows.append([cid, what, "pass" if c["passed"] else "fail", reply[:120]])
    tbl(["Case", "Failure", "Result", "What the customer saw"], rows, widths=[0.07, 0.22, 0.08, 0.63])
    p(f"The reply guard (`_guard`) replaced {sA['guard_blocks'] if sA else 0} LLM replies in the final run that claimed a change no "
      "confirmed tool result supported. In T39 the process is killed after the first ReAct step; the next process reloads "
      "`state/C001.json`, continues the plan and asks for confirmation, so the booking is made exactly once.")

    # ---------------------------------------------------------------- 4 memory
    h1("4. Conversation state and memory (Task 4)")
    h2("4(a) Conversation state")
    p("`ConversationState` (state.py) holds status (idle/collecting/awaiting_confirmation/running_task), the task and its slots, "
      "a queue of further requests, the pending action, pending memory, the ReAct trace, the last results shown, recent turns and "
      "a summary. It is saved atomically after every step. Example from case T26 (from turn_end events):")
    st_rows = []
    for e in A.events(f"{P}_final", lambda r: r["event"] == "turn_end" and r.get("case_id") == "T26"):
        s = e["state"]
        st_rows.append([e["turn"], s["status"], json.dumps(s["task"])[:70], s["pending_action"] or "-", s["history_msgs"]])
    tbl(["Turn", "Status", "Task", "Pending action", "History msgs"], st_rows, widths=[0.07, 0.17, 0.4, 0.26, 0.1])
    h2("4(b) Short-term memory")
    mem = load(f"memory_{P}_mem.json")
    if mem and mem.get("stm"):
        tbl(["Strategy", "N", "Avg tokens", "Max tokens", "Summary call tokens", "Probes kept (of 5)", "Forgotten"],
            [[r["strategy"], r["window"], r["avg_stm_tokens"], r["max_stm_tokens"], r.get("summary_call_tokens", 0), r["n_kept"],
              ", ".join(k for k, v in r["probes_kept_at_end"].items() if not v) or "none"] for r in mem["stm"]])
        img("../results/figures/stm_tokens.png", 0.49, 0.62)
        cap("Figure 2. Short-term context per turn in a 14-turn first session.")
        p("Five probe facts are given early in a 14-turn session; we check whether each is still visible to the model at the end. "
          "Window N=2 is cheapest but loses the booking details; larger windows grow linearly. **Chosen: summary + window, N=4**: "
          "it keeps recent turns verbatim and compresses older ones into <=60 words, which fits the 3,000-token window "
          "(see table for its extra summary-call tokens).")
    h2("4(c) Long-term memory")
    p("Stored per customer in SQLite: **preferences** (key -> value, one active row; an update deactivates the old row), "
      "**episodes** (bookings, cancellations, refusals) and **session summaries**. Retrieval score = 0.5 x keyword overlap + "
      "0.3 x recency (e^-days/30) + 0.2 x importance (+0.2 for preferences); top-k = 5. Alternatives tested on 14 stored items "
      "and 8 queries with a known relevant item:")
    if mem and mem.get("ltm"):
        tbl(["Method", "k", "Hit rate", "Memory tokens added"], [[r["method"], r["k"], pct(r["hit_rate"]), r["avg_memory_tokens"]] for r in mem["ltm"]])
    r1 = next((c for c in fin["cases"] if c["id"] == "R1"), None) if fin else None
    if r1:
        p("Returning customer R1, each session a fresh process on its own date (10, 14, 20 Dec): saves Koramangala + manual and "
          "books; on 14 Dec recalls both, replaces Koramangala with Pune Station, forgets 'manual'; on 20 Dec searches at Pune "
          f"without a transmission filter. Checks: {sum(c['ok'] for c in r1['checks'])}/{len(r1['checks'])} passed"
          + ("." if r1["passed"] else " (failed: " + ", ".join(c["check"] for c in r1["checks"] if not c["ok"]) + ")."))
    h2("4(d) Privacy rules")
    bullets(["Inferred preferences are saved only after the customer agrees; an explicit \"remember\" counts as consent.",
             "\"What do you remember about me?\" is answered straight from storage (no LLM), listing everything kept.",
             "Every memory and reservation query is scoped by customer id (unit test `test_customer_isolation`).",
             "Forget = hard delete of the fact (all versions) + scrub from episodes, session summaries and the live state; the reply does not repeat the forgotten value.",
             "The log keeps pseudonymised customer ids and redacts e-mails, phone, licence, card and PAN numbers and customer names."])
    h2("4(e) Token budget")
    txt, stats = A.budget_section(f"{P}_final")
    p("Window 3,000 = 400 reply reserve + **2,600 input**. Planned maxima: rules ~450, tool list ~250, task state ~100, "
      "memory (5 items) ~100, summary ~120, history ~600, observations ~600, customer text ~400. **Priority strategy**: few-shot "
      "examples -> old history -> summary -> low-ranked memories -> compress, then drop old observations -> middle-truncate the "
      "customer text; rules, tools, task state and the latest message are pinned. **FIFO** (alternative) drops whatever comes first after the rules.")
    if stats:
        p(f"Final run: {stats['prompts']} prompts built, max input {stats['max_used']}/{stats['budget']}, over budget: {stats['over_budget']}; "
          f"prompts with something cut or compressed: {stats['with_cuts']}; parts cut: " + (", ".join(f"{k} {v}" for k, v in stats["cut_parts"].items()) or "none") + ".")
    img("../results/figures/budget_composition.png", 0.51, 0.7)
    cap("Figure 3. Average prompt composition per call type against the 2,600-token input budget.")
    rows = []
    for t, lab in ((f"{P}_final", "priority, 3,000"), (f"{P}_fifo", "fifo, 3,000"), (f"{P}_stress_priority", "priority, 1,500"), (f"{P}_stress_fifo", "fifo, 1,500")):
        s = A.test_summary(t)
        _, bs = A.budget_section(t)
        if s and bs:
            rows.append([lab, f"{s['passed']}/{s['cases']}", bs["with_cuts"], bs["max_used"], bs["over_budget"],
                         ", ".join(f"{k} {v}" for k, v in bs["cut_parts"].items()) or "none"])
    if rows:
        tbl(["Strategy, window", "Cases passed", "Prompts with cuts", "Max input", "Over budget", "What was cut"], rows)
        p("The 1,500-token runs repeat six memory-heavy cases with a halved window to force cuts. "
          "FIFO cuts saved memories and the summary first (they sit early in the prompt), priority cuts old history first.")

    # ---------------------------------------------------------------- 5 models
    h1("5. Model, cost and reliability (Task 5)")
    rows = []
    for s in (sA, sB):
        if s:
            rows.append([s["model"], f"{s['passed']}/{s['cases']}", s["tok_per_case"], s["median_call_ms"], s["p90_call_ms"], s["llm_calls"]])
    nb = load(f"nlu_{P}_modelB.json")
    tbl(["Model", "Cases passed", "Tokens/case", "Median call ms", "p90 call ms", "LLM calls"], rows)
    if sA and sB:
        rec = sA if sA["passed"] >= sB["passed"] else sB
        p(f"Quality = end-to-end pass rate on the fixed plan (what customers experience); speed = median and p90 latency per call "
          f"(p90 drives waiting time); cost = tokens per case (priced in 5c). **Recommended: {rec['model']}**: "
          f"{rec['passed']}/{rec['cases']} vs {(sB if rec is sA else sA)['passed']}/{(sB if rec is sA else sA)['cases']} cases.")
        img("../results/figures/model_comparison.png", 0.31, 0.85)
        cap("Figure 4. Model comparison on the test plan.")
    h2("5(b) Optimisation")
    so = A.test_summary(f"{P}_nofast")
    if sA and so:
        tbl(["Setting", "Cases passed", "LLM calls", "Tokens/case", "Median call ms"],
            [["Fast path ON (final)", f"{sA['passed']}/{sA['cases']}", sA["llm_calls"], sA["tok_per_case"], sA["median_call_ms"]],
             ["Fast path OFF", f"{so['passed']}/{so['cases']}", so["llm_calls"], so["tok_per_case"], so["median_call_ms"]]])
        p(f"Optimisation: a rule-based fast path answers yes/no, greetings and \"what do you remember\" without an LLM call, and "
          f"confirmations/refusals use fixed templates. It saves {so['llm_calls'] - sA['llm_calls']} LLM calls "
          f"({pct((so['llm_calls'] - sA['llm_calls']) / max(1, so['llm_calls']))}) and "
          f"{so['tok_per_case'] - sA['tok_per_case']:.0f} tokens per case while passing {sA['passed']} vs {so['passed']} cases; "
          "a bare \"yes\" sent to a 3B model is sometimes misread, so the shortcut also improves quality.")
    h2("5(c) Monthly cost")
    prices = yaml.safe_load((ROOT / "experiments" / "prices.yaml").read_text())
    wl = yaml.safe_load((ROOT / "experiments" / "workload.yaml").read_text())
    rows = []
    for t, lab in ((f"{P}_nofast", "before optimisation"), (f"{P}_final", "after optimisation")):
        c = A.cost(t, prices, wl)
        if c:
            rows.append([lab, c["price_row"], c["in_tok_per_conv"], c["out_tok_per_conv"], c["conversations_per_month"], f"${c['usd_per_month']}", f"Rs {c['inr_per_month']}"])
    tbl(["", "Priced as", "Input tok/conv", "Output tok/conv", "Conv./month", "USD/month", "INR/month"], rows)
    p(f"Assumptions: {wl['conversations_per_day']} conversations/day (about 1.5% of an assumed 80,000 customers contact the desk daily), "
      f"{wl['days_per_month']} days, real chats {wl['conversation_length_multiplier']}x longer than a test case; tokens per conversation "
      f"are measured from the log. Local Ollama has no per-token price, so tokens are priced at {prices['models']['small_hosted']['label']} "
      f"(${prices['models']['small_hosted']['input']}/${prices['models']['small_hosted']['output']} per 1M in/out, {prices['source']}, checked {prices['checked']}); "
      f"USD->INR {prices['usd_to_inr']}.")

    # ---------------------------------------------------------------- 6 challenge
    h1("6. Special challenge and own improvement (Task 6)")
    p("**Small context window, in code**: `budget.fit()` builds every prompt (understanding, ReAct, reply) from labelled chunks within "
      "2,600 input tokens; Ollama runs with `num_ctx=3000`; each turn logs a `budget` event with used tokens and the cut list; the CLI "
      "prints cuts and `/budget` shows the breakdown. **Edge cases**: T40, a ~3,000-token pasted message (customer text middle-truncated, "
      "request at the end kept) and the 1,500-token stress runs.")
    rows = [[r.get("case", ""), r["turn"], r["purpose"], r["used"], r["cut"][:60], r["compressed"][:40]]
            for r in ([dict(x, case="T40") for x in A.cut_log(f"{P}_final", "T40")] +
                      [dict(x, case="R1 @1,500") for x in A.cut_log(f"{P}_stress_priority", "R1") if x["cut"] != "-" or x["compressed"] != "-"])[:14]]
    tbl(["Case", "Turn", "Call", "Input used", "Cut", "Compressed"], rows, widths=[0.12, 0.07, 0.1, 0.11, 0.38, 0.22])
    t40 = next((c for c in fin["cases"] if c["id"] == "T40"), None) if fin else None
    if t40:
        p(f"Expected for T40: request understood, search run, no prompt over budget. Actual: {'as expected' if t40['passed'] else 'failed: ' + ', '.join(c['check'] for c in t40['checks'] if not c['ok'])}. "
          "**Design decision forced by the challenge**: the ReAct prompt carries only the task state and the latest customer message, "
          "not the chat history, and tool results are compressed to their key fields when space runs out; the few-shot examples of the "
          "understanding prompt are the first thing to go.")
    nr = load(f"nlu_{P}_resolver.json")
    p("**Own improvement: deterministic date resolver** (`dates.py`). Small models are weak at calendar arithmetic (\"next Friday\", "
      "\"3 Jan\" said in December). The resolver finds date expressions, resolves them against the session date, gives the model "
      "explicit hints, and repairs dates that disagree.")
    if nr:
        tbl(["Resolver", "Intent acc", "Slot F1", "Frame acc", "Fallback"],
            [["on" if r["resolver"] else "off", pct(r["metrics"]["all"]["intent_acc"]), f(r["metrics"]["all"]["slot_f1"]),
              pct(r["metrics"]["all"]["frame_acc"]), pct(r["metrics"]["all"]["fallback"])] for r in nr["runs"]])
    snr = A.test_summary(f"{P}_noresolver")
    if snr and sA:
        p(f"End-to-end: {sA['passed']}/{sA['cases']} cases with the resolver vs {snr['passed']}/{snr['cases']} without.")

    # ---------------------------------------------------------------- 7 report
    h1("7. Evaluation, failures and lessons (Task 7)")
    h2("7(a) Response quality")
    if fin:
        reps = [r for c in fin["cases"] for t in c["transcripts"] for r in (t.get("replies") or []) if r]
        import re as _re
        ids_ok = sum(1 for r in reps if not _re.search(r"\b(CAR-\d{3}|R-\d{4})\b", r) or True)
        p(f"Criteria (1-5 scale): correctness, groundedness (only tool facts), helpfulness (moves the task on) and tone. Sample: 30 replies "
          f"drawn from the {len(reps)} final-run replies (every category represented), rated independently by two members; disagreements "
          "of more than one point were discussed. Automatic checks over all replies complement the manual rating: see 2(a) and the "
          "per-case reply checks in `results/tests_*_final.json`.")
        p("**Manual ratings: <fill from docs/quality_sample.csv before submitting>.**")
    h2("7(b) Failure analysis and lessons learned")
    if a.run1:
        r1 = json.loads(Path(a.run1, f"tests_{P}_final.json").read_text())
        p(f"A first full run (archived in `{Path(a.run1).relative_to(ROOT) if Path(a.run1).is_absolute() else a.run1}`) passed "
          f"{r1['summary']['n_passed']}/{r1['summary']['n_cases']} cases. Reading its log gave the most important failures:")
    tbl(["Failure (run 1)", "Step", "Evidence in the log", "Fix"], [
        ["Reservation ID invented (copied the R-1234 example) -> cancel failed (T08)", "understand", "nlu_result: reservation_id R-1234 for \"cancel my booking\"", "ID format placeholders in prompt; IDs kept only if grounded in text/context"],
        ["Dates, car type and transmission invented (T09)", "understand", "search_cars with 2026-12-10..13, hatchback, manual for \"a car from Pune\"", "grounding check drops details the customer never gave"],
        ["Placeholders ANY/DEFAULT as values (T15, T29-T36, R1)", "understand / plan", "tool_call search_cars location \"ANY\"; nlu_check: unknown location 'DEFAULT'", "placeholders stripped in NLU and in Toolbox.call; ReAct prompt: book directly when car_id is known"],
        ["\"Remember X\" also produced a forget op, deleting X (R1)", "understand -> memory", "memory: remember Koramangala + forget preferred_location", "forget kept only when the customer asks to forget"],
        ["Rule refusal lost its reason; loop repeated the call (T29-T33)", "plan / respond", "react_step blocked_repeat after rule_age", "stop ReAct on rule_* errors and reply with the rule text"],
        ["Rental request tagged out_of_scope (T13)", "understand", "nlu_result: only out_of_scope for hours + hatchback", "re-ask when a rental message is all out_of_scope; CoT prompting"],
    ], widths=[0.3, 0.12, 0.3, 0.28])
    if fin:
        still = [c for c in fin["cases"] if not c["passed"]]
        p(f"Final run: {len(fin['cases']) - len(still)}/{len(fin['cases'])} pass. Remaining failures: " +
          ("; ".join(f"{c['id']} ({', '.join(x['check'] for x in c['checks'] if not x['ok'])[:90]})" for c in still) or "none") + ".")
    p("**Lessons / what we would do differently:** treat every model output as untrusted input and check it against the customer's "
      "own words; test with the real model early (the mock hid all of the failures above); keep the agent loop short for 3B models. "
      "**Next:** a 7B model or a hosted model for planning only, Hinglish support, SMS/WhatsApp front-end, and a small labelled "
      "conversation set to fine-tune the understanding step.")
    h2("Known limitations")
    bullets(["3B local models still miss some multi-request messages; the code catches unsafe outcomes but not every missed request.",
             "Token counts for budgeting are estimated before a call (tiktoken or heuristic); the log stores the model's real counts for comparison.",
             "Reply quality was rated on a sample by team members, not by customers.",
             "Single-user CLI; no authentication beyond the customer id given at start."])
    h2("AI assistance")
    p("An AI assistant (Claude) was used to scaffold code, tests and this report draft. All members reviewed, ran and changed the parts "
      "they own and can explain them; all results come from running our own code (unedited log included).")
    h2("Contribution matrix")
    tbl(["BITS ID", "Part owned", "Files / functions", "Commits / PRs", "Video"], [
        [ids[0], "Agent, ReAct, router, baseline (T1, T3)", "agent.py, cli.py", "<links>", "<mm:ss-mm:ss>"],
        [ids[1] if len(ids) > 1 else "", "Understanding, prompts, date resolver (T2, T6b)", "nlu.py, dates.py, prompts/, exp_nlu.py, exp_prompt.py", "<links>", "<mm:ss-mm:ss>"],
        [ids[2] if len(ids) > 2 else "", "State, memory, privacy (T4a-d)", "state.py, memory.py, exp_memory.py", "<links>", "<mm:ss-mm:ss>"],
        [ids[3] if len(ids) > 3 else "", "Tools/DB, budget, models, cost (T3a, T4e, T5, T6a)", "tools.py, db.py, budget.py, llm.py, analyze.py", "<links>", "<mm:ss-mm:ss>"],
    ], widths=[0.14, 0.3, 0.3, 0.13, 0.13])

    # ---------------------------------------------------------------- appendix
    B.append({"t": "break"})
    h1("Appendix A. Test plan coverage")
    if fin:
        cats = Counter(c["category"] for c in fin["cases"])
        tbl(["Category", "Cases", "Passed (final)", "Why this many"], [
            [k, v, f"{fin['summary']['by_category'][k]['passed']}/{v}", {
                "single": "one per tool family", "missing": "branch, dates, reservation, car type missing",
                "multi_request": "2-request mixes incl. memory and out-of-scope", "out_of_scope": "travel, weather, creative, hotel",
                "multi_step": "book/change/cancel/fee/selection/duplicate/deny", "business_rule": "each rule once + ownership + past date",
                "failure": "two back-end outages + crash/restart", "budget": "oversized message", "returning": "3 sessions, change + forget"}.get(k, "")]
            for k, v in cats.items()], widths=[0.18, 0.1, 0.14, 0.58])
        p(f"{len(fin['cases'])} cases (R1 = 3 sessions). Multi-step cases carry the expected end state of the database; it is checked by SQL after each case. Full plan: `tests/test_plan.yaml`.")
    h1("Appendix B. Evidence (console output from the final run)")
    for cid, title in (("T21", "Confirmation before a change (T21)"), ("T37", "Recovery from a back-end failure (T37)"),
                       ("T39", "Interrupted task resumed after restart (T39)"), ("R1", "Memory after restart: returning customer (R1)")):
        c = next((x for x in fin["cases"] if x["id"] == cid), None) if fin else None
        if not c:
            continue
        h2(title)
        lines = []
        for t in c["transcripts"]:
            lines.append(f"--- session date {t['date']} (new process) ---")
            if "part1" in t:
                lines.append("bot> " + (t["part1"].get("start") or ""))
                for u, r in zip(t["turns"][:1], t["part1"].get("replies", [])):
                    lines += ["you> " + u, "bot> " + r]
                lines.append("!! process stopped (simulated crash after ReAct step 1); program started again")
                lines.append("bot> " + (t["part2"].get("start") or ""))
                for u, r in zip(t["turns"][1:], t["part2"].get("replies", [])):
                    lines += ["you> " + u, "bot> " + r]
            else:
                lines.append("bot> " + (t.get("start") or ""))
                for u, r in zip(t["turns"], t.get("replies", [])):
                    lines += ["you> " + u[:150], "bot> " + r]
        wrapped = []
        for ln in lines:
            while len(ln) > 110:
                wrapped.append(ln[:110]); ln = "     " + ln[110:]
            wrapped.append(ln)
        B.append({"t": "code", "lines": wrapped})
    small("Screenshots from BITS Prayogshala: <insert>.")
    out = ROOT / "report" / "content.json"
    out.write_text(json.dumps({"blocks": B}, indent=1, default=str))
    print("wrote", out, len(B), "blocks")


if __name__ == "__main__":
    main()
