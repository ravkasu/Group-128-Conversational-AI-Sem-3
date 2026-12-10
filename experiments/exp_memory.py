"""Task 4b (short-term memory strategies) and Task 4c (long-term retrieval alternatives).

Part A - short-term, on the FIRST session of a long conversation (14 turns, customer C006):
   strategies: window(2), window(4), window(6), summary_window(4)
   per turn we record the tokens of the short-term context and which 'probe facts' given
   early in the session are still visible to the model (in verbatim history or summary).
       python -m experiments.exp_memory --tag mem_qwen --part stm

Part B - long-term retrieval (no LLM needed, deterministic):
   a customer with 14 stored items (facts + episodes + summaries over 3 months) and 8
   queries with a known relevant item. Compare ranked vs recency vs all at k=3,5:
   hit@k and tokens added to the prompt.
       python -m experiments.exp_memory --tag mem_qwen --part ltm
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from servicemate import logger  # noqa: E402
from servicemate.config import CONFIG  # noqa: E402
from servicemate.db import init_db  # noqa: E402
from servicemate.llm import LLM, count_tokens  # noqa: E402
from servicemate.memory import LongTermMemory  # noqa: E402

SESSION = [
    "Hi, I'm planning a family trip to Mysore.",
    "We are 6 people, so I need a big car.",
    "Do you have an SUV at Koramangala from 27 Dec to 29 Dec?",
    "What is the deposit?",
    "And what about the fuel policy?",
    "What are your opening hours?",
    "Is there a discount for longer rentals?",
    "What is the age rule for drivers?",
    "Show my bookings",
    "How much is CAR-203 from 27 Dec to 29 Dec?",
    "Book CAR-203 from 27 Dec to 29 Dec",
    "yes",
    "What is the cancellation policy?",
    "Thanks, that's all",
]
PROBES = {"trip to Mysore": ["mysore"], "6 people": ["6 people", "six"], "Koramangala": ["koramangala", "blr-kor"],
          "CAR-203": ["car-203"], "dates 27-29 Dec": ["27 dec", "2026-12-27"]}


def run_stm(tag, strategy, window, llm):
    from servicemate.agent import ServiceMate
    work = ROOT / "runs" / tag / f"stm_{strategy}_{window}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    CONFIG.state_dir = str(work / "state")
    CONFIG.stm_strategy, CONFIG.stm_window_turns, CONFIG.run_tag = strategy, window, tag
    conn = init_db(str(work / "db.sqlite"), reset=True)
    logger.set_context(case_id="STM", exp=f"{strategy}_{window}")
    bot = ServiceMate("C006", "2026-12-10", llm=llm, conn=conn)
    bot.stm.strategy, bot.stm.window = strategy, window
    bot.start()
    per_turn = []
    for i, t in enumerate(SESSION):
        bot.handle(t)
        ctx = " ".join(m["content"] for m in bot.stm.render()).lower()
        kept = {name: any(k in ctx for k in keys) for name, keys in PROBES.items()}
        per_turn.append({"turn": i + 1, "stm_tokens": sum(count_tokens(m["content"]) for m in bot.stm.render()),
                         "kept": kept})
    final = per_turn[-1]["kept"]
    return {"strategy": strategy, "window": window,
            "avg_stm_tokens": round(sum(p["stm_tokens"] for p in per_turn) / len(per_turn), 1),
            "max_stm_tokens": max(p["stm_tokens"] for p in per_turn),
            "probes_kept_at_end": final, "n_kept": sum(final.values()), "per_turn": per_turn,
            "run_id": logger.run_id()}


def summary_cost(tag):
    """Summary-call tokens per strategy, read from the log."""
    cost = {}
    with open(CONFIG.log_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("run_tag") == tag and r.get("event") == "llm_call" and r.get("purpose") == "stm_summary":
                k = r.get("exp")
                cost[k] = cost.get(k, 0) + r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
    return cost


# ------------------------------------------------------------------ part B
LTM_FACTS = [("preferred_location", "Koramangala", "2026-09-01"), ("preferred_car_class", "suv", "2026-10-15"),
             ("contact_time", "evenings after 6 pm", "2026-08-20"), ("payment_note", "pays with corporate card", "2026-07-02"),
             ("other", "needs a child seat for her daughter", "2026-11-05")]
LTM_EPISODES = [("2026-08-12", "booking", "booked Hyundai Creta at Hitech City Hyderabad for a work trip"),
                ("2026-09-03", "cancellation", "cancelled Pune Station booking R-4410, no fee"),
                ("2026-10-02", "complaint", "complained the Pune car was not cleaned"),
                ("2026-10-20", "booking", "booked Toyota Innova at Koramangala for a family wedding in October"),
                ("2026-11-11", "refusal", "luxury car refused: licence check failed at counter"),
                ("2026-11-28", "booking", "booked Honda City at Bengaluru Airport for 3 days")]
LTM_SUMMARIES = [("2026-10-02", "Customer upset about car cleanliness in Pune, offered 10% voucher."),
                 ("2026-11-28", "Customer booked airport sedan, asked about fuel policy.")]
QUERIES = [("book an SUV for the weekend", "suv"), ("my complaint about the Pune car", "not cleaned"),
           ("do I need the child seat again", "child seat"), ("change my Hyderabad work trip car", "hitech city"),
           ("when should you call me back", "evenings"), ("pay the same way as before", "corporate card"),
           ("what did I rent for the wedding", "wedding"), ("book from my usual branch", "koramangala")]


def run_ltm(tag):
    work = ROOT / "runs" / tag
    work.mkdir(parents=True, exist_ok=True)
    conn = init_db(str(work / "ltm.sqlite"), reset=True)
    CONFIG.run_tag = tag
    m = LongTermMemory(conn, "C001", "2026-12-10")
    for k, v, d in LTM_FACTS:
        m.date = d
        m.remember(k, v)
    for d, kind, txt in LTM_EPISODES:
        m.date = d
        m.add_episode(kind, txt)
    for d, s in LTM_SUMMARIES:
        m.date = d
        m.add_session_summary(s)
    m.date = "2026-12-10"
    res = []
    for method in ("ranked", "recency", "all"):
        for k in (3, 5):
            if method == "all" and k == 5:
                continue
            hits, toks = 0, 0
            detail = []
            for q, expect in QUERIES:
                items = m.retrieve(q, k=k, method=method)
                txt = " ".join(i["text"] for i in items).lower()
                hit = expect in txt
                hits += hit
                toks += count_tokens(" ".join(f"Memory: {i['text']}" for i in items))
                detail.append({"query": q, "hit": hit, "top": [i["text"][:60] for i in items[:3]]})
            res.append({"method": method, "k": k if method != "all" else "all", "hit_rate": round(hits / len(QUERIES), 3),
                        "avg_memory_tokens": round(toks / len(QUERIES), 1), "detail": detail})
            print(f"LTM {method:8} k={k if method != 'all' else 'all':3} hit@k={hits}/{len(QUERIES)} avg_tokens={toks / len(QUERIES):.0f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--part", default="stm,ltm")
    a = ap.parse_args()
    out = {"tag": a.tag}
    if "ltm" in a.part:
        out["ltm"] = run_ltm(a.tag)
    if "stm" in a.part:
        llm = LLM()
        out["model"] = llm.model
        out["stm"] = []
        for strat, w in (("window", 2), ("window", 4), ("window", 6), ("summary_window", 4)):
            r = run_stm(a.tag, strat, w, llm)
            out["stm"].append(r)
            print(f"STM {strat:15} N={w}: avg_tokens={r['avg_stm_tokens']} max={r['max_stm_tokens']} kept={r['n_kept']}/5 {r['probes_kept_at_end']}", flush=True)
        sc = summary_cost(a.tag)
        for r in out["stm"]:
            r["summary_call_tokens"] = sc.get(f"{r['strategy']}_{r['window']}", 0)
    p = ROOT / "results" / f"memory_{a.tag}.json"
    p.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", p)


if __name__ == "__main__":
    main()
