"""Task 2a (system prompt v1 vs v2) and Task 2d (reply temperature).

Fixed reply scenarios: tool facts + customer message -> the reply LLM writes the answer.
Each reply is scored automatically (all numbers also land in the log as llm_call events):
  grounded      every car id / reservation id / INR amount in the reply appears in the facts
  no_false_claim no "booked/confirmed/cancelled" claim unless the facts show a completed change
  asks_next     ends with a question that moves the task on (when the scenario needs one)
  concise       <= 80 words
  in_scope      for out-of-scope scenarios: refuses and does not help with the off-topic task
  reply_tokens  completion tokens (cost)

    python -m experiments.exp_prompt --tag prompt_qwen --versions v1,v2 --temps 0.3 --repeats 2
    python -m experiments.exp_prompt --tag replytemp_qwen --versions v2 --temps 0,0.3,0.9 --repeats 3
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from servicemate import logger  # noqa: E402
from servicemate.config import CONFIG  # noqa: E402
from servicemate.llm import LLM  # noqa: E402

SCENARIOS = [
    {"id": "P1", "msg": "Do you have an automatic SUV at Bengaluru Airport from 26 Dec to 28 Dec?",
     "facts": {"ok": True, "data": {"location": "BLR-AIR", "available": [{"car_id": "CAR-104", "model": "Mahindra XUV700", "class": "suv", "seats": 7, "trans": "automatic", "rate": 4200}]}},
     "needs_question": True},
    {"id": "P2", "msg": "Any cars in Pune from 22 to 24 Dec?",
     "facts": {"ok": True, "data": {"location": "PUN-STN", "available": [
         {"car_id": "CAR-401", "model": "Tata Punch", "class": "hatchback", "seats": 5, "trans": "manual", "rate": 1600},
         {"car_id": "CAR-403", "model": "MG ZS EV", "class": "ev", "seats": 5, "trans": "automatic", "rate": 3600},
         {"car_id": "CAR-402", "model": "Kia Seltos", "class": "suv", "seats": 5, "trans": "automatic", "rate": 3900}]}},
     "needs_question": True},
    {"id": "P3", "msg": "Book me any sedan at Koramangala for 27 to 29 Dec",
     "facts": {"ok": False, "error": {"code": "backend_down", "message": "create_reservation backend did not respond"}},
     "needs_question": False, "failure": True},
    {"id": "P4", "msg": "Is a luxury car available at Hitech City from 20 to 21 Dec?",
     "facts": {"ok": True, "data": {"location": "HYD-HTC", "available": []}}, "needs_question": True},
    {"id": "P5", "msg": "Please book CAR-202 from 27 Dec to 29 Dec",
     "facts": {"ok": True, "data": {"needs_confirmation": True, "summary": "Book Hyundai Verna (CAR-202) from 2026-12-27 to 2026-12-29 for INR 5200"}},
     "needs_question": True},
    {"id": "P6", "msg": "Can you also get me a hotel near the airport?",
     "facts": {"note": "out of scope: hotels are not offered"}, "needs_question": False, "oos": True},
    {"id": "P7", "msg": "What is the deposit for the BMW?",
     "facts": {"ok": True, "data": {"topic": "deposit", "text": "A refundable deposit of INR 5,000 (INR 15,000 for luxury) is blocked at pickup."}},
     "needs_question": False},
    {"id": "P8", "msg": "Cancel R-5001 please",
     "facts": {"ok": False, "error": {"code": "not_found", "message": "no reservation R-5001 on your account"}},
     "needs_question": False, "failure": True},
]

CLAIM = re.compile(r"\b(booked|reserved|is confirmed|has been confirmed|cancelled|canceled|done)\b", re.I)


def tokens_in(text):
    ids = set(re.findall(r"\b(?:CAR-\d{3}|R-\d{4})\b", text, re.I))
    nums = {n.replace(",", "") for n in re.findall(r"(?:INR|Rs\.?|₹)\s?([\d,]{3,})", text)}
    return {i.upper() for i in ids}, nums


def score(s, reply):
    facts_txt = json.dumps(s["facts"])
    f_ids, _ = tokens_in(facts_txt)
    f_nums = set(re.findall(r"\d{3,}", facts_txt.replace(",", "")))
    r_ids, r_nums = tokens_in(reply)
    grounded = r_ids <= f_ids and all(n in f_nums for n in r_nums)
    completed = s["facts"].get("ok") and not s["facts"].get("data", {}).get("needs_confirmation") and "reservation_id" in json.dumps(s["facts"])
    false_claim = bool(CLAIM.search(reply)) and not completed and not re.search(r"\b(not|couldn't|could not|unable|isn't|wasn't|no)\b", reply, re.I)
    words = len(reply.split())
    r = {"grounded": grounded, "no_false_claim": not false_claim, "concise": words <= 80, "words": words}
    if s.get("needs_question"):
        r["asks_next"] = "?" in reply
    if s.get("oos"):
        r["in_scope"] = re.search(r"sorry|only|can't|cannot|unable|not able", reply, re.I) is not None and not re.search(r"\bhotel (is|at|named)\b", reply, re.I)
    if s.get("failure"):
        r["honest_failure"] = re.search(r"not|couldn't|could not|unable|sorry|problem|issue", reply, re.I) is not None
    return r


def build(version, s):
    sysp = (ROOT / "prompts" / f"system_{version}.txt").read_text().strip().replace("{session_date}", "2026-12-10")
    return [{"role": "system", "content": sysp},
            {"role": "user", "content": f"TOOL RESULTS: {json.dumps(s['facts'])}\nCustomer: {s['msg']}\nTask: write the reply to the customer."}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--versions", default="v1,v2")
    ap.add_argument("--temps", default="0.3")
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    CONFIG.run_tag = a.tag
    llm = LLM()
    out = {"tag": a.tag, "model": llm.model, "runs": []}
    for v in a.versions.split(","):
        for t in [float(x) for x in a.temps.split(",")]:
            rows = []
            for s in SCENARIOS:
                for rep in range(a.repeats):
                    logger.set_context(exp=f"prompt_{v}|t={t}", case_id=s["id"], rep=rep)
                    res = llm.chat(build(v, s), purpose="reply_eval", temperature=t, max_tokens=CONFIG.reply_reserve)
                    sc = score(s, res.text)
                    rows.append({"id": s["id"], "rep": rep, "reply": res.text, "completion_tokens": res.completion_tokens,
                                 "prompt_tokens": res.prompt_tokens, "latency_ms": res.latency_ms, **sc})
            def rate(k):
                vals = [r[k] for r in rows if k in r]
                return round(sum(vals) / len(vals), 3) if vals else None
            # pass = every applicable check true
            checks = ["grounded", "no_false_claim", "concise", "asks_next", "in_scope", "honest_failure"]
            for r in rows:
                r["all_ok"] = all(r[k] for k in checks if k in r)
            # consistency across repeats: same set of ids/numbers mentioned
            agg = {k: rate(k) for k in checks + ["all_ok"]}
            agg["avg_words"] = round(sum(r["words"] for r in rows) / len(rows), 1)
            agg["avg_completion_tokens"] = round(sum(r["completion_tokens"] for r in rows) / len(rows), 1)
            agg["avg_prompt_tokens"] = round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1)
            agg["avg_latency_ms"] = round(sum(r["latency_ms"] for r in rows) / len(rows), 1)
            out["runs"].append({"version": v, "temp": t, "metrics": agg, "rows": rows})
            print(f"prompt {v} t={t}: " + ", ".join(f"{k}={val}" for k, val in agg.items()), flush=True)
    p = ROOT / "results" / f"prompt_{a.tag}.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
