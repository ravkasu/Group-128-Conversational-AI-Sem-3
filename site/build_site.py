"""Build the GitHub Pages site (site/_build) from the final results and log.

    python site/build_site.py --prefix qwen
Then publish site/_build as the gh-pages branch.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiments import analyze as A  # noqa: E402

DEMOS = [
    ("T21", "Booking with confirmation", "Multi-step: search, choose a car, dry run, ask, then book."),
    ("T22", "Requested car already taken", "The car is not free, so the customer picks another one."),
    ("T12", "Two requests in one message", "Cancel a booking and explain the cancellation rules."),
    ("T29", "Business rule: driver under 21", "The booking is refused with the real reason."),
    ("T34", "Someone else's reservation", "Ownership check: nothing about the other customer leaks."),
    ("T37", "Booking system down", "Honest failure, never a fake confirmation."),
    ("T39", "Crash and restart", "The process is killed mid-task; the next start continues the plan."),
    ("R1", "Returning customer, 3 sessions", "Remember, update and forget across three dates."),
    ("T16", "Out-of-scope part", "Search cars, but refuse to book a flight."),
]


def transcripts(case):
    out = []
    for t in case["transcripts"]:
        msgs = [{"who": "sys", "text": f"Session {t['date']} - new program start"}]
        if "part1" in t:
            msgs.append({"who": "bot", "text": t["part1"].get("start") or ""})
            for u, r in zip(t["turns"][:1], t["part1"].get("replies", [])):
                msgs += [{"who": "you", "text": u}, {"who": "bot", "text": r}]
            msgs.append({"who": "sys", "text": "Process killed after the first ReAct step (simulated crash). Program started again."})
            msgs.append({"who": "bot", "text": t["part2"].get("start") or ""})
            for u, r in zip(t["turns"][1:], t["part2"].get("replies", [])):
                msgs += [{"who": "you", "text": u}, {"who": "bot", "text": r}]
        else:
            msgs.append({"who": "bot", "text": t.get("start") or ""})
            for u, r in zip(t["turns"], t.get("replies", [])):
                msgs += [{"who": "you", "text": u}, {"who": "bot", "text": r}]
        out += msgs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="qwen")
    ap.add_argument("--repo", default="https://github.com/2025aa05599-WILP-Bits-Pilani/Group-128-Conversational-AI-Sem-3")
    a = ap.parse_args()
    P = a.prefix
    out = ROOT / "site" / "_build"
    if out.exists():
        shutil.rmtree(out)
    (out / "assets").mkdir(parents=True)
    fin = A.load(f"tests_{P}_final.json")
    cases = {c["id"]: c for c in fin["cases"]}
    sA, sB = A.test_summary(f"{P}_final"), A.test_summary(f"{P}_modelB_final")
    nl = A.load(f"nlu_{P}_modes.json")
    mem = A.load(f"memory_{P}_mem.json")
    base = A.test_summary(f"{P}_baseline")
    nof = A.test_summary(f"{P}_nofast")
    nores = A.test_summary(f"{P}_noresolver")
    _, bstats = A.budget_section(f"{P}_final")
    data = {
        "summary": {"passed": fin["summary"]["n_passed"], "cases": fin["summary"]["n_cases"], "model": fin["summary"]["model"],
                    "by_category": fin["summary"]["by_category"]},
        "models": [{"model": s["model"], "passed": s["passed"], "cases": s["cases"], "tok": s["tok_per_case"], "ms": s["median_call_ms"]}
                   for s in (sA, sB) if s],
        "nlu": [{"mode": r["mode"], "frame": r["metrics"]["all"]["frame_acc"], "intent": r["metrics"]["all"]["intent_acc"],
                 "f1": r["metrics"]["all"]["slot_f1"], "lat": r["metrics"]["all"]["avg_latency_s"]} for r in (nl or {}).get("runs", [])],
        "ablations": [x for x in [
            {"name": "Final setup", "passed": sA["passed"], "cases": sA["cases"], "calls": sA["llm_calls"]} if sA else None,
            {"name": "Without the yes/no shortcut", "passed": nof["passed"], "cases": nof["cases"], "calls": nof["llm_calls"]} if nof else None,
            {"name": "Without the date resolver", "passed": nores["passed"], "cases": nores["cases"], "calls": nores["llm_calls"]} if nores else None,
        ] if x],
        "ltm": (mem or {}).get("ltm", []),
        "stm": [{k: r[k] for k in ("strategy", "window", "avg_stm_tokens", "n_kept")} for r in (mem or {}).get("stm", [])],
        "budget": bstats or {},
        "demos": [{"id": cid, "title": t, "desc": d, "passed": cases[cid]["passed"], "msgs": transcripts(cases[cid])}
                  for cid, t, d in DEMOS if cid in cases],
        "repo": a.repo,
    }
    for src, dst in ((ROOT / "docs" / "architecture.png", "architecture.png"),
                     (ROOT / "results" / "figures" / "budget_composition.png", "budget.png"),
                     (ROOT / "results" / "figures" / "stm_tokens.png", "stm.png"),
                     (ROOT / "report" / "report.pdf", "report.pdf")):
        if src.exists():
            shutil.copy(src, out / "assets" / dst)
    html = (ROOT / "site" / "template.html").read_text().replace("/*DATA*/null", json.dumps(data))
    (out / "index.html").write_text(html)
    (out / ".nojekyll").write_text("")
    print("built", out, "demos:", len(data["demos"]))


if __name__ == "__main__":
    main()
