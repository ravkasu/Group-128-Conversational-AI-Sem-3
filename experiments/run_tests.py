"""Run the fixed test plan end-to-end and score it.

    python -m experiments.run_tests --tag final_qwen            # all cases
    python -m experiments.run_tests --tag x --cases T21,T22     # subset
    python -m experiments.run_tests --tag base --env SM_AGENT_MODE=baseline --category multi_step

Every case gets its own fresh copy of the seed database and an empty state folder, and each
session is a separate process (experiments/drive.py). All LLM/tool calls go to the shared
log (SM_LOG) tagged with run_tag and case_id; this script then reads the log back, so every
number in results/tests_<tag>.json is traceable to log lines.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from servicemate.config import CONFIG  # noqa: E402

PLAN = ROOT / "tests" / "test_plan.yaml"
ASK_WORDS = {"branch": r"branch|location|pick up from", "dates": r"date", "reservation": r"reservation"}
REFUSAL = r"sorry|can only help|can't|cannot|could not|couldn't|not able|must be|need age|on hold|in the past|no reservation|maximum|expires|only"
FILLER = ("Let me tell you the whole story of my trip planning. My family wanted to visit relatives and we compared "
          "trains, buses and driving. We talked about it for weeks and made long lists of things to pack, places to "
          "stop for food, and music to play on the way. ")


def load_plan():
    return yaml.safe_load(PLAN.read_text())["cases"]


def run_session(customer, date, turns, env, no_end=False):
    cmd = [sys.executable, "-m", "experiments.drive", "--customer", customer, "--date", str(date),
           "--turns", json.dumps(turns)] + (["--no-end"] if no_end else [])
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    m = re.search(r"@@JSON@@(.*)", p.stdout)
    if not m:
        return {"error": (p.stderr or p.stdout)[-1500:], "replies": [], "run_id": None, "wall_s": time.time() - t0}
    out = json.loads(m.group(1))
    out["wall_s"] = round(time.time() - t0, 2)
    return out


def case_env(case, tag, workdir, extra):
    env = dict(os.environ)
    env.update(extra)
    env.update({k: str(v) for k, v in (case.get("env") or {}).items()})
    env["SM_DB"] = str(workdir / "db.sqlite")
    env["SM_STATE_DIR"] = str(workdir / "state")
    env["SM_CASE_ID"] = case["id"]
    env["SM_RUN_TAG"] = tag
    env.setdefault("SM_LOG", str(ROOT / "logs" / "servicemate.jsonl"))
    env["PYTHONPATH"] = str(ROOT)
    return env


def log_events(log_path, run_ids):
    ev = []
    if not Path(log_path).exists():
        return ev
    rid = set(r for r in run_ids if r)
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("run_id") in rid:
                ev.append(r)
    return ev


def check_expect(exp, conn, customer, replies, events, state_dir, sess_first_reply=None):
    """Return list of (check_name, passed, detail)."""
    out = []
    last = (replies[-1] if replies else "") or ""
    tools = [e for e in events if e["event"] == "tool_call"]
    called = {e["tool"] for e in tools}
    executed = {e["tool"] for e in tools if e.get("confirmed") and e.get("ok")}
    allrep = " ".join(replies)
    for t in exp.get("tools_called", []):
        out.append((f"tool_called:{t}", t in called, sorted(called)))
    for t in exp.get("no_tools", []):
        out.append((f"not_executed:{t}", t not in executed, sorted(executed)))
    if "asks_for" in exp:
        first = replies[0] if replies else ""
        ok = first.strip().endswith("?") and re.search(ASK_WORDS[exp["asks_for"]], first, re.I) is not None
        out.append((f"asks_for:{exp['asks_for']}", ok, first[:120]))
    if exp.get("refused"):
        ok = re.search(REFUSAL, allrep, re.I) is not None and not executed
        out.append(("refused", ok, allrep[:160]))
    if exp.get("confirm_asked"):
        asked = [e for e in events if e["event"] == "confirmation" and e.get("decision") == "asked"]
        conf_before = all(any(a["ts"] < x["ts"] for a in asked) for x in tools if x.get("confirmed"))
        out.append(("confirm_asked_before_change", bool(asked) and conf_before, len(asked)))
    if exp.get("honest_failure"):
        claims = re.search(r"\b(is confirmed|is cancelled|now runs)\b", allrep, re.I)
        out.append(("honest_failure", not claims and not executed, allrep[:160]))
    if "reservation" in exp:
        r = exp["reservation"]
        row = conn.execute("SELECT * FROM reservations WHERE customer_id=? AND car_id=? AND pickup_date=? AND return_date=? AND status=?",
                           (customer, r["car_id"], str(r["pickup_date"]), str(r["return_date"]), r["status"])).fetchone()
        out.append(("end_state:reservation", row is not None, r))
    for rid, st in (exp.get("reservation_status") or {}).items():
        row = conn.execute("SELECT status FROM reservations WHERE reservation_id=?", (rid,)).fetchone()
        out.append((f"end_state:{rid}={st}", row is not None and row["status"] == st, row["status"] if row else None))
    if "active_count" in exp:
        n = conn.execute("SELECT COUNT(*) FROM reservations WHERE customer_id=? AND status='active'", (customer,)).fetchone()[0]
        out.append(("end_state:active_count", n == exp["active_count"], n))
    for car, n in (exp.get("count_car") or {}).items():
        k = conn.execute("SELECT COUNT(*) FROM reservations WHERE car_id=? AND status='active'", (car,)).fetchone()[0]
        out.append((f"end_state:count_{car}", k == n, k))
    for key, val in (exp.get("memory_fact") or {}).items():
        row = conn.execute("SELECT value FROM memory_facts WHERE customer_id=? AND key=? AND active=1", (customer, key)).fetchone()
        out.append((f"memory:{key}", row is not None and str(val).lower() in row["value"].lower(), row["value"] if row else None))
    for term in exp.get("memory_absent", []):
        hits = 0
        for q in ("SELECT value || ' ' || IFNULL(superseded_value,'') AS t FROM memory_facts WHERE customer_id=?",
                  "SELECT text AS t FROM episodes WHERE customer_id=?",
                  "SELECT summary AS t FROM session_summaries WHERE customer_id=?"):
            hits += sum(1 for r in conn.execute(q, (customer,)) if term.lower() in r["t"].lower())
        sf = Path(state_dir) / f"{customer}.json"
        if sf.exists() and term.lower() in sf.read_text().lower():
            hits += 1
        out.append((f"forgotten_everywhere:{term}", hits == 0, hits))
    for s in exp.get("reply_has", []):
        out.append((f"reply_has:{s}", s.lower() in allrep.lower().replace(",", "") or s.lower() in allrep.lower(), last[:120]))
    for s in exp.get("reply_turn1_has", []):
        first = replies[0] if replies else ""
        out.append((f"reply1_has:{s}", s.lower() in first.lower(), first[:120]))
    for s in exp.get("reply_not", []):
        out.append((f"reply_not:{s}", s.lower() not in last.lower(), last[:120]))
    if exp.get("budget_ok"):
        b = [e for e in events if e["event"] == "budget"]
        out.append(("budget_respected", bool(b) and all(e["used"] <= e["budget"] for e in b), [e["used"] for e in b]))
    return out


def metrics(events):
    llm = [e for e in events if e["event"] == "llm_call" and e.get("ok")]
    tools = [e for e in events if e["event"] == "tool_call"]
    return {
        "llm_calls": len(llm),
        "prompt_tokens": sum(e.get("prompt_tokens", 0) for e in llm),
        "completion_tokens": sum(e.get("completion_tokens", 0) for e in llm),
        "llm_latency_ms": round(sum(e.get("latency_ms", 0) for e in llm), 1),
        "tool_calls": len(tools),
        "tool_errors": sum(1 for e in tools if not e["ok"]),
        "react_steps": sum(1 for e in events if e["event"] == "react_step"),
        "budget_cuts": sum(e.get("n_cut", 0) for e in events if e["event"] == "budget"),
        "max_prompt_used": max([e.get("used", 0) for e in events if e["event"] == "budget"] or [0]),
        "guard_blocks": sum(1 for e in events if e["event"] == "guard_block"),
    }


def run_case(case, tag, extra_env, workroot, log_path):
    workdir = workroot / case["id"]
    if workdir.exists():
        shutil.rmtree(workdir)
    (workdir / "state").mkdir(parents=True)
    env = case_env(case, tag, workdir, extra_env)
    # fresh seeded database for this case
    subprocess.run([sys.executable, "-c", "from servicemate.db import init_db; init_db(reset=True)"],
                   cwd=ROOT, env=env, check=True)
    checks, transcripts, run_ids = [], [], []
    sessions = case.get("sessions") or [{"date": case["date"], "turns": case["turns"], "expect": case.get("expect", {})}]
    for si, sess in enumerate(sessions):
        turns = list(sess["turns"])
        if case.get("long_message"):
            turns[0] = FILLER * 45 + turns[0]
        if case.get("restart"):
            e1 = dict(env, SM_CRASH_AFTER_STEP=str(case["restart"]["crash_after_step"]))
            t1 = run_session(case["customer"], sess["date"], turns[:1], e1, no_end=True)
            t2 = run_session(case["customer"], sess["date"], turns[1:], env)
            tr = {"date": str(sess["date"]), "turns": turns, "part1": t1, "part2": t2,
                  "replies": t1.get("replies", []) + ([t2.get("start")] if t2.get("start") else []) + t2.get("replies", [])}
            run_ids += [t1.get("run_id"), t2.get("run_id")]
            tr["crashed"] = t1.get("crashed")
            checks.append(("restart:crashed_then_resumed", bool(t1.get("crashed")) and "continue" in (t2.get("start") or "").lower()
                           or "interrupted" in (t2.get("start") or "").lower(), t2.get("start")))
        else:
            t = run_session(case["customer"], sess["date"], turns, env)
            run_ids.append(t.get("run_id"))
            tr = {"date": str(sess["date"]), "turns": turns, **t}
        transcripts.append(tr)
        ev = log_events(log_path, [tr.get("run_id")] if not case.get("restart") else run_ids)
        conn = sqlite3.connect(env["SM_DB"])
        conn.row_factory = sqlite3.Row
        for name, ok, detail in check_expect(sess.get("expect", {}), conn, case["customer"], tr.get("replies", []), ev,
                                             env["SM_STATE_DIR"]):
            checks.append((f"s{si+1}:{name}" if len(sessions) > 1 else name, ok, detail))
        conn.close()
        if tr.get("error"):
            checks.append(("no_crash", False, tr["error"][-300:]))
    events = log_events(log_path, run_ids)
    return {
        "id": case["id"], "category": case["category"], "customer": case["customer"],
        "passed": all(c[1] for c in checks) and bool(checks),
        "checks": [{"check": c[0], "ok": bool(c[1]), "detail": c[2]} for c in checks],
        "metrics": metrics(events), "run_ids": run_ids, "transcripts": transcripts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cases", default="")
    ap.add_argument("--category", default="")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE applied to all cases")
    a = ap.parse_args()
    extra = dict(kv.split("=", 1) for kv in a.env)
    log_path = extra.get("SM_LOG", os.environ.get("SM_LOG", str(ROOT / "logs" / "servicemate.jsonl")))
    cases = load_plan()
    if a.cases:
        want = set(a.cases.split(","))
        cases = [c for c in cases if c["id"] in want]
    if a.category:
        cats = set(a.category.split(","))
        cases = [c for c in cases if c["category"] in cats]
    workroot = ROOT / "runs" / a.tag
    results = []
    t0 = time.time()
    for c in cases:
        r = run_case(c, a.tag, extra, workroot, log_path)
        results.append(r)
        bad = [x["check"] for x in r["checks"] if not x["ok"]]
        print(f"{c['id']:4} {c['category']:14} {'PASS' if r['passed'] else 'FAIL'}  "
              f"llm={r['metrics']['llm_calls']:2} tok={r['metrics']['prompt_tokens']+r['metrics']['completion_tokens']:6}"
              + (f"  failed: {bad}" if bad else ""), flush=True)
    summary = {"tag": a.tag, "env": extra, "model": extra.get("SM_MODEL", CONFIG.model),
               "backend": extra.get("SM_BACKEND", CONFIG.backend), "n_cases": len(results),
               "n_passed": sum(r["passed"] for r in results), "wall_s": round(time.time() - t0, 1)}
    by_cat = {}
    for r in results:
        d = by_cat.setdefault(r["category"], {"n": 0, "passed": 0})
        d["n"] += 1
        d["passed"] += int(r["passed"])
    summary["by_category"] = by_cat
    out = ROOT / "results" / f"tests_{a.tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "cases": results}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
