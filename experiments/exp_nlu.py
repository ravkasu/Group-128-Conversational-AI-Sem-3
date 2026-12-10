"""Task 2b / 2d / 6: compare prompting methods, temperatures and the date resolver on the
understanding step, using the FIRST turn of every test case and its expected parse.

    python -m experiments.exp_nlu --tag nlu_qwen                      # modes x temp 0
    python -m experiments.exp_nlu --tag nlu_temp --modes fewshot --temps 0,0.7 --repeats 3
    python -m experiments.exp_nlu --tag nlu_resolver --modes fewshot --resolver 1,0

Metrics (justified in the report):
  intent_acc   ordered intent list exactly right (wrong intent = wrong tool / wrong action)
  slot_p/r/f1  micro precision/recall/F1 over key slots (wrong slot = wrong car/date booked)
  frame_acc    intents AND all expected slots right (what the agent actually needs)
  json_first   valid + check-passing JSON on the first attempt (before recovery)
  recovered    share of turns that needed repair and then passed
  fallback     share of turns where recovery failed (assistant had to ask again)
  consistency  (repeats>1) share of cases whose parse was identical in all repeats
Results are reported overall and separately for the hard groups: missing, multi_request.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from servicemate import logger  # noqa: E402
from servicemate.config import CONFIG  # noqa: E402
from servicemate.db import init_db, location_names  # noqa: E402
from servicemate.llm import LLM  # noqa: E402
from servicemate.nlu import NLU  # noqa: E402
from experiments.run_tests import load_plan, FILLER  # noqa: E402

KEY_SLOTS = {"location", "pickup_date", "return_date", "car_class", "transmission", "car_id", "reservation_id", "policy_topic"}


def score(pred, exp):
    pi = [i["intent"] for i in pred["intents"]]
    ei = exp["intents"]
    ps = {}
    for i in pred["intents"]:
        for k, v in i.get("slots", {}).items():
            if k in KEY_SLOTS:
                ps[k] = str(v)
    es = {k: str(v) for k, v in (exp.get("slots") or {}).items()}
    tp = sum(1 for k, v in es.items() if ps.get(k, "").lower() == v.lower())
    fp = sum(1 for k, v in ps.items() if k not in es or es[k].lower() != v.lower())
    fn = len(es) - tp
    return {"intent_ok": pi == ei, "intent_set_ok": set(pi) == set(ei), "tp": tp, "fp": fp, "fn": fn,
            "frame_ok": pi == ei and fn == 0}


def run(mode, temp, resolver, repeats, tag, cases, conn, llm):
    CONFIG.nlu_mode, CONFIG.temp_nlu, CONFIG.date_resolver, CONFIG.run_tag = mode, temp, resolver, tag
    CONFIG.fast_path = False            # measure the model, not the rule shortcut
    nlu = NLU(llm, location_names(conn), mode=mode)
    rows = []
    for c in cases:
        if "sessions" in c:
            date, text = str(c["sessions"][0]["date"]), c["sessions"][0]["turns"][0]
        else:
            date, text = str(c["date"]), c["turns"][0]
        if c.get("long_message"):
            text = FILLER * 45 + text
        outs = []
        for r in range(repeats):
            logger.set_context(case_id=c["id"], exp=f"{mode}|t={temp}|res={int(resolver)}", rep=r)
            t0 = time.time()
            parsed = nlu.parse(text, date, context="", allow_fast_path=False)
            chk = _last_check()
            outs.append({"parsed": parsed, "latency": time.time() - t0, "check": chk})
        s = score(outs[0]["parsed"], c["nlu"])
        sig = [json.dumps(o["parsed"]["intents"], sort_keys=True) for o in outs]
        rows.append({"id": c["id"], "category": c["category"], **s,
                     "json_first": outs[0]["check"].get("ok") and outs[0]["check"].get("attempts") == 1 and not outs[0]["check"].get("repaired"),
                     "recovered": outs[0]["check"].get("ok") and (outs[0]["check"].get("attempts", 1) > 1 or outs[0]["check"].get("repaired")),
                     "fallback": bool(outs[0]["check"].get("fallback")),
                     "consistent": len(set(sig)) == 1,
                     "latency_s": round(sum(o["latency"] for o in outs) / len(outs), 3),
                     "pred": outs[0]["parsed"]["intents"]})
    return rows


def _last_check():
    """Read the latest nlu_check event from the log (numbers come from the log)."""
    p = Path(CONFIG.log_path)
    last = {}
    with p.open(encoding="utf-8") as f:
        f.seek(max(0, p.stat().st_size - 20000))
        for line in f.readlines()[1:]:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("event") == "nlu_check" and r.get("run_id") == logger.run_id():
                last = r
    return last


def aggregate(rows):
    def agg(rs):
        if not rs:
            return {}
        tp, fp, fn = sum(r["tp"] for r in rs), sum(r["fp"] for r in rs), sum(r["fn"] for r in rs)
        p = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        n = len(rs)
        return {"n": n, "intent_acc": round(sum(r["intent_ok"] for r in rs) / n, 3),
                "slot_p": round(p, 3), "slot_r": round(rc, 3), "slot_f1": round(2 * p * rc / (p + rc), 3) if p + rc else 0,
                "frame_acc": round(sum(r["frame_ok"] for r in rs) / n, 3),
                "json_first": round(sum(bool(r["json_first"]) for r in rs) / n, 3),
                "recovered": round(sum(bool(r["recovered"]) for r in rs) / n, 3),
                "fallback": round(sum(r["fallback"] for r in rs) / n, 3),
                "consistency": round(sum(r["consistent"] for r in rs) / n, 3),
                "avg_latency_s": round(sum(r["latency_s"] for r in rs) / n, 3)}
    out = {"all": agg(rows),
           "missing": agg([r for r in rows if r["category"] == "missing"]),
           "multi_request": agg([r for r in rows if r["category"] == "multi_request"]),
           "other": agg([r for r in rows if r["category"] not in ("missing", "multi_request")])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--modes", default="zeroshot,fewshot,cot")
    ap.add_argument("--temps", default="0")
    ap.add_argument("--resolver", default="1")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--cases", default="")
    a = ap.parse_args()
    conn = init_db(str(ROOT / "runs" / f"{a.tag}.db"), reset=True)
    llm = LLM()
    cases = [c for c in load_plan() if c.get("nlu")]
    if a.cases:
        cases = [c for c in cases if c["id"] in a.cases.split(",")]
    results = {"tag": a.tag, "model": llm.model, "backend": llm.backend, "runs": []}
    for mode in a.modes.split(","):
        for temp in [float(t) for t in a.temps.split(",")]:
            for res in [bool(int(x)) for x in a.resolver.split(",")]:
                rows = run(mode, temp, res, a.repeats, a.tag, cases, conn, llm)
                agg = aggregate(rows)
                results["runs"].append({"mode": mode, "temp": temp, "resolver": res, "repeats": a.repeats,
                                        "metrics": agg, "rows": rows})
                m = agg["all"]
                print(f"{mode:9} t={temp:<4} resolver={int(res)}  intent={m['intent_acc']:.2f} slotF1={m['slot_f1']:.2f} "
                      f"frame={m['frame_acc']:.2f} json1={m['json_first']:.2f} fallback={m['fallback']:.2f} "
                      f"| hard: missing frame={agg['missing'].get('frame_acc')} multi frame={agg['multi_request'].get('frame_acc')}",
                      flush=True)
    out = ROOT / "results" / f"nlu_{a.tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
