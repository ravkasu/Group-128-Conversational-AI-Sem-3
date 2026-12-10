"""Turn results/*.json + the log into report tables (results/REPORT_TABLES.md) and figures.

    python -m experiments.analyze --primary final_A --secondary final_B

Every number written here is computed from the log (logs/servicemate.jsonl) or from the
results files that run_tests / exp_* produced from that same log.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from servicemate.config import CONFIG  # noqa: E402

R = ROOT / "results"
FIG = R / "figures"


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def events(tag=None, pred=None):
    out = []
    with open(CONFIG.log_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if tag and r.get("run_tag") != tag:
                continue
            if pred and not pred(r):
                continue
            out.append(r)
    return out


def md_table(rows, cols):
    if not rows:
        return "_(no data - run the experiment first)_\n"
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n"
    return s


def test_summary(tag):
    d = load(f"tests_{tag}.json")
    if not d:
        return None
    cs = d["cases"]
    m = lambda k: sum(c["metrics"][k] for c in cs)  # noqa: E731
    ev = events(tag, lambda r: r["event"] == "llm_call" and r.get("ok"))
    lat = [e["latency_ms"] for e in ev]
    return {"tag": tag, "model": d["summary"]["model"], "cases": len(cs), "passed": d["summary"]["n_passed"],
            "pass_rate": round(d["summary"]["n_passed"] / len(cs), 3),
            "llm_calls": m("llm_calls"), "prompt_tok": m("prompt_tokens"), "completion_tok": m("completion_tokens"),
            "tok_per_case": round((m("prompt_tokens") + m("completion_tokens")) / len(cs), 1),
            "median_call_ms": round(st.median(lat), 0) if lat else 0,
            "p90_call_ms": round(sorted(lat)[int(0.9 * (len(lat) - 1))], 0) if lat else 0,
            "tool_calls": m("tool_calls"), "budget_cuts": m("budget_cuts"),
            "max_prompt": max(c["metrics"]["max_prompt_used"] for c in cs), "guard_blocks": m("guard_blocks"),
            "by_category": d["summary"]["by_category"]}


def cost(tag, prices, wl):
    s = test_summary(tag)
    if not s:
        return None
    row = prices["models"][prices["map"].get(s["model"], prices["map"]["default"])]
    conv = s["cases"]
    pin = s["prompt_tok"] / conv * wl["conversation_length_multiplier"]
    pout = s["completion_tok"] / conv * wl["conversation_length_multiplier"]
    n = wl["conversations_per_day"] * wl["days_per_month"]
    usd = n * (pin * row["input"] + pout * row["output"]) / 1e6
    return {"tag": tag, "price_row": row["label"], "in_tok_per_conv": round(pin), "out_tok_per_conv": round(pout),
            "conversations_per_month": n, "usd_per_month": round(usd, 2), "inr_per_month": round(usd * prices["usd_to_inr"])}


def budget_section(tag):
    ev = events(tag, lambda r: r["event"] == "budget")
    if not ev:
        return "_(no budget events)_\n", {}
    parts = defaultdict(list)
    for e in ev:
        for k, v in e["per_part"].items():
            parts[k].append(v)
    share = {k: round(st.mean(v), 1) for k, v in parts.items()}
    cut_parts = Counter(c["part"] for e in ev for c in e["cut"])
    stats = {"prompts": len(ev), "with_cuts": sum(1 for e in ev if e["cut"] or e["compressed"]),
             "max_used": max(e["used"] for e in ev), "budget": ev[0]["budget"],
             "over_budget": sum(1 for e in ev if not e["fits"]), "avg_parts": share, "cut_parts": dict(cut_parts)}
    txt = (f"Prompts built: {stats['prompts']}; with something cut/compressed: {stats['with_cuts']}; "
           f"max input used {stats['max_used']}/{stats['budget']} (+{CONFIG.reply_reserve} reply reserve); "
           f"over budget: {stats['over_budget']}.\n\nAverage tokens per prompt part: " +
           ", ".join(f"{k}={v}" for k, v in sorted(share.items())) + "\n\nParts cut (count): " +
           (", ".join(f"{k}={v}" for k, v in cut_parts.items()) or "none") + "\n")
    return txt, stats


def cut_log(tag, case_id):
    ev = events(tag, lambda r: r["event"] == "budget" and r.get("case_id") == case_id)
    rows = []
    for e in ev:
        rows.append({"turn": e.get("turn", "-"), "purpose": e["purpose"], "used": e["used"],
                     "cut": "; ".join(f"{c['part']}({c['tokens']}t)" for c in e["cut"]) or "-",
                     "compressed": "; ".join(f"{c['part']} {c['from']}->{c['to']}" for c in e["compressed"]) or "-"})
    return rows


def lifecycle(tag, case_id="T21"):
    ev = events(tag, lambda r: r.get("case_id") == case_id and r["event"] in
                ("turn_start", "llm_call", "nlu_result", "route", "react_step", "tool_call", "confirmation", "turn_end"))
    rows = []
    for e in ev:
        if e["event"] == "turn_start":
            rows.append({"turn": e["turn"], "step": "INPUT", "detail": e["user"][:70], "tokens": ""})
        elif e["event"] == "llm_call":
            stage = {"nlu": "UNDERSTAND", "react": "PLAN/THINK", "reply": "RESPOND", "stm_summary": "MEMORY"}.get(e["purpose"], e["purpose"])
            rows.append({"turn": e["turn"], "step": stage + " (LLM)", "detail": (e.get("output") or "")[:90].replace("|", "/"),
                         "tokens": f"{e.get('prompt_tokens')}+{e.get('completion_tokens')}"})
        elif e["event"] == "route":
            rows.append({"turn": e["turn"], "step": "ROUTE", "detail": f"{e['intent']} -> {e['pattern']}", "tokens": 0})
        elif e["event"] == "tool_call":
            rows.append({"turn": e["turn"], "step": "ACT" + (" (confirmed)" if e.get("confirmed") else ""),
                         "detail": f"{e['tool']} ok={e['ok']}", "tokens": 0})
            rows.append({"turn": e["turn"], "step": "OBSERVE", "detail": str(e.get("result") or e.get("error"))[:90].replace("|", "/"), "tokens": 0})
        elif e["event"] == "confirmation":
            rows.append({"turn": e["turn"], "step": "CONFIRM GATE", "detail": e["decision"], "tokens": 0})
        elif e["event"] == "turn_end":
            rows.append({"turn": e["turn"], "step": "RESPOND", "detail": e["reply"][:90].replace("|", "/"), "tokens": ""})
    return rows


def figures(primary, secondary, prefix):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    FIG.mkdir(parents=True, exist_ok=True)
    made = []
    # 1. budget composition
    ev = events(primary, lambda r: r["event"] == "budget")
    if ev:
        purposes = sorted({e["purpose"] for e in ev})
        parts = ["system", "tools", "task_state", "memory", "summary", "history", "observation", "user"]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        bottom = [0] * len(purposes)
        for p in parts:
            vals = [st.mean([e["per_part"].get(p, 0) for e in ev if e["purpose"] == pu]) for pu in purposes]
            if sum(vals) == 0:
                continue
            ax.bar(purposes, vals, bottom=bottom, label=p)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.axhline(CONFIG.input_budget, color="k", ls="--", lw=1)
        ax.text(len(purposes) - 0.5, CONFIG.input_budget + 30, f"input budget {CONFIG.input_budget}", ha="right", fontsize=8)
        ax.set_ylabel("avg tokens per prompt")
        ax.set_title(f"Fig. A - prompt composition by call type ({primary})")
        ax.legend(fontsize=7, ncol=4)
        fig.tight_layout()
        fig.savefig(FIG / "budget_composition.png", dpi=150)
        made.append("budget_composition.png")
    # 2. model comparison
    rows = [x for x in (test_summary(primary), test_summary(secondary)) if x]
    if len(rows) == 2:
        fig, axs = plt.subplots(1, 3, figsize=(9, 2.8))
        for ax, k, lab in zip(axs, ["pass_rate", "tok_per_case", "median_call_ms"], ["task pass rate", "tokens / case", "median call ms"]):
            ax.bar([r["model"][:18] for r in rows], [r[k] for r in rows], color=["#4c72b0", "#dd8452"])
            ax.set_title(lab, fontsize=9)
            ax.tick_params(axis="x", labelsize=7)
        fig.suptitle("Fig. B - model comparison on the test plan")
        fig.tight_layout()
        fig.savefig(FIG / "model_comparison.png", dpi=150)
        made.append("model_comparison.png")
    # 3. short-term memory tokens per turn
    mem = load(f"memory_{prefix}_mem.json")
    if mem and mem.get("stm"):
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        for r in mem["stm"]:
            ax.plot([p["turn"] for p in r["per_turn"]], [p["stm_tokens"] for p in r["per_turn"]],
                    marker="o", ms=3, label=f"{r['strategy']} N={r['window']} (kept {r['n_kept']}/5)")
        ax.set_xlabel("turn")
        ax.set_ylabel("short-term context tokens")
        ax.set_title("Fig. C - short-term memory size per turn")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "stm_tokens.png", dpi=150)
        made.append("stm_tokens.png")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True, help="tag of the final run with the recommended model")
    ap.add_argument("--secondary", default="", help="tag of the final run with the second model")
    ap.add_argument("--prefix", default="", help="prefix used by run_all for the other experiment tags")
    a = ap.parse_args()
    P = a.prefix or a.primary
    prices = yaml.safe_load((ROOT / "experiments" / "prices.yaml").read_text())
    wl = yaml.safe_load((ROOT / "experiments" / "workload.yaml").read_text())
    md = [f"# ServiceMate - result tables (generated by experiments/analyze.py)\n\nLog: `{CONFIG.log_path}`\n"]

    md.append("## Test plan results (Tasks 3, 4, 6)\n")
    rows = [x for x in [test_summary(t) for t in [a.primary, a.secondary, f"{P}_baseline", f"{P}_nofast", f"{P}_fifo",
                                                   f"{P}_noresolver", f"{P}_stress_priority", f"{P}_stress_fifo"] if t] if x]
    md.append(md_table(rows, ["tag", "model", "cases", "passed", "pass_rate", "llm_calls", "tok_per_case", "median_call_ms",
                              "p90_call_ms", "budget_cuts", "max_prompt", "guard_blocks"]))
    for r in rows[:1]:
        md.append("\nPass rate by category (" + r["tag"] + "): " +
                  ", ".join(f"{k} {v['passed']}/{v['n']}" for k, v in r["by_category"].items()) + "\n")

    md.append("\n## Task 1(d) - agent lifecycle for multi-step case T21 (from the log)\n")
    md.append(md_table(lifecycle(a.primary, "T21"), ["turn", "step", "detail", "tokens"]))

    md.append("\n## Task 2(a) - system prompt v1 vs v2\n")
    pr = load(f"prompt_{P}_prompt.json")
    if pr:
        md.append(md_table([{"version": r["version"], "temp": r["temp"], **r["metrics"]} for r in pr["runs"]],
                           ["version", "temp", "grounded", "no_false_claim", "asks_next", "in_scope", "honest_failure",
                            "concise", "all_ok", "avg_words", "avg_prompt_tokens", "avg_completion_tokens"]))
    md.append("\n## Task 2(b) - prompting methods on the understanding step\n")
    nl = load(f"nlu_{P}_modes.json")
    if nl:
        rows = []
        for r in nl["runs"]:
            for grp in ("all", "missing", "multi_request"):
                m = r["metrics"][grp]
                rows.append({"mode": r["mode"], "group": grp, **m})
        md.append(md_table(rows, ["mode", "group", "n", "intent_acc", "slot_p", "slot_r", "slot_f1", "frame_acc", "json_first",
                                  "recovered", "fallback", "avg_latency_s"]))
    md.append("\n## Task 2(d) - generation settings\n")
    nt = load(f"nlu_{P}_temp.json")
    if nt:
        md.append("Understanding step (few-shot), repeated runs:\n\n")
        md.append(md_table([{"temp": r["temp"], **r["metrics"]["all"]} for r in nt["runs"]],
                           ["temp", "n", "intent_acc", "slot_f1", "frame_acc", "consistency", "fallback"]))
    rt = load(f"prompt_{P}_replytemp.json")
    if rt:
        md.append("\nReply step (prompt v2), repeated runs:\n\n")
        md.append(md_table([{"temp": r["temp"], **r["metrics"]} for r in rt["runs"]],
                           ["temp", "grounded", "no_false_claim", "asks_next", "all_ok", "avg_words", "avg_completion_tokens"]))

    md.append("\n## Task 2(c) - checks and recovery (from nlu_check events of the final run)\n")
    ev = events(a.primary, lambda r: r["event"] == "nlu_check")
    if ev:
        n = len(ev)
        fp = sum(1 for e in ev if e.get("mode") == "fast_path")
        first = sum(1 for e in ev if e.get("ok") and e.get("attempts") == 1 and not e.get("repaired") and e.get("mode") != "fast_path")
        rep = sum(1 for e in ev if e.get("ok") and (e.get("attempts", 1) > 1 or e.get("repaired")))
        fb = sum(1 for e in ev if not e.get("ok"))
        errs = Counter(x.split(" ")[0] for e in ev for lst in (e.get("errors") or []) for x in (lst if isinstance(lst, list) else [lst]))
        md.append(f"Turns: {n}; fast-path (no LLM): {fp}; valid on 1st try: {first}; repaired/re-asked and then valid: {rep}; "
                  f"fell back to asking the customer: {fb}.\n\nMost common check failures: {dict(errs.most_common(6))}\n")

    md.append("\n## Task 3(c) - ReAct vs baseline (multi-step & rule cases)\n")
    base = load(f"tests_{P}_baseline.json")
    fin = load(f"tests_{a.primary}.json")
    if base and fin:
        ids = {c["id"] for c in base["cases"]}
        rows = []
        for name, d in (("ReAct", fin), ("baseline workflow", base)):
            cs = [c for c in d["cases"] if c["id"] in ids]
            rows.append({"approach": name, "cases": len(cs), "passed": sum(c["passed"] for c in cs),
                         "llm_calls/case": round(sum(c["metrics"]["llm_calls"] for c in cs) / len(cs), 2),
                         "tool_calls/case": round(sum(c["metrics"]["tool_calls"] for c in cs) / len(cs), 2),
                         "tokens/case": round(sum(c["metrics"]["prompt_tokens"] + c["metrics"]["completion_tokens"] for c in cs) / len(cs), 1),
                         "llm_ms/case": round(sum(c["metrics"]["llm_latency_ms"] for c in cs) / len(cs), 0)})
        md.append(md_table(rows, ["approach", "cases", "passed", "llm_calls/case", "tool_calls/case", "tokens/case", "llm_ms/case"]))
        diff = [{"case": c["id"], "react": c["passed"], "baseline": b["passed"]} for c in fin["cases"] for b in base["cases"]
                if c["id"] == b["id"] and c["passed"] != b["passed"]]
        md.append("\nCases where they differ: " + (", ".join(f"{x['case']} (ReAct {'pass' if x['react'] else 'fail'}, baseline {'pass' if x['baseline'] else 'fail'})" for x in diff) or "none") + "\n")

    md.append("\n## Task 4(b) - short-term memory strategies\n")
    mem = load(f"memory_{P}_mem.json")
    if mem and mem.get("stm"):
        md.append(md_table([{**{k: v for k, v in r.items() if k not in ("per_turn", "probes_kept_at_end")},
                             "forgotten": ", ".join(k for k, v in r["probes_kept_at_end"].items() if not v)} for r in mem["stm"]],
                           ["strategy", "window", "avg_stm_tokens", "max_stm_tokens", "summary_call_tokens", "n_kept", "forgotten"]))
    md.append("\n## Task 4(c) - long-term retrieval alternatives\n")
    if mem and mem.get("ltm"):
        md.append(md_table(mem["ltm"], ["method", "k", "hit_rate", "avg_memory_tokens"]))

    md.append("\n## Task 4(e) / Task 6 - token budget (3,000 incl. 400 reply)\n")
    txt, _ = budget_section(a.primary)
    md.append(txt)
    for t in (f"{P}_fifo", f"{P}_stress_priority", f"{P}_stress_fifo"):
        txt, stt = budget_section(t)
        if stt:
            md.append(f"\n**{t}**: " + txt)
    md.append("\nWhat was cut, turn by turn, in the long-message edge case T40 and the returning customer R1 (stress run):\n\n")
    rows = [dict(r, case="T40 (final)") for r in cut_log(a.primary, "T40")]
    rows += [dict(r, case="R1 (1,500 window)") for r in cut_log(f"{P}_stress_priority", "R1")]
    rows += [dict(r, case="R1 (1,500, fifo)") for r in cut_log(f"{P}_stress_fifo", "R1") if r["cut"] != "-" or r["compressed"] != "-"]
    md.append(md_table(rows, ["case", "turn", "purpose", "used", "cut", "compressed"]))

    md.append("\n## Task 5 - models, optimisation, monthly cost\n")
    rows = [x for x in (cost(a.primary, prices, wl), cost(f"{P}_nofast", prices, wl), cost(a.secondary, prices, wl) if a.secondary else None) if x]
    md.append(md_table(rows, ["tag", "price_row", "in_tok_per_conv", "out_tok_per_conv", "conversations_per_month", "usd_per_month", "inr_per_month"]))
    md.append(f"\nWorkload assumptions: {wl}. Prices: {prices['source']} (checked {prices['checked']}).\n")
    nlb = load(f"nlu_{P}_modelB.json")
    if nlb:
        md.append("\nSecond model, understanding step (few-shot): " + json.dumps(nlb["runs"][0]["metrics"]["all"]) + "\n")

    md.append("\n## Task 6 - own improvement: deterministic date resolver\n")
    nr = load(f"nlu_{P}_resolver.json")
    if nr:
        md.append(md_table([{"resolver": r["resolver"], **r["metrics"]["all"]} for r in nr["runs"]],
                           ["resolver", "n", "intent_acc", "slot_f1", "frame_acc", "json_first", "fallback"]))

    made = figures(a.primary, a.secondary, P)
    if made:
        md.append("\n## Figures\n" + "\n".join(f"![{m}](figures/{m})" for m in made) + "\n")
    out = R / "REPORT_TABLES.md"
    out.write_text("\n".join(md))
    print("wrote", out, "figures:", made)


if __name__ == "__main__":
    main()
