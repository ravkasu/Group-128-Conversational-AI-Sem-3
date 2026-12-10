"""Run EVERY experiment needed for the report, in order, then build the tables.

    python -m experiments.run_all --prefix qwen --model qwen2.5:3b-instruct --model-b llama3.2:3b
    python -m experiments.run_all --prefix qwen --model qwen2.5:3b-instruct --model-b llama3.2:3b --only tests_final,analyze

Steps (tag -> task):
  tests_final       {P}_final              full test plan, recommended settings   (1d,3,4,6,7)
  tests_modelB      {P}_modelB_final       same with the second model              (5a)
  nlu_modes         {P}_modes              zero-shot vs few-shot vs CoT            (2b)
  nlu_temp          {P}_temp               NLU temperature 0 vs 0.7, 3 repeats     (2d)
  nlu_resolver      {P}_resolver           date resolver on/off                    (6)
  nlu_modelB        {P}_modelB             second model on the NLU step            (5a)
  prompt            {P}_prompt             system prompt v1 vs v2                  (2a)
  replytemp         {P}_replytemp          reply temperature 0 / 0.3 / 0.9          (2d)
  tests_baseline    {P}_baseline           fixed workflow instead of ReAct         (3c)
  tests_nofast      {P}_nofast             optimisation OFF (fast path)            (5b)
  tests_fifo        {P}_fifo               FIFO budget strategy                    (4e)
  tests_noresolver  {P}_noresolver         date resolver OFF end-to-end            (6)
  tests_stress      {P}_stress_priority/_fifo  1,500-token window to force cuts     (4e, 6 edge)
  memory            {P}_mem                short- and long-term memory experiments (4b, 4c)
  analyze           -> results/REPORT_TABLES.md + results/figures/
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sh(args, env_extra=None):
    import os
    env = dict(os.environ)
    env.update(env_extra or {})
    env["PYTHONPATH"] = str(ROOT)
    print("\n>>>", " ".join(args), env_extra or "", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m"] + args, cwd=ROOT, env=env)
    print(f"<<< exit {r.returncode} in {time.time() - t0:.0f}s", flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-b", default="")
    ap.add_argument("--backend", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    P = a.prefix
    base = {"SM_MODEL": a.model}
    if a.backend:
        base["SM_BACKEND"] = a.backend
    B = dict(base, SM_MODEL=a.model_b) if a.model_b else None
    MULTI = "multi_step,business_rule,failure"
    steps = [
        ("tests_final", ["experiments.run_tests", "--tag", f"{P}_final"], base),
        ("tests_modelB", ["experiments.run_tests", "--tag", f"{P}_modelB_final"], B),
        ("nlu_modes", ["experiments.exp_nlu", "--tag", f"{P}_modes", "--modes", "zeroshot,fewshot,cot"], base),
        ("nlu_temp", ["experiments.exp_nlu", "--tag", f"{P}_temp", "--modes", "fewshot", "--temps", "0,0.7", "--repeats", "3"], base),
        ("nlu_resolver", ["experiments.exp_nlu", "--tag", f"{P}_resolver", "--modes", "fewshot", "--resolver", "1,0"], base),
        ("nlu_modelB", ["experiments.exp_nlu", "--tag", f"{P}_modelB", "--modes", "fewshot"], B),
        ("prompt", ["experiments.exp_prompt", "--tag", f"{P}_prompt", "--versions", "v1,v2", "--temps", "0.3", "--repeats", "2"], base),
        ("replytemp", ["experiments.exp_prompt", "--tag", f"{P}_replytemp", "--versions", "v2", "--temps", "0,0.3,0.9", "--repeats", "3"], base),
        ("tests_baseline", ["experiments.run_tests", "--tag", f"{P}_baseline", "--category", MULTI], dict(base, SM_AGENT_MODE="baseline")),
        ("tests_nofast", ["experiments.run_tests", "--tag", f"{P}_nofast"], dict(base, SM_FAST_PATH="0")),
        ("tests_fifo", ["experiments.run_tests", "--tag", f"{P}_fifo"], dict(base, SM_BUDGET_STRATEGY="fifo")),
        ("tests_noresolver", ["experiments.run_tests", "--tag", f"{P}_noresolver"], dict(base, SM_DATE_RESOLVER="0")),
        ("tests_stress", ["experiments.run_tests", "--tag", f"{P}_stress_priority", "--cases", "T15,T21,T22,T26,T40,R1"],
         dict(base, SM_CONTEXT_WINDOW="1500")),
        ("tests_stress", ["experiments.run_tests", "--tag", f"{P}_stress_fifo", "--cases", "T15,T21,T22,T26,T40,R1"],
         dict(base, SM_CONTEXT_WINDOW="1500", SM_BUDGET_STRATEGY="fifo")),
        ("memory", ["experiments.exp_memory", "--tag", f"{P}_mem"], base),
        ("analyze", ["experiments.analyze", "--primary", f"{P}_final", "--secondary", f"{P}_modelB_final" if B else "", "--prefix", P], base),
    ]
    only = set(a.only.split(",")) if a.only else None
    for name, args, env in steps:
        if only and name not in only:
            continue
        if env is None:
            print(f"skip {name}: no --model-b given")
            continue
        sh(args, env)


if __name__ == "__main__":
    main()
