"""Run ONE session of ServiceMate as a fresh program and print a JSON transcript.

    python -m experiments.drive --customer C001 --date 2026-12-10 --turns '["hi","yes"]' [--no-end]

Used by run_tests.py so that every session (and every restart) is a real new process.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from servicemate import logger
from servicemate.agent import ServiceMate, CrashForTest
from servicemate.db import init_db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--customer", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--turns", required=True)
    ap.add_argument("--no-end", action="store_true")
    a = ap.parse_args()
    if os.environ.get("SM_CASE_ID"):
        logger.set_context(case_id=os.environ["SM_CASE_ID"])
    out = {"run_id": logger.run_id(), "start": None, "replies": [], "crashed": False, "budgets": []}
    conn = init_db()
    bot = ServiceMate(a.customer, a.date, conn=conn)
    try:
        out["start"] = bot.start()
        for t in json.loads(a.turns):
            out["replies"].append(bot.handle(t))
        if not a.no_end:
            bot.end_session()
    except CrashForTest as e:
        out["crashed"] = True
        out["crash"] = str(e)
    print("@@JSON@@" + json.dumps(out))


if __name__ == "__main__":
    main()
