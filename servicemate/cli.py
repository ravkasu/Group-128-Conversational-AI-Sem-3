"""Command-line chat UI.

    python -m servicemate.cli --customer C001 --date 2026-12-10

Each run is a fresh program start (Task 4c: later sessions run as a new process on their
own date). Commands: /budget  /state  /memory  /quit (ends the session and saves a summary)
"""
from __future__ import annotations

import argparse
import json
import sys

from . import logger
from .agent import ServiceMate, CrashForTest
from .budget import format_report
from .db import init_db


def main(argv=None):
    ap = argparse.ArgumentParser(description="ServiceMate car-rental assistant")
    ap.add_argument("--customer", required=True, help="customer id, e.g. C001")
    ap.add_argument("--date", required=True, help="session date YYYY-MM-DD")
    ap.add_argument("--reset-db", action="store_true", help="re-create the database from seed data")
    a = ap.parse_args(argv)
    import os
    if os.environ.get("SM_CASE_ID"):
        logger.set_context(case_id=os.environ["SM_CASE_ID"])
    conn = init_db(reset=a.reset_db)
    bot = ServiceMate(a.customer, a.date, conn=conn)
    print(f"[ServiceMate | customer {a.customer} | date {a.date} | model {bot.llm.backend}:{bot.llm.model}]")
    print("bot>", bot.start())
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            text = "/quit"
        if not text:
            continue
        if text == "/quit":
            bot.end_session()
            print("bot> Goodbye! (session saved)")
            break
        if text == "/budget":
            rep = getattr(bot, "last_budget", None)
            print(format_report(rep) if rep else "no LLM prompt built yet this session")
            continue
        if text == "/state":
            print(json.dumps(bot.state.snapshot(), indent=1))
            continue
        if text == "/memory":
            print(json.dumps({"facts": bot.ltm.facts(), "episodes": bot.ltm.episodes(),
                              "summaries": bot.ltm.summaries()}, indent=1, default=str))
            continue
        try:
            print("bot>", bot.handle(text))
        except CrashForTest as e:
            print(f"!! {e} - state was saved; start the program again to resume")
            sys.exit(3)
        rep = getattr(bot, "last_budget", None)
        if rep and (rep.cut or rep.compressed):
            print("   [budget]", format_report(rep).replace("\n", " | "))
            bot.last_budget = None


if __name__ == "__main__":
    main()
