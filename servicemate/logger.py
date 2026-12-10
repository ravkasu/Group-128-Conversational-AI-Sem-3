"""Append-only JSONL event log (Task 'Keep a log').

Every LLM call, tool call, budget decision, memory operation and turn outcome is one JSON
line. Report numbers are computed ONLY from this file (see experiments/analyze_log.py).

Privacy (Task 4d): free text is passed through `redact()` before it is written, and the
customer id is replaced by a salted hash so the log holds no personal details.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path

from .config import CONFIG

_SALT = "servicemate-v21"
_RUN_ID = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
_context: dict = {}

_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<EMAIL>"),
    (re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"), "<PHONE>"),
    (re.compile(r"\b[A-Z]{2}\d{2}[ -]?\d{4}\d{7}\b"), "<LICENSE>"),     # Indian DL format
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "<CARDNO>"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "<PAN>"),
]
# customer names are synthetic, but we still redact the known ones from the seed data
_NAMES: set[str] = set()


def register_names(names) -> None:
    for n in names:
        for part in n.split():
            if len(part) > 2:
                _NAMES.add(part)


def redact(text):
    if text is None:
        return None
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, default=str)
    for pat, rep in _PATTERNS:
        text = pat.sub(rep, text)
    for n in _NAMES:
        text = re.sub(rf"\b{re.escape(n)}\b", "<NAME>", text)
    return text


def pseudonym(customer_id: str | None) -> str | None:
    if not customer_id:
        return customer_id
    return "cust_" + hashlib.sha256((_SALT + customer_id).encode()).hexdigest()[:10]


def set_context(**kw) -> None:
    """Fields attached to every subsequent event (case id, session date, turn no...)."""
    for k, v in kw.items():
        if v is None:
            _context.pop(k, None)
        else:
            _context[k] = v


def get_context() -> dict:
    return dict(_context)


def log(event: str, **fields) -> dict:
    rec = {
        "ts": time.time(),
        "run_id": _RUN_ID,
        "run_tag": CONFIG.run_tag,
        "event": event,
        **_context,
        **fields,
    }
    if "customer_id" in rec:
        rec["customer"] = pseudonym(rec.pop("customer_id"))
    path = Path(CONFIG.log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rec


def run_id() -> str:
    return _RUN_ID
