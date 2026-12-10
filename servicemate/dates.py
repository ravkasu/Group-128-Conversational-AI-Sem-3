"""Deterministic date resolver (Task 6 'own improvement').

Small models are poor at calendar arithmetic ("next Friday" from a session date). This
module finds date expressions in the customer's text and resolves them against the SESSION
date, then (a) gives the LLM explicit hints and (b) repairs NLU dates that disagree.
Toggle with SM_DATE_RESOLVER=0 to measure its effect (experiments/exp_improvement.py).
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "a": 1,
            "ek": 1, "do": 2, "teen": 3}

_MONTH_RE = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"


def _next_weekday(today: date, wd: int, force_next_week: bool) -> date:
    delta = (wd - today.weekday()) % 7
    if delta == 0:
        delta = 7
    if force_next_week and delta < 7 and (today + timedelta(days=delta)).isocalendar()[1] == today.isocalendar()[1]:
        delta += 7
    return today + timedelta(days=delta)


def _mk(today: date, d: int, m: int, y: int | None = None) -> date | None:
    explicit_year = y is not None
    y = y or today.year
    try:
        out = date(y, m, d)
    except ValueError:
        return None
    if not explicit_year and m < today.month:
        out = date(y + 1, m, d)        # "5 Jan" said in December means next year
    return out


def find_dates(text: str, today: date) -> list[tuple[str, date]]:
    """Return [(matched text, resolved date)] in order of appearance."""
    t = text.lower()
    found: list[tuple[int, str, date]] = []

    def add(m, d):
        if d:
            found.append((m.start(), m.group(0), d))

    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", t):
        try:
            add(m, date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    for m in re.finditer(r"\b(\d{1,2})[/.](\d{1,2})(?:[/.](\d{2,4}))?\b", t):
        y = m.group(3)
        y = (int(y) + 2000 if len(y) == 2 else int(y)) if y else None
        add(m, _mk(today, int(m.group(1)), int(m.group(2)), y))
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_RE}\b", t):
        add(m, _mk(today, int(m.group(1)), MONTHS[m.group(2)[:3]]))
    for m in re.finditer(rf"\b{_MONTH_RE}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", t):
        add(m, _mk(today, int(m.group(2)), MONTHS[m.group(1)[:3]]))
    for m in re.finditer(r"\b(day after tomorrow|tomorrow|today|tonight)\b", t):
        off = {"today": 0, "tonight": 0, "tomorrow": 1, "day after tomorrow": 2}[m.group(1)]
        add(m, today + timedelta(days=off))
    for m in re.finditer(r"\b(?:(next|this|coming)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", t):
        add(m, _next_weekday(today, WEEKDAYS.index(m.group(2)), m.group(1) == "next"))
    for m in re.finditer(r"\b(?:this\s+|next\s+)?weekend\b", t):
        add(m, _next_weekday(today, 5, "next" in m.group(0)))
    # drop matches fully inside an earlier, longer match ("day after tomorrow" vs "tomorrow")
    found.sort(key=lambda x: (x[0], -len(x[1])))
    out, last_end = [], -1
    for start, s, d in found:
        if start < last_end:
            continue
        out.append((s, d))
        last_end = start + len(s)
    return out


def find_duration(text: str) -> int | None:
    t = text.lower()
    m = re.search(r"\bfor\s+(\d+|one|two|three|four|five|six|seven|a)\s+(day|days|night|nights|week|weeks)\b", t)
    if not m:
        m = re.search(r"\b(\d+|ek|do|teen)\s+(din|day|days)\b", t)
    if not m:
        return None
    n = m.group(1)
    n = int(n) if n.isdigit() else NUMWORDS.get(n, 1)
    unit = m.group(2)
    return n * 7 if unit.startswith("week") else n


def hints(text: str, session_date: str) -> dict:
    today = datetime.strptime(session_date, "%Y-%m-%d").date()
    ds = find_dates(text, today)
    dur = find_duration(text)
    h = {"dates": [{"text": s, "date": str(d)} for s, d in ds]}
    if dur:
        h["duration_days"] = dur
    if "weekend" in text.lower() and len(ds) == 1:
        h["weekend_return"] = str(ds[0][1] + timedelta(days=2))
    return h


def hint_line(text: str, session_date: str) -> str:
    h = hints(text, session_date)
    parts = [f"'{x['text']}'={x['date']}" for x in h["dates"]]
    if "duration_days" in h:
        parts.append(f"duration={h['duration_days']} days")
    return ("Date hints: " + "; ".join(parts)) if parts else ""
