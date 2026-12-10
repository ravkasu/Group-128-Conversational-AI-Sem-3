"""Token budget manager - the V21 special challenge (Task 4e, Task 6).

Rule: the WHOLE prompt plus 400 tokens reserved for the reply must fit in 3,000 tokens,
so every LLM call gets at most 2,600 input tokens. The prompt is built from labelled chunks;
when they do not fit, a strategy decides what to cut, and the cut list is logged every turn
("show what gets cut each turn") and printed with /budget in the CLI.

Strategies (SM_BUDGET_STRATEGY):
  priority : cut by importance. Order of sacrifice:
             few-shot examples (NLU call) -> old history -> rolling summary -> low-ranked long-term memory -> tool observations
             (first compressed to their key fields, then dropped oldest-first) -> user text
             (middle-truncated, last resort). System rules, tool list, task state are never cut.
  fifo     : baseline - drop the earliest chunks in prompt order (whatever comes first after
             the system prompt) until it fits.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import logger
from .config import CONFIG
from .llm import count_tokens

# Lower number = more important. Pinned chunks are never dropped.
PRIORITY = {"system": 0, "tools": 0, "task_state": 0, "user": 0,
            "observation": 2, "memory": 3, "summary": 4, "history": 5, "examples": 6}


@dataclass
class Chunk:
    part: str            # system | tools | task_state | memory | summary | history | observation | user | examples
    role: str            # system | user | assistant
    text: str
    order: int           # position in the final prompt
    rank: float = 0.0    # within a part: higher = more valuable (e.g. memory score, recency)
    pinned: bool = False
    tokens: int = 0
    compressed: bool = False

    def __post_init__(self):
        self.tokens = count_tokens(self.text) + 4


@dataclass
class BudgetReport:
    budget: int
    reply_reserve: int
    used: int = 0
    per_part: dict = field(default_factory=dict)
    cut: list = field(default_factory=list)
    compressed: list = field(default_factory=list)
    fits: bool = True


def _compress_observation(text: str, max_tokens: int = 70) -> str:
    """Keep only key fields of a tool result (ids, dates, totals, errors)."""
    try:
        obj = json.loads(text.split(":", 1)[1]) if text.startswith("Observation") else json.loads(text)
    except Exception:
        obj = None
    if isinstance(obj, dict):
        keep = {}
        def walk(o, depth=0):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k in ("ok", "code", "message", "reservation_id", "car_id", "total", "status", "fee",
                             "pickup_date", "return_date", "needs_confirmation"):
                        keep.setdefault(k, v if not isinstance(v, (list, dict)) else None)
                    if isinstance(v, list) and k in ("available", "reservations"):
                        keep[k] = [x.get("car_id") or x.get("reservation_id") for x in v[:6] if isinstance(x, dict)]
                    elif isinstance(v, dict) and depth < 2:
                        walk(v, depth + 1)
        walk(obj)
        out = "Observation (compressed): " + json.dumps({k: v for k, v in keep.items() if v is not None})
    else:
        out = text
    words = out.split()
    while count_tokens(out) > max_tokens and len(words) > 10:
        words = words[: int(len(words) * 0.8)]
        out = " ".join(words) + " ..."
    return out


def _truncate_middle(text: str, max_tokens: int) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    words = text.split()
    keep = max(10, int(len(words) * max_tokens / max(1, count_tokens(text))) - 6)
    head, tail = words[: keep // 2], words[-(keep // 2):]
    return " ".join(head) + " [...cut...] " + " ".join(tail)


def fit(chunks: list[Chunk], purpose: str, strategy: str | None = None, budget: int | None = None) -> tuple[list[dict], BudgetReport]:
    strategy = strategy or CONFIG.budget_strategy
    budget = budget or CONFIG.input_budget
    rep = BudgetReport(budget=budget, reply_reserve=CONFIG.reply_reserve)
    live = list(chunks)

    def total():
        return sum(c.tokens for c in live) + 2

    if total() > budget:
        if strategy == "fifo":
            for c in sorted([c for c in live if not c.pinned], key=lambda c: c.order):
                if total() <= budget:
                    break
                live.remove(c)
                rep.cut.append({"part": c.part, "tokens": c.tokens, "preview": c.text[:50]})
        else:
            # 1) drop by priority (least important part first; inside a part lowest rank first)
            cand = sorted([c for c in live if not c.pinned and c.part != "observation"],
                          key=lambda c: (-PRIORITY.get(c.part, 9), c.rank, c.order))
            for c in cand:
                if total() <= budget:
                    break
                live.remove(c)
                rep.cut.append({"part": c.part, "tokens": c.tokens, "preview": c.text[:50]})
            # 2) compress observations, oldest first, then drop oldest
            obs = sorted([c for c in live if c.part == "observation"], key=lambda c: c.order)
            for c in obs[:-1] + obs[-1:]:
                if total() <= budget:
                    break
                before = c.tokens
                c.text = _compress_observation(c.text)
                c.tokens = count_tokens(c.text) + 4
                c.compressed = True
                rep.compressed.append({"part": c.part, "from": before, "to": c.tokens})
            for c in obs[:-1]:
                if total() <= budget:
                    break
                if c in live:
                    live.remove(c)
                    rep.cut.append({"part": c.part, "tokens": c.tokens, "preview": c.text[:50]})
        # 3) last resort: shorten the user's own text (very long messages - edge case)
        if total() > budget:
            for c in live:
                if c.part == "user":
                    over = total() - budget
                    before = c.tokens
                    c.text = _truncate_middle(c.text, max(60, c.tokens - over - 10))
                    c.tokens = count_tokens(c.text) + 4
                    rep.compressed.append({"part": "user", "from": before, "to": c.tokens})
    rep.used = total()
    rep.fits = rep.used <= budget
    for c in live:
        rep.per_part[c.part] = rep.per_part.get(c.part, 0) + c.tokens

    # assemble: all system-role chunks -> one system message; then history; then final user msg
    live.sort(key=lambda c: c.order)
    sys_txt = "\n\n".join(c.text for c in live if c.role == "system")
    msgs = [{"role": "system", "content": sys_txt}] if sys_txt else []
    tail = []
    for c in live:
        if c.role == "system":
            continue
        if c.part == "history":
            msgs.append({"role": c.role, "content": c.text})
        else:
            tail.append(c.text)
    if tail:
        msgs.append({"role": "user", "content": "\n".join(tail)})
    logger.log("budget", purpose=purpose, strategy=strategy, budget=budget, reply_reserve=CONFIG.reply_reserve,
               used=rep.used, fits=rep.fits, per_part=rep.per_part, cut=rep.cut, compressed=rep.compressed,
               n_cut=len(rep.cut), cut_tokens=sum(x["tokens"] for x in rep.cut))
    return msgs, rep


def format_report(rep: BudgetReport) -> str:
    lines = [f"Budget {rep.used}/{rep.budget} input tokens (+{rep.reply_reserve} reserved for reply = "
             f"{rep.used + rep.reply_reserve}/{rep.budget + rep.reply_reserve})"]
    lines.append("  parts: " + ", ".join(f"{k}={v}" for k, v in sorted(rep.per_part.items())))
    if rep.cut:
        lines.append("  CUT: " + "; ".join(f"{c['part']}({c['tokens']}t) '{c['preview'][:30]}'" for c in rep.cut))
    if rep.compressed:
        lines.append("  COMPRESSED: " + "; ".join(f"{c['part']} {c['from']}->{c['to']}t" for c in rep.compressed))
    if not rep.cut and not rep.compressed:
        lines.append("  nothing cut")
    return "\n".join(lines)
