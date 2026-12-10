"""Conversation state kept OUTSIDE the LLM (Task 4a) and restart support (Task 3d).

The state is a plain JSON file per customer (state/<customer_id>.json), written after every
step that changes it (atomic write: temp file + rename). If the program stops in the middle
of a task, the next start for the same customer and date reloads it and continues - e.g. a
booking that was waiting for confirmation is offered again, never silently executed twice.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .config import CONFIG


@dataclass
class ConversationState:
    customer_id: str
    session_date: str
    turn: int = 0
    status: str = "idle"                      # idle | collecting | awaiting_confirmation | running_task
    task: dict = field(default_factory=dict)  # {"intent":..., "slots":{...}} the task being worked on
    queue: list = field(default_factory=list) # further intents from a multi-request message
    pending_action: dict = field(default_factory=dict)   # {"tool","args","summary"} waiting for "yes"
    pending_memory: list = field(default_factory=list)   # facts waiting for the customer's permission
    react_trace: list = field(default_factory=list)      # steps of the running ReAct task
    last_results: dict = field(default_factory=dict)     # last search / list results (ids shown to customer)
    history: list = field(default_factory=list)          # verbatim recent turns (short-term memory)
    summary: str = ""                                    # rolling summary of evicted turns
    evicted_count: int = 0
    completed_actions: list = field(default_factory=list)  # ids of changes done this session
    last_question: str = ""

    # ---------------------------------------------------------------- persistence
    @staticmethod
    def path(customer_id: str) -> Path:
        return Path(CONFIG.state_dir) / f"{customer_id}.json"

    def save(self) -> None:
        p = self.path(self.customer_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1, ensure_ascii=False))
        os.replace(tmp, p)

    @classmethod
    def load(cls, customer_id: str, session_date: str):
        """Returns (state, resumed: bool, previous_state_or_None)."""
        p = cls.path(customer_id)
        if p.exists():
            d = json.loads(p.read_text())
            old = cls(**d)
            if old.session_date == session_date:
                return old, True, None
            return cls(customer_id, session_date), False, old     # new session on a new date
        return cls(customer_id, session_date), False, None

    # ---------------------------------------------------------------- helpers
    def snapshot(self) -> dict:
        """Compact view for the log / report (what changed across turns)."""
        return {"turn": self.turn, "status": self.status, "task": self.task, "queue": [q["intent"] for q in self.queue],
                "pending_action": self.pending_action.get("summary"), "pending_memory": self.pending_memory,
                "history_msgs": len(self.history), "has_summary": bool(self.summary)}

    def scrub(self, term: str) -> int:
        """Remove a forgotten term from everything held in the live state. Returns #places changed."""
        n = 0
        pat = re.compile(re.escape(term), re.I)
        for m in self.history:
            if pat.search(m["content"]):
                m["content"] = pat.sub("[forgotten]", m["content"])
                n += 1
        if pat.search(self.summary):
            self.summary = pat.sub("[forgotten]", self.summary)
            n += 1
        before = len(self.pending_memory)
        self.pending_memory = [x for x in self.pending_memory if term not in x.get("value", "").lower()]
        n += before - len(self.pending_memory)
        return n
