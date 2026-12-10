"""Short-term and long-term memory (Task 4b, 4c, 4d).

Short-term (within a session) - two strategies, chosen with SM_STM:
  window          : keep the last N user/assistant pairs verbatim, drop older ones.
  summary_window  : keep the last N pairs verbatim + a rolling LLM summary of evicted pairs.

Long-term (across sessions, stored in SQLite, scoped by customer_id):
  semantic  memory_facts      key -> value, one ACTIVE row per key. An update deactivates the
                              old row (kept as superseded_value for audit) - "changed fact
                              replaces old one".
  episodic  episodes          important events (bookings, cancellations, refusals).
  summaries session_summaries short summary of each finished session.
Retrieval (SM_LTM): ranked (keyword overlap + recency + importance), recency, or all.
Forget: removes the fact from memory_facts (hard delete), scrubs it from episodes,
session summaries and the live conversation state - "removed everywhere".
Privacy: preferences are only saved after the customer agrees (pending_memory in state).
"""
from __future__ import annotations

import math
import re
from datetime import datetime

from . import logger
from .config import CONFIG
from .llm import LLM, LLMError, count_tokens

_STOP = set("a an the i me my to for of and or in on at is are be it this that please want need with can you".split())


def _words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in _STOP and len(w) > 1}


# ====================================================================== short-term
class ShortTermMemory:
    def __init__(self, state, llm: LLM | None, strategy: str | None = None, window: int | None = None):
        self.state = state
        self.llm = llm
        self.strategy = strategy or CONFIG.stm_strategy
        self.window = window or CONFIG.stm_window_turns

    def add(self, role: str, text: str):
        self.state.history.append({"role": role, "content": text, "turn": self.state.turn})
        self._evict()

    def _evict(self):
        max_msgs = self.window * 2
        if len(self.state.history) <= max_msgs:
            return
        evicted = self.state.history[:-max_msgs]
        self.state.history = self.state.history[-max_msgs:]
        self.state.evicted_count += len(evicted)
        logger.log("stm_evict", strategy=self.strategy, n_evicted=len(evicted),
                   evicted_tokens=sum(count_tokens(m["content"]) for m in evicted))
        if self.strategy == "summary_window" and self.llm is not None:
            self._summarise(evicted)

    def _summarise(self, evicted):
        from pathlib import Path
        from .config import ROOT
        instr = (ROOT / "prompts" / "summary.txt").read_text().strip()
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in evicted)
        if self.state.summary:
            convo = f"Earlier summary: {self.state.summary}\n" + convo
        try:
            out = self.llm.chat([{"role": "system", "content": instr}, {"role": "user", "content": convo}],
                                purpose="stm_summary", temperature=CONFIG.temp_summary, max_tokens=120)
            self.state.summary = out.text.strip()[:600]
        except LLMError:
            # keep a cheap extractive summary rather than losing everything
            self.state.summary = (self.state.summary + " | " + " ".join(m["content"][:60] for m in evicted))[-600:]

    def render(self) -> list[dict]:
        msgs = []
        if self.strategy == "summary_window" and self.state.summary:
            msgs.append({"role": "system", "content": f"Earlier in this conversation: {self.state.summary}"})
        msgs += [{"role": m["role"], "content": m["content"]} for m in self.state.history]
        return msgs


# ====================================================================== long-term
class LongTermMemory:
    def __init__(self, conn, customer_id: str, session_date: str):
        self.conn = conn
        self.cid = customer_id
        self.date = session_date

    # ---- semantic facts --------------------------------------------------
    def remember(self, key: str, value: str, category: str = "preference", importance: float = 0.6) -> str:
        cur = self.conn.execute("SELECT * FROM memory_facts WHERE customer_id=? AND key=? AND active=1",
                                (self.cid, key)).fetchone()
        if cur and cur["value"].lower() == value.lower():
            return "unchanged"
        if cur:
            # changed fact: old row deactivated, new row active
            self.conn.execute("UPDATE memory_facts SET active=0 WHERE id=?", (cur["id"],))
            self.conn.execute(
                "INSERT INTO memory_facts (customer_id,key,value,category,importance,created_on,updated_on,active,superseded_value) VALUES (?,?,?,?,?,?,?,1,?)",
                (self.cid, key, value, category, importance, cur["created_on"], self.date, cur["value"]))
            logger.log("memory_op", op="update", key=key, customer_id=self.cid)
            return "updated"
        self.conn.execute(
            "INSERT INTO memory_facts (customer_id,key,value,category,importance,created_on,updated_on,active) VALUES (?,?,?,?,?,?,?,1)",
            (self.cid, key, value, category, importance, self.date, self.date))
        logger.log("memory_op", op="insert", key=key, customer_id=self.cid)
        return "inserted"

    def forget(self, key: str | None = None, value_hint: str | None = None, state=None) -> dict:
        """Remove a fact EVERYWHERE: facts table (all versions), episodes, summaries, live state."""
        rows = self.conn.execute("SELECT * FROM memory_facts WHERE customer_id=?", (self.cid,)).fetchall()
        targets = [r for r in rows if (key and key != "other" and r["key"] == key) or
                   (value_hint and value_hint.lower() in (r["value"] or "").lower())]
        terms = {t.lower() for r in targets for t in [r["value"], r["superseded_value"]] if t}
        if value_hint:
            terms.add(value_hint.lower())
        removed = {"facts": 0, "episodes": 0, "summaries": 0, "state": 0}
        for r in targets:
            self.conn.execute("DELETE FROM memory_facts WHERE id=?", (r["id"],))
            removed["facts"] += 1
        for t in terms:
            if len(t) < 3:
                continue
            for e in self.conn.execute("SELECT id, text FROM episodes WHERE customer_id=?", (self.cid,)).fetchall():
                if t in e["text"].lower():
                    self.conn.execute("UPDATE episodes SET text=? WHERE id=?",
                                      (re.sub(re.escape(t), "[forgotten]", e["text"], flags=re.I), e["id"]))
                    removed["episodes"] += 1
            for s in self.conn.execute("SELECT id, summary FROM session_summaries WHERE customer_id=?", (self.cid,)).fetchall():
                if t in s["summary"].lower():
                    self.conn.execute("UPDATE session_summaries SET summary=? WHERE id=?",
                                      (re.sub(re.escape(t), "[forgotten]", s["summary"], flags=re.I), s["id"]))
                    removed["summaries"] += 1
            if state is not None:
                removed["state"] += state.scrub(t)
        logger.log("memory_op", op="forget", key=key, removed=removed, customer_id=self.cid)
        return removed

    def facts(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT key, value, category, importance, updated_on FROM memory_facts WHERE customer_id=? AND active=1 ORDER BY key",
            (self.cid,))]

    def get(self, key: str):
        r = self.conn.execute("SELECT value FROM memory_facts WHERE customer_id=? AND key=? AND active=1", (self.cid, key)).fetchone()
        return r["value"] if r else None

    # ---- episodic -------------------------------------------------------
    def add_episode(self, kind: str, text: str, importance: float = 0.7):
        self.conn.execute("INSERT INTO episodes (customer_id,event_date,kind,text,importance) VALUES (?,?,?,?,?)",
                          (self.cid, self.date, kind, text, importance))
        logger.log("memory_op", op="episode", kind=kind, customer_id=self.cid)

    def episodes(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT event_date, kind, text, importance FROM episodes WHERE customer_id=? ORDER BY id", (self.cid,))]

    def add_session_summary(self, summary: str):
        if summary:
            self.conn.execute("INSERT INTO session_summaries (customer_id,session_date,summary) VALUES (?,?,?)",
                              (self.cid, self.date, summary[:500]))

    def summaries(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT session_date, summary FROM session_summaries WHERE customer_id=? ORDER BY id", (self.cid,))]

    # ---- retrieval --------------------------------------------------------
    def retrieve(self, query: str, k: int | None = None, method: str | None = None) -> list[dict]:
        """Return up to k memory items as {text, score, source}. Ranking (default):
             score = 0.5*keyword_overlap + 0.3*recency + 0.2*importance  (+0.2 for preferences)
           recency = exp(-days_old / 30). Preferences get a boost because they personalise
           almost every booking; episodes only surface when the query overlaps them."""
        k = k or CONFIG.ltm_top_k
        method = method or CONFIG.ltm_retrieval
        today = datetime.strptime(self.date, "%Y-%m-%d").date()
        items = []
        for f in self.facts():
            items.append({"text": f"{f['key'].replace('_', ' ')}: {f['value']}", "date": f["updated_on"],
                          "importance": f["importance"], "source": "fact", "boost": 0.2})
        for e in self.episodes():
            items.append({"text": f"{e['event_date']} {e['kind']}: {e['text']}", "date": e["event_date"],
                          "importance": e["importance"], "source": "episode", "boost": 0.0})
        for s in self.summaries():
            items.append({"text": f"session {s['session_date']}: {s['summary']}", "date": s["session_date"],
                          "importance": 0.4, "source": "summary", "boost": 0.0})
        q = _words(query)
        for it in items:
            age = max(0, (today - datetime.strptime(it["date"], "%Y-%m-%d").date()).days)
            rec = math.exp(-age / 30)
            w = _words(it["text"])
            overlap = len(q & w) / (len(q) or 1)
            if method == "recency":
                it["score"] = rec
            elif method == "all":
                it["score"] = 1.0
            else:
                it["score"] = 0.5 * min(1.0, overlap * 2) + 0.3 * rec + 0.2 * it["importance"] + it["boost"]
        items.sort(key=lambda x: (x["score"], x["date"]), reverse=True)
        out = items if method == "all" else items[:k]
        logger.log("ltm_retrieve", method=method, k=k, n_candidates=len(items), n_returned=len(out),
                   sources=[x["source"] for x in out])
        return out

    def describe_all(self) -> str:
        """Truthful answer to 'What do you remember about me?' - straight from storage, no LLM."""
        f, e, s = self.facts(), self.episodes(), self.summaries()
        if not (f or e or s):
            return "I don't have anything saved about you yet, apart from your bookings in our system."
        parts = []
        if f:
            parts.append("Saved preferences: " + "; ".join(f"{x['key'].replace('_', ' ')} = {x['value']}" for x in f) + ".")
        if e:
            parts.append("Past events: " + "; ".join(f"{x['event_date']} {x['text']}" for x in e[-5:]) + ".")
        if s:
            parts.append(f"I also keep short notes of {len(s)} earlier conversation(s).")
        parts.append("Say 'forget ...' to remove any of these.")
        return " ".join(parts)
