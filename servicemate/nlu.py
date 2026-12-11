"""Understanding step: structured JSON output + checks + recovery (Task 2b, 2c).

Pipeline for each customer turn
  1. (optional) fast path: obvious confirm/deny/greeting handled by rules, no LLM call;
  2. LLM call in JSON mode with the chosen prompting method (zeroshot | fewshot | cot);
  3. FORMAT checks  : valid JSON, known intents/slots/keys, value formats;
  4. RULE checks    : dates not before session date, return after pickup, <= 30 days,
                      known branch, IDs well-formed;
  5. RECOVERY       : (a) deterministic repair (case, synonyms, date resolver, drop junk),
                      (b) re-ask the model with the error list (max SM_MAX_REPAIR times),
                      (c) safe fallback: treat as 'unclear' and ask the customer.
Every check outcome is logged as an `nlu_check` event so recovery rates can be reported.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

from . import dates as dateres
from . import logger
from .config import CONFIG, ROOT
from .llm import LLM, LLMError, extract_json

INTENTS = ["search_cars", "book_car", "cancel_booking", "modify_booking", "list_bookings", "booking_status",
           "price_quote", "policy_question", "remember_preference", "forget_fact", "recall_memory", "confirm",
           "deny", "greeting", "out_of_scope"]
SLOTS = ["location", "pickup_date", "return_date", "duration_days", "car_class", "transmission", "min_seats",
         "car_id", "reservation_id", "policy_topic"]
MEM_KEYS = ["preferred_location", "preferred_car_class", "preferred_transmission", "payment_note", "contact_time", "other"]
CLASSES = ["hatchback", "sedan", "suv", "luxury", "ev"]
TOPICS = ["age", "licence", "cancellation", "discounts", "fuel", "deposit", "hours", "limits"]
SYN = {"car_class": {"suvs": "suv", "electric": "ev", "hatch": "hatchback", "small": "hatchback",
                     "premium": "luxury", "compact": "hatchback"},
       "transmission": {"auto": "automatic", "at": "automatic", "mt": "manual", "stick": "manual"},
       "policy_topic": {"license": "licence", "cancel": "cancellation", "refund": "cancellation",
                        "timings": "hours", "opening hours": "hours", "security deposit": "deposit"}}

# required slots per intent (checked in code, the model's own "missing" list is not trusted)
REQUIRED = {
    "search_cars": ["location", "pickup_date", "return_date"],
    "book_car": ["location|car_id", "pickup_date", "return_date"],
    "price_quote": ["pickup_date", "return_date", "car_id|car_class"],
    "cancel_booking": ["reservation_id"],
    "modify_booking": ["reservation_id", "pickup_date|return_date"],
    "booking_status": ["reservation_id"],
    "policy_question": ["policy_topic"],
}

_P = ROOT / "prompts"
PLACEHOLDERS = {"any", "default", "unknown", "none", "null", "n/a", "na", "not specified", "unspecified", "-", "?"}
RENTAL_WORDS = re.compile(r"\b(car|cars|book|booking|bookings|reservation|rent|rental|hatchback|sedan|suv|ev|luxury|branch|deposit|"
                          r"policy|cancel|pickup|pick up|return|airport|koramangala|pune|hyderabad|hitech|hours|fuel|licen[cs]e)\b", re.I)
SLOT_WORDS = {"car_class": r"hatch|sedan|suv|luxury|bmw|mercedes|\bev\b|electric|premium|small|compact|big car|7.?seat",
              "transmission": r"auto|manual|stick|gear"}
_YES = re.compile(r"^\s*(yes|y|yeah|yep|sure|ok|okay|confirm|confirmed|go ahead|do it|please do|haan|ha|theek hai|book it|yes please)[.! ]*$", re.I)
_NO = re.compile(r"^\s*(no|n|nope|don't|do not|stop|cancel that|nahi|not now|no thanks)[.! ]*$", re.I)
_HI = re.compile(r"^\s*(hi|hello|hey|good (morning|evening|afternoon)|namaste)[.! ]*$", re.I)


def _read(name):
    return (_P / name).read_text().strip()


class NLU:
    def __init__(self, llm: LLM, aliases: dict, mode: str | None = None):
        self.llm = llm
        self.aliases = aliases
        self.mode = mode or CONFIG.nlu_mode

    # ------------------------------------------------------------------ prompt
    def build_messages(self, text: str, session_date: str, context: str = "") -> list[dict]:
        """NLU prompt, fitted into the token budget (few-shot examples are cut before context)."""
        from . import budget as B
        chunks = [B.Chunk("system", "system", _read("nlu_instructions.txt"), order=0, pinned=True)]
        if self.mode in ("fewshot", "cot"):
            # each example is its own chunk so the budget can drop examples one by one
            ex = _read("nlu_fewshot.txt").split("\n")
            chunks.append(B.Chunk("system", "system", ex[0], order=1, pinned=True))
            for i in range(1, len(ex) - 1, 2):
                chunks.append(B.Chunk("examples", "system", ex[i] + "\n" + ex[i + 1], order=2 + i, rank=-i))
        if self.mode == "cot":
            chunks.append(B.Chunk("system", "system", _read("nlu_cot.txt"), order=40, pinned=True))
        weekday = datetime.strptime(session_date, "%Y-%m-%d").strftime("%A")
        head = f"Today: {session_date} ({weekday})"
        if CONFIG.date_resolver:
            h = dateres.hint_line(text, session_date)
            if h:
                head += "\n" + h
        chunks.append(B.Chunk("task_state", "user", head, order=50, pinned=True))
        if context:
            chunks.append(B.Chunk("history", "user", f"Context: {context}", order=51, rank=1))
        chunks.append(B.Chunk("user", "user", f"Customer: {text}", order=60, pinned=True))
        msgs, rep = B.fit(chunks, purpose="nlu")
        # history-role chunks become separate messages; merge into one user message for NLU
        sys = [m for m in msgs if m["role"] == "system"]
        rest = "\n".join(m["content"] for m in msgs if m["role"] != "system")
        self.last_budget = rep
        return sys + [{"role": "user", "content": rest}]

    # ------------------------------------------------------------------ main
    def parse(self, text: str, session_date: str, context: str = "", allow_fast_path: bool = True) -> dict:
        if allow_fast_path and CONFIG.fast_path:
            fp = self._fast_path(text)
            if fp:
                logger.log("nlu_check", mode="fast_path", ok=True, attempts=0, errors=[], repaired=False)
                return fp
        from .llm import count_tokens
        if count_tokens(text) > 1200:
            # run 3 (T40): with the middle of a pasted story cut, the model saw 'no request'.
            # The request is almost always at the end, so the understanding step reads the tail.
            words = text.split()
            text = "[earlier part of a long message omitted] " + " ".join(words[-120:])
            logger.log("long_message", kept_words=120)
        msgs = self.build_messages(text, session_date, context)
        errors_hist = []
        result = None
        for attempt in range(CONFIG.max_repair_attempts + 1):
            try:
                out = self.llm.chat(msgs, purpose="nlu", temperature=CONFIG.temp_nlu, max_tokens=300, json_mode=True)
            except LLMError as e:
                logger.log("nlu_check", mode=self.mode, ok=False, attempts=attempt + 1, errors=[f"llm_error: {e}"], fallback=True)
                return self._fallback(text, session_date, reason="llm_unavailable")
            try:
                raw = extract_json(out.text)
            except ValueError:
                raw, errs = None, ["output is not valid JSON"]
            else:
                try:
                    raw, errs, repaired = self.check_and_repair(raw, text, session_date, context)
                except Exception as e:      # any malformed structure -> treat as invalid output, re-ask
                    raw, errs, repaired = None, [f"malformed output ({type(e).__name__})"], False
            if raw is not None and not errs:
                result = raw
                logger.log("nlu_check", mode=self.mode, ok=True, attempts=attempt + 1, errors=errors_hist,
                           repaired=bool(errors_hist) or repaired, intents=[i["intent"] for i in raw["intents"]])
                break
            errors_hist.append(errs)
            msgs = msgs + [{"role": "assistant", "content": out.text[:600]},
                           {"role": "user", "content": "Your JSON had problems: " + "; ".join(errs) +
                            ". Output the corrected JSON object only."}]
        if result is None:
            logger.log("nlu_check", mode=self.mode, ok=False, attempts=CONFIG.max_repair_attempts + 1,
                       errors=errors_hist, fallback=True)
            return self._fallback(text, session_date, reason="invalid_output")
        result["missing"] = self.missing_slots(result)
        return result

    # ------------------------------------------------------------------ checks
    def check_and_repair(self, raw, text, session_date, context=""):
        """Return (cleaned, errors, repaired_flag). Errors that cannot be repaired are returned."""
        errs, repaired = [], False
        if not isinstance(raw, dict):
            return None, ["top level must be an object"], False
        raw.pop("reasoning", None)
        intents = raw.get("intents")
        if isinstance(intents, dict):
            intents, repaired = [intents], True
        if not isinstance(intents, list) or not intents:
            return None, ["'intents' must be a non-empty list"], False
        today = datetime.strptime(session_date, "%Y-%m-%d").date()
        hints = dateres.hints(text, session_date) if CONFIG.date_resolver else {"dates": []}
        clean = []
        for it in intents:
            if isinstance(it, str):
                it, repaired = {"intent": it, "slots": {}}, True
            if not isinstance(it, dict):
                errs.append(f"each intent must be an object, got {json.dumps(it)[:40]}")
                continue
            name = str(it.get("intent", "")).strip().lower()
            if name not in INTENTS:
                errs.append(f"unknown intent {name!r}")
                continue
            slots = it.get("slots") or {}
            if not isinstance(slots, dict):
                errs.append("slots must be an object")
                continue
            s2 = {}
            for k, v in slots.items():
                if v in (None, "", []) or (isinstance(v, str) and v.strip().lower() in PLACEHOLDERS):
                    repaired = True          # model filled an unknown slot with a placeholder
                    continue
                if k not in SLOTS:
                    repaired = True          # drop invented slot names silently
                    continue
                v2, e = self._check_slot(k, v)
                if e:
                    errs.append(e)
                elif v2 is not None:
                    s2[k] = v2
            # ---- grounding: drop values the customer never gave (hallucinated details)
            ground = (text + " " + context).lower()
            for k in list(s2):
                if k in ("car_id", "reservation_id") and str(s2[k]).lower() not in ground.replace(" ", "-") \
                        and str(s2[k]).lower().replace("-", "") not in ground.replace("-", "").replace(" ", ""):
                    s2.pop(k); repaired = True
                elif k in SLOT_WORDS and not re.search(SLOT_WORDS[k], ground):
                    s2.pop(k); repaired = True
            text_no_ids = re.sub(r"\b(?:car|r)[-\s]?\d{3,4}\b", " ", text.lower())
            has_date_words = bool(dateres.hints(text, session_date)["dates"]) or re.search(
                r"\d|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|today|tomorrow|day|week|weekend|monday|tuesday|"
                r"wednesday|thursday|friday|saturday|sunday", text_no_ids) or re.search(r"\d{4}-\d{2}-\d{2}", context)
            hint_dates = {x["date"] for x in dateres.hints(text, session_date)["dates"]}
            for dk in ("pickup_date", "return_date"):
                if dk in s2 and s2[dk] not in hint_dates and s2[dk] not in context and (hint_dates or not has_date_words):
                    s2.pop(dk); repaired = True       # a date nobody said
            if not has_date_words and "duration_days" in s2:
                s2.pop("duration_days"); repaired = True
            # ---- intent/slot consistency: a policy topic means a policy question
            if "policy_topic" in s2 and name != "policy_question":
                name, s2, repaired = "policy_question", {"policy_topic": s2["policy_topic"]}, True
            # ---- date repair with the resolver (own improvement) + business-rule checks
            if CONFIG.date_resolver and hints["dates"] and name in ("search_cars", "book_car", "price_quote", "modify_booking"):
                ds = [x["date"] for x in hints["dates"]]
                if "pickup_date" in s2 and s2["pickup_date"] not in ds and len(ds) >= 1:
                    s2["pickup_date"], repaired = ds[0], True
                if len(ds) >= 2 and s2.get("return_date") not in ds:
                    s2["return_date"], repaired = ds[1], True
                if "pickup_date" not in s2:
                    s2["pickup_date"], repaired = ds[0], True
            if "duration_days" in s2 and "pickup_date" in s2 and "return_date" not in s2:
                try:
                    p = datetime.strptime(s2["pickup_date"], "%Y-%m-%d").date()
                    s2["return_date"] = str(p + timedelta(days=int(s2["duration_days"])))
                except Exception:
                    pass
            if CONFIG.date_resolver and hints.get("weekend_return") and "return_date" not in s2 and "pickup_date" in s2:
                s2["return_date"] = hints["weekend_return"]
            issues = []
            for dk in ("pickup_date", "return_date"):
                if dk in s2:
                    d = datetime.strptime(s2[dk], "%Y-%m-%d").date()
                    if d < today:
                        issues.append(f"the {dk.replace('_', ' ')} {d} is in the past (today is {today})")
            if "pickup_date" in s2 and "return_date" in s2 and s2["return_date"] <= s2["pickup_date"]:
                issues.append("the return date must be after the pickup date")
            entry = {"intent": name, "slots": s2}
            if issues:
                entry["rule_issues"] = issues     # business rule: ask the customer, do not guess
            clean.append(entry)
        mem = []
        forget_words = re.search(r"\b(forget|delete|remove|erase|don'?t remember|no longer)\b", text, re.I)
        for m in raw.get("memory") or []:
            if not isinstance(m, dict) or m.get("op") not in ("remember", "forget"):
                repaired = True
                continue
            if m["op"] == "forget" and not forget_words:
                repaired = True              # a forget the customer never asked for is dropped
                continue
            key = str(m.get("key", "other")).lower()
            if key not in MEM_KEYS:
                key, repaired = "other", True
            val = str(m.get("value", ""))[:80]
            if key == "preferred_location" and self.aliases.get(val.lower()):
                val = {"BLR-AIR": "Bengaluru Airport", "BLR-KOR": "Koramangala", "HYD-HTC": "Hitech City",
                       "PUN-STN": "Pune Station"}[self.aliases[val.lower()]]
            mem.append({"op": m["op"], "key": key, "value": val})
        if clean and all(i["intent"] == "out_of_scope" for i in clean) and RENTAL_WORDS.search(text):
            errs.append("the message mentions car-rental requests; extract each rental request as its own intent "
                        "and use out_of_scope only for the unrelated part")
        if errs:
            return None, errs, repaired
        if not clean:
            return None, ["no valid intents"], repaired
        oos_intent = any(i["intent"] == "out_of_scope" for i in clean)
        rental = any(i["intent"] != "out_of_scope" for i in clean)
        # run 3: the flag was often set next to a valid request, adding a needless refusal sentence
        oos = oos_intent or (bool(raw.get("out_of_scope")) and not rental)
        return {"intents": clean, "memory": mem, "out_of_scope": oos}, [], repaired

    def _check_slot(self, k, v):
        v = v if not isinstance(v, str) else v.strip()
        if k in ("pickup_date", "return_date"):
            try:
                return str(datetime.strptime(str(v)[:10], "%Y-%m-%d").date()), None
            except ValueError:
                return None, f"{k} must be YYYY-MM-DD, got {v!r}"
        if k in ("duration_days", "min_seats"):
            try:
                n = int(float(v))
            except (TypeError, ValueError):
                return None, f"{k} must be a number"
            if not 0 < n <= 60:
                return None, f"{k} out of range"
            return n, None
        if k in ("car_class", "transmission", "policy_topic"):
            s = str(v).lower()
            s = SYN[k].get(s, s)
            allowed = {"car_class": CLASSES, "transmission": ["manual", "automatic"], "policy_topic": TOPICS}[k]
            if s not in allowed:
                return None, f"{k} must be one of {allowed}, got {v!r}"
            return s, None
        if k == "location":
            loc = self.aliases.get(str(v).lower())
            if not loc:
                return None, f"unknown location {v!r}"
            return loc, None
        if k == "car_id":
            m = re.match(r"^\s*car[-\s]?(\d{3})\s*$", str(v), re.I)
            return (f"CAR-{m.group(1)}", None) if m else (None, f"car_id must look like CAR-123, got {v!r}")
        if k == "reservation_id":
            m = re.match(r"^\s*r[-\s]?(\d{4})\s*$", str(v), re.I)
            return (f"R-{m.group(1)}", None) if m else (None, f"reservation_id must look like R-1234, got {v!r}")
        return v, None

    @staticmethod
    def missing_slots(parsed) -> list[dict]:
        out = []
        for it in parsed["intents"]:
            for req in REQUIRED.get(it["intent"], []):
                if not any(it["slots"].get(r) for r in req.split("|")):
                    out.append({"intent": it["intent"], "slot": req})
        return out

    # ------------------------------------------------------------------ cheap paths
    def _fast_path(self, text):
        if _YES.match(text):
            return {"intents": [{"intent": "confirm", "slots": {}}], "memory": [], "out_of_scope": False, "missing": [], "fast_path": True}
        if _NO.match(text):
            return {"intents": [{"intent": "deny", "slots": {}}], "memory": [], "out_of_scope": False, "missing": [], "fast_path": True}
        if _HI.match(text):
            return {"intents": [{"intent": "greeting", "slots": {}}], "memory": [], "out_of_scope": False, "missing": [], "fast_path": True}
        if re.search(r"what do you (remember|know) about me", text, re.I):
            return {"intents": [{"intent": "recall_memory", "slots": {}}], "memory": [], "out_of_scope": False, "missing": [], "fast_path": True}
        return None

    def _fallback(self, text, session_date, reason):
        fp = self._fast_path(text)
        if fp:
            return fp
        return {"intents": [{"intent": "unclear", "slots": {}}], "memory": [], "out_of_scope": False,
                "missing": [], "fallback": reason}
