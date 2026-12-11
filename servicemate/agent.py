"""ServiceMate conversation manager (Tasks 1, 3, 4).

Per customer turn:  understand (nlu.py) -> route -> act (tools, ReAct) -> observe -> respond.

Router - orchestration pattern per request (Task 1c):
  * NO AGENT (deterministic handler, at most one read tool): greeting, policy question,
    "what do you remember", remember/forget, list my bookings, booking status.
  * WORKFLOW (fixed tool sequence): search cars, price quote.
  * REACT AGENT (think -> act -> observe -> repeat): book, change, cancel, and any message with
    several dependent requests. SM_AGENT_MODE=baseline swaps the ReAct loop for a fixed
    workflow (search -> pick first match -> book) used as the Task 3c baseline.

Safety gates in code:
  * data-changing tools are first called with confirmed=False (dry run: all checks run, no
    change). The summary is shown to the customer; only an explicit "yes" on the NEXT turn
    executes it (confirmed=True). Idempotency keys stop duplicate changes.
  * reply guard: a reply that claims a booking/cancellation/change that no successful tool
    result in this turn supports is replaced by an honest message.
"""
from __future__ import annotations

import json
import re

from . import budget as B
from . import logger
from .config import CONFIG, ROOT
from .db import init_db, customer_names, location_names
from .llm import LLM, LLMError, extract_json, count_tokens
from .memory import LongTermMemory, ShortTermMemory
from .nlu import NLU
from .state import ConversationState
from .tools import Toolbox, compact_tool_specs, WRITE_TOOLS, POLICIES

NO_AGENT = {"greeting", "policy_question", "recall_memory", "remember_preference", "forget_fact",
            "list_bookings", "booking_status", "confirm", "deny", "unclear", "out_of_scope"}
WORKFLOW = {"search_cars", "price_quote"}
AGENT = {"book_car", "cancel_booking", "modify_booking"}

QUESTIONS = {
    "location": "Which branch would you like to pick up from - Bengaluru Airport, Koramangala, Hitech City (Hyderabad) or Pune Station?",
    "location|car_id": "Which branch would you like to pick up from - Bengaluru Airport, Koramangala, Hitech City (Hyderabad) or Pune Station?",
    "pickup_date": "On which date would you like to pick up the car?",
    "return_date": "And on which date will you return it?",
    "car_id|car_class": "Which car or car type would you like a price for (hatchback, sedan, SUV, luxury or EV)?",
    "reservation_id": "Which reservation is this about? Please give the reservation ID (for example R-5001).",
    "pickup_date|return_date": "What are the new dates you would like?",
    "policy_topic": "Which policy would you like to know about - age, licence, cancellation, discounts, fuel, deposit or opening hours?",
}
MEM_LABEL = {"preferred_location": "preferred branch", "preferred_car_class": "preferred car type",
             "preferred_transmission": "preferred transmission", "payment_note": "payment note",
             "contact_time": "preferred contact time", "other": "note"}
_CLAIM = re.compile(r"\b(booked|reserved|confirmed|cancelled|canceled|has been (changed|updated|modified)|is now (booked|cancelled))\b", re.I)


class CrashForTest(SystemExit):
    pass


class ServiceMate:
    def __init__(self, customer_id: str, session_date: str, llm: LLM | None = None, conn=None):
        self.conn = conn or init_db()
        logger.register_names(customer_names(self.conn))
        self.cid = customer_id
        self.date = session_date
        self.llm = llm or LLM()
        self.aliases = location_names(self.conn)
        self.tools = Toolbox(self.conn, customer_id, session_date, self.aliases)
        self.nlu = NLU(self.llm, self.aliases)
        self.state, self.resumed, prev = ConversationState.load(customer_id, session_date)
        self.ltm = LongTermMemory(self.conn, customer_id, session_date)
        if prev is not None and (prev.summary or prev.history):
            # previous session on another date ended without end_session(): archive its summary
            self.ltm.add_session_summary(prev.summary or " ".join(m["content"][:80] for m in prev.history[-4:]))
        self.stm = ShortTermMemory(self.state, self.llm)
        self.turn_obs: list[dict] = []
        self.react_steps = 0
        logger.set_context(customer_id=customer_id, session_date=session_date)
        logger.log("session_start", resumed=self.resumed, config=CONFIG.as_dict())

    # ================================================================== lifecycle
    def start(self) -> str:
        cust = self.conn.execute("SELECT name FROM customers WHERE customer_id=?", (self.cid,)).fetchone()
        first = cust["name"].split()[0] if cust else "there"
        if self.resumed and self.state.pending_action:
            msg = (f"Welcome back {first}. We were interrupted before I finished: "
                   f"{self.state.pending_action['summary']}. Shall I go ahead? (yes/no)")
        elif self.resumed and self.state.status == "running_task" and self.state.task:
            msg = f"Welcome back {first}. Let me continue your earlier request."
            msg += " " + self._resume_task()
        elif self.ltm.facts() or self.ltm.episodes():
            msg = f"Hello {first}, welcome back to DriveEasy. How can I help you today?"
        else:
            msg = f"Hello {first}, I'm ServiceMate from DriveEasy Car Rentals. How can I help you?"
        self.stm.add("assistant", msg)
        self.state.save()
        return msg

    def end_session(self) -> None:
        """Close the session: keep a short summary in long-term memory, clear short-term."""
        text = self.state.summary
        if self.state.history:
            text = (text + " " if text else "") + " ".join(
                f"{m['role'][0].upper()}: {m['content'][:70]}" for m in self.state.history[-6:])
        if self.state.completed_actions:
            text = "Done: " + ", ".join(self.state.completed_actions) + ". " + text
        self.ltm.add_session_summary(text[:500])
        logger.log("session_end", turns=self.state.turn, completed=self.state.completed_actions)
        self.state.history, self.state.summary = [], ""
        if not self.state.pending_action:
            self.state.status, self.state.task, self.state.queue = "idle", {}, []
        self.state.save()

    # ================================================================== main turn
    def handle(self, text: str) -> str:
        self.state.turn += 1
        self.turn_obs = []
        logger.set_context(turn=self.state.turn)
        logger.log("turn_start", user=logger.redact(text), state=self.state.snapshot())
        self.stm.add("user", text)
        try:
            reply = self._handle(text)
        except LLMError:
            reply = ("Sorry, my language service is not responding right now, so I can't process that safely. "
                     "Nothing has been changed. Please try again in a minute.")
        except CrashForTest:
            raise
        except Exception as e:          # never crash in front of the customer
            logger.log("internal_error", error=f"{type(e).__name__}: {e}"[:300])
            self.state.status, self.state.task = "idle", {}
            reply = "Sorry, something went wrong on my side while handling that. Nothing has been changed. Could you rephrase?"
        self.stm.add("assistant", reply)
        self.state.last_question = reply if reply.rstrip().endswith("?") else ""
        self.state.save()
        logger.log("turn_end", reply=logger.redact(reply), state=self.state.snapshot(),
                   tools_ok=[o["tool"] for o in self.turn_obs if o["ok"]],
                   tools_failed=[o["tool"] for o in self.turn_obs if not o["ok"]])
        return reply

    def _handle(self, text: str) -> str:
        context = self._nlu_context()
        parsed = self.nlu.parse(text, self.date, context)
        logger.log("nlu_result", parsed=logger.redact(parsed))
        intents = [i["intent"] for i in parsed["intents"]]
        parts: list[str] = []

        # ---- 1. answers to a pending confirmation --------------------------------
        if self.state.pending_action:
            if intents and intents[0] == "confirm":
                parts.append(self._execute_pending())
                return self._continue_queue(parts)
            if intents and intents[0] == "deny":
                summ = self.state.pending_action["summary"]
                self.state.pending_action, self.state.status, self.state.task = {}, "idle", {}
                logger.log("confirmation", decision="deny")
                return f"Okay, I have not made that change ({summ}). Anything else I can help with?"
            # anything else: the change is NOT made; we move on to the new request
            logger.log("confirmation", decision="superseded")
            parts.append(f"(I have not done: {self.state.pending_action['summary']}.)")
            self.state.pending_action, self.state.status = {}, "idle"
        if self.state.pending_memory and intents and intents[0] in ("confirm", "deny"):
            return self._answer_memory_permission(intents[0] == "confirm")
        if intents and intents[0] in ("confirm", "deny"):
            return "Okay." if intents[0] == "deny" else "Sure - what would you like me to do?"

        # ---- 2. memory operations -------------------------------------------------
        mem_reply = self._memory_ops(parsed, text)
        if mem_reply:
            parts.append(mem_reply)

        # ---- 3. slot filling for a task that was waiting for details ------------------
        items = [i for i in parsed["intents"] if i["intent"] not in ("remember_preference", "forget_fact")]
        if self.state.status == "collecting" and self.state.task:
            items = self._merge_into_task(items)

        # ---- 4. scope check ------------------------------------------------------
        if parsed.get("out_of_scope") or any(i["intent"] == "out_of_scope" for i in items):
            items = [i for i in items if i["intent"] != "out_of_scope"]
            parts.append("Sorry, I can only help with DriveEasy car rentals - searching, booking, changing or "
                         "cancelling cars and our rental policies.")
            if not items:
                return " ".join(parts)
        if not items:
            return " ".join(parts) or "How can I help with your car rental?"

        self.state.queue = items[1:]
        return self._continue_queue(parts, first=items[0])

    def _continue_queue(self, parts: list[str], first: dict | None = None) -> str:
        item = first
        while True:
            if item is None:
                if not self.state.queue or self.state.pending_action:
                    break
                item = self.state.queue.pop(0)
            reply = self._route(item)
            parts.append(reply)
            item = None
            if self.state.status in ("collecting", "awaiting_confirmation"):
                break
        if self.state.queue and not self.state.pending_action and self.state.status != "collecting":
            pass
        elif self.state.queue and self.state.pending_action:
            parts.append("After that I'll continue with your other request.")
        return " ".join(p for p in parts if p)

    # ================================================================== routing
    def _route(self, item: dict) -> str:
        intent, slots = item["intent"], dict(item.get("slots", {}))
        item = dict(item)
        pattern = "no_agent" if intent in NO_AGENT else "workflow" if intent in WORKFLOW else "agent"
        logger.log("route", intent=intent, pattern=pattern)
        if (intent in ("book_car", "price_quote") and self.state.last_results.get("pickup_date")
                and slots.get("car_id") in self.state.last_results.get("cars", [])):
            # details the customer already gave for the search just shown (conversation state)
            for k in ("pickup_date", "return_date", "location"):
                if k not in slots and self.state.last_results.get(k):
                    slots[k] = self.state.last_results[k]
        slots, filled_note = self._fill_from_memory(intent, slots)
        item = {"intent": intent, "slots": slots, "rule_issues": item.get("rule_issues")}
        rule_issues = item.get("rule_issues") or []
        if rule_issues:
            for k in ("pickup_date", "return_date"):
                slots.pop(k, None)
            self.state.task, self.state.status = item, "collecting"
            logger.log("ask_missing", intent=intent, slot="valid_dates", reason="rule_issue")
            return "Sorry, " + "; ".join(rule_issues) + ". Which dates would you like instead?"
        missing = self.nlu.missing_slots({"intents": [item]})
        if missing:
            m = missing[0]["slot"]
            if m == "reservation_id":
                return self._ask_reservation(item)
            self.state.task, self.state.status = item, "collecting"
            logger.log("ask_missing", intent=intent, slot=m, all_missing=[x["slot"] for x in missing])
            q = QUESTIONS.get(m, f"Could you tell me the {m}?")
            if len(missing) > 1 and m.startswith("location") and missing[1]["slot"] == "pickup_date":
                q = q[:-1] + ", and for which dates (pickup and return)?"
            elif m == "pickup_date" and any(x["slot"] == "return_date" for x in missing):
                q = "For which dates would you like the car - pickup and return?"
            return (filled_note + " " if filled_note else "") + q
        self.state.task, self.state.status = item, "running_task"
        self.state.save()
        if intent in AGENT:
            out = self._react(item) if CONFIG.agent_mode == "react" else self._baseline(item)
        elif intent in WORKFLOW:
            out = self._workflow(item)
        else:
            out = self._no_agent(item)
        if self.state.status == "running_task":
            self.state.status, self.state.task = "idle", {}
        return (filled_note + " " if filled_note else "") + out

    # ---------------------------------------------------------------- no agent
    def _no_agent(self, item) -> str:
        intent, s = item["intent"], item["slots"]
        if intent == "greeting":
            return "Hello! I can search cars, give prices, and book, change or cancel your rentals. What do you need?"
        if intent == "unclear":
            from .nlu import RENTAL_WORDS
            last = next((m["content"] for m in reversed(self.state.history) if m["role"] == "user"), "")
            if last and not RENTAL_WORDS.search(last):
                return ("Sorry, I can only help with DriveEasy car rentals - searching, booking, changing or "
                        "cancelling cars and our rental policies.")
            return "Sorry, I didn't quite get that. Could you say what you'd like - for example search, book or cancel a car?"
        if intent == "recall_memory":
            return self.ltm.describe_all()
        if intent == "policy_question":
            r = self._tool("get_policy", {"topic": s["policy_topic"]})
            return r["data"]["text"] if r["ok"] else "I couldn't look up that policy just now, sorry."
        if intent == "list_bookings":
            r = self._tool("list_reservations", {})
            if not r["ok"]:
                return "I couldn't reach the booking system just now, so I can't list your bookings. Please try again shortly."
            rs = r["data"]["reservations"]
            self.state.last_results = {"reservations": [x["reservation_id"] for x in rs]}
            if not rs:
                return "You have no reservations with us."
            return "Your reservations: " + "; ".join(
                f"{x['reservation_id']} {x['model']} ({x['car_id']}) {x['pickup_date']} to {x['return_date']} ({x['status']})" for x in rs) + "."
        if intent == "booking_status":
            r = self._tool("get_reservation", {"reservation_id": s["reservation_id"]})
            if not r["ok"]:
                return self._error_text(r)
            x = r["data"]
            return f"{x['reservation_id']}: {x['car_id']}, {x['pickup_date']} to {x['return_date']}, INR {x['total']}, status {x['status']}."
        return "How can I help with your rental?"

    # ---------------------------------------------------------------- workflow
    def _workflow(self, item) -> str:
        s = item["slots"]
        if item["intent"] == "search_cars":
            args = {k: s[k] for k in ("location", "pickup_date", "return_date", "car_class", "transmission", "min_seats") if k in s}
            r = self._tool("search_cars", args)
            if not r["ok"]:
                return self._error_text(r)
            cars = r["data"]["available"]
            self.state.last_results = {"cars": [c["car_id"] for c in cars], "pickup_date": s["pickup_date"],
                                       "return_date": s["return_date"], "location": r["data"]["location"]}
            if not cars:
                return "Sorry, no cars match that at this branch for those dates. Would another branch, car type or date work?"
            n = min(4, len(cars))
            r["data"]["available"] = cars[:n]
            return self._llm_reply(f"Search results: {json.dumps(r['data'])}",
                                   f"List these {n} option(s) (car_id, model, daily rate in INR) and ask which one to book. "
                                   f"Say {n}, not another number.")
        # price_quote
        car_id = s.get("car_id")
        if not car_id:
            r = self._tool("search_cars", {"location": s.get("location") or "Bengaluru Airport", "pickup_date": s["pickup_date"],
                                           "return_date": s["return_date"], "car_class": s.get("car_class")})
            if not r["ok"] or not r["data"]["available"]:
                return self._error_text(r) if not r["ok"] else "No car of that type is free for those dates."
            car_id = r["data"]["available"][0]["car_id"]
        q = self._tool("get_quote", {"car_id": car_id, "pickup_date": s["pickup_date"], "return_date": s["return_date"]})
        if not q["ok"]:
            return self._error_text(q)
        d = q["data"]
        disc = f" after {', '.join(d['discounts'])} discount" if d["discounts"] else ""
        return f"{d['model']} ({d['car_id']}) for {d['days']} day(s) costs INR {d['total']}{disc}."

    # ---------------------------------------------------------------- ReAct
    def _react(self, item, resume_trace: list | None = None) -> str:
        trace = resume_trace if resume_trace is not None else []
        self.state.react_trace = trace
        tried: dict[str, int] = {}
        for t in trace:
            tried[t.get("key", "")] = tried.get(t.get("key", ""), 0) + 1
        steps = len(trace)
        while steps < CONFIG.react_max_steps:
            steps += 1
            seed = self._seed_step(item) if not trace else None
            if seed:
                # hybrid ReAct: the obvious first action is taken by code (run 1/2 showed the 3B planner
                # often fumbles it); the LLM plans every later step (recovery, alternatives)
                step = seed
                logger.log("react_seed", action=seed["action"])
            else:
                msgs = self._react_prompt(item, trace)
                try:
                    out = self.llm.chat(msgs, purpose="react", temperature=CONFIG.temp_react, max_tokens=250, json_mode=True)
                    step = extract_json(out.text)
                except LLMError:
                    raise
                except ValueError:
                    trace.append({"thought": "", "observation": "Your last output was not valid JSON. Output one JSON object.", "key": "badjson"})
                    logger.log("react_step", step=steps, bad_output=True)
                    continue
                if not isinstance(step, dict):
                    trace.append({"thought": "", "observation": "Output one JSON object.", "key": "badjson"})
                    continue
            thought = str(step.get("thought", ""))[:200]
            if "final" in step and not step.get("action"):
                logger.log("react_step", step=steps, thought=logger.redact(thought), final=True)
                self.state.react_trace = []
                return self._guard(str(step["final"]))
            action, args = step.get("action"), step.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            args = self._complete_args(action, args, item)
            key = json.dumps([action, args], sort_keys=True)
            if tried.get(key, 0) >= 1 and any(t.get("key") == key and not t.get("ok") for t in trace):
                obs = {"ok": False, "error": {"code": "repeated_call",
                                              "message": "You already made this exact call and it failed. Choose a different action or give a final answer."}}
                trace.append({"thought": thought, "action": action, "args": args, "observation": json.dumps(obs), "ok": False, "key": key})
                logger.log("react_step", step=steps, thought=logger.redact(thought), action=action, blocked_repeat=True)
                if sum(1 for t in trace if t.get("action") == "repeated_call" or "repeated_call" in t.get("observation", "")) >= 2:
                    break
                continue
            tried[key] = tried.get(key, 0) + 1
            res = self._tool(action, args, confirmed=False)
            trace.append({"thought": thought, "action": action, "args": args, "observation": json.dumps(res),
                          "ok": res["ok"], "key": key})
            logger.log("react_step", step=steps, thought=logger.redact(thought), action=action, ok=res["ok"])
            if action == "search_cars" and res["ok"]:
                d = res["data"]
                self.state.last_results = {"cars": [c["car_id"] for c in d["available"]], "pickup_date": d["pickup_date"],
                                           "return_date": d["return_date"], "location": d["location"]}
            self.state.react_trace = trace
            self.state.save()
            self.react_steps += 1
            if CONFIG.crash_after_step and self.react_steps >= CONFIG.crash_after_step:
                logger.log("crash_injected", step=steps)
                raise CrashForTest(f"simulated crash after step {steps}")
            if res["ok"] and isinstance(res["data"], dict) and res["data"].get("needs_confirmation"):
                self.state.pending_action = {"tool": action, "args": args, "summary": res["data"]["summary"]}
                self.state.status = "awaiting_confirmation"
                self.state.react_trace = []
                logger.log("confirmation", decision="asked", tool=action)
                return f"Please confirm: {res['data']['summary']}. Shall I go ahead? (yes/no)"
            code = (res.get("error") or {}).get("code", "")
            if not res["ok"] and action in WRITE_TOOLS and code.startswith("rule_"):
                # a business rule refused the change: replanning cannot fix it -> stop and say why
                logger.log("react_stop", reason="business_rule", code=code, steps=steps)
                self.state.react_trace = []
                return "Sorry, I can't do that: " + self._error_text(res) + " Nothing has been changed."
            if res["ok"] and isinstance(res["data"], dict) and res["data"].get("duplicate_request"):
                self.state.react_trace = []
                return self._already_done_text(action, res["data"])
        logger.log("react_stop", reason="max_steps_or_repeats", steps=steps)
        self.state.react_trace = []
        last_err = next((json.loads(t["observation"]) for t in reversed(trace) if not t.get("ok")
                         and t.get("observation", "").startswith("{") and "repeated_call" not in t["observation"]), None)
        if last_err:
            return "I couldn't complete that: " + self._error_text(last_err) + " Nothing has been changed."
        return "I couldn't complete that request in a reliable way, so nothing has been changed. Could you rephrase or give more details?"

    def _seed_step(self, item):
        s, intent = item["slots"], item["intent"]
        if intent == "book_car" and s.get("car_id") and s.get("pickup_date") and s.get("return_date"):
            return {"thought": "car and dates known: validate the booking (dry run)", "action": "create_reservation",
                    "args": {"car_id": s["car_id"], "pickup_date": s["pickup_date"], "return_date": s["return_date"]}}
        if intent == "book_car" and s.get("location") and s.get("pickup_date") and s.get("return_date"):
            return {"thought": "find matching cars", "action": "search_cars",
                    "args": {k: s[k] for k in ("location", "pickup_date", "return_date", "car_class", "transmission", "min_seats") if k in s}}
        if intent == "cancel_booking" and s.get("reservation_id"):
            return {"thought": "validate the cancellation (dry run)", "action": "cancel_reservation", "args": {"reservation_id": s["reservation_id"]}}
        if intent == "modify_booking" and s.get("reservation_id") and (s.get("pickup_date") or s.get("return_date")):
            return {"thought": "validate the change (dry run)", "action": "modify_reservation",
                    "args": {k: s[k] for k in ("reservation_id", "pickup_date", "return_date") if k in s}}
        return None

    def _complete_args(self, action, args, item):
        """Fill arguments the planner left out but the task state already knows (code, not LLM)."""
        s = item["slots"]
        # run 3 (T22): remove placeholders like 'any' BEFORE filling in, otherwise the filled value is lost
        args = {str(k).rstrip("?"): v for k, v in args.items()
                if not (isinstance(v, str) and v.strip().lower() in ("any", "default", "unknown", "none", "", "null", "n/a"))}
        if action in ("search_cars", "create_reservation", "get_quote", "modify_reservation"):
            for k in ("pickup_date", "return_date"):
                if not args.get(k) and s.get(k):
                    args[k] = s[k]
        if action == "search_cars" and not args.get("location"):
            loc = s.get("location")
            if not loc and s.get("car_id"):
                r = self.conn.execute("SELECT location_id FROM cars WHERE car_id=?", (str(s["car_id"]).upper(),)).fetchone()
                loc = r["location_id"] if r else None
            if loc:
                args["location"] = loc
        if action in ("cancel_reservation", "get_reservation", "modify_reservation") and not args.get("reservation_id") and s.get("reservation_id"):
            args["reservation_id"] = s["reservation_id"]
        return args

    def _react_prompt(self, item, trace) -> list[dict]:
        instr = (ROOT / "prompts" / "react_instructions.txt").read_text().strip().replace("{tools}", compact_tool_specs())
        chunks = [B.Chunk("system", "system", instr, order=0, pinned=True)]
        mem = self.ltm.retrieve(json.dumps(item["slots"]) + " " + item["intent"])
        for i, m in enumerate(mem):
            chunks.append(B.Chunk("memory", "system", f"Memory: {m['text']}", order=10 + i, rank=m["score"]))
        task = {"intent": item["intent"], "slots": item["slots"], "today": self.date}
        if self.state.last_results:
            task["shown_to_customer"] = self.state.last_results
        chunks.append(B.Chunk("task_state", "user", "Task: " + json.dumps(task), order=50, pinned=True))
        user_msgs = [m for m in self.state.history if m["role"] == "user"]
        if user_msgs:
            chunks.append(B.Chunk("user", "user", "Customer said: " + user_msgs[-1]["content"], order=51, pinned=True))
        for i, t in enumerate(trace):
            txt = f"Step {i+1}: thought={t.get('thought','')} action={t.get('action')} args={json.dumps(t.get('args', {}))}\nObservation: {t['observation']}"
            chunks.append(B.Chunk("observation", "user", txt, order=60 + i, rank=i))
        chunks.append(B.Chunk("task_state", "user", "Next step JSON:", order=99, pinned=True))
        msgs, rep = B.fit(chunks, purpose="react")
        self.last_budget = rep
        return msgs

    def _resume_task(self) -> str:
        item, trace = self.state.task, self.state.react_trace
        logger.log("resume", intent=item.get("intent"), steps_done=len(trace))
        if item.get("intent") in AGENT:
            return self._react(item, resume_trace=list(trace))
        return self._route(item)

    # ---------------------------------------------------------------- baseline (Task 3c)
    def _baseline(self, item) -> str:
        """Fixed workflow, no LLM planning, no adaptation: search -> first match -> dry-run write."""
        s, intent = item["slots"], item["intent"]
        logger.log("baseline_start", intent=intent)
        if intent == "book_car":
            car_id = s.get("car_id")
            if not car_id:
                r = self._tool("search_cars", {k: s[k] for k in ("location", "pickup_date", "return_date", "car_class", "transmission") if k in s})
                if not r["ok"]:
                    return self._error_text(r)
                if not r["data"]["available"]:
                    return "No matching car is available."
                car_id = r["data"]["available"][0]["car_id"]
            tool, args = "create_reservation", {"car_id": car_id, "pickup_date": s["pickup_date"], "return_date": s["return_date"]}
        elif intent == "cancel_booking":
            tool, args = "cancel_reservation", {"reservation_id": s["reservation_id"]}
        else:
            tool, args = "modify_reservation", {k: s[k] for k in ("reservation_id", "pickup_date", "return_date") if k in s}
        r = self._tool(tool, args, confirmed=False)
        if not r["ok"]:
            return "I couldn't do that: " + self._error_text(r)
        if r["data"].get("needs_confirmation"):
            self.state.pending_action = {"tool": tool, "args": args, "summary": r["data"]["summary"]}
            self.state.status = "awaiting_confirmation"
            logger.log("confirmation", decision="asked", tool=tool)
            return f"Please confirm: {r['data']['summary']}. Shall I go ahead? (yes/no)"
        return self._already_done_text(tool, r["data"])

    # ================================================================== confirmation gate
    def _execute_pending(self) -> str:
        pa = self.state.pending_action
        logger.log("confirmation", decision="confirm", tool=pa["tool"])
        res = self._tool(pa["tool"], pa["args"], confirmed=True)
        self.state.pending_action, self.state.status, self.state.task = {}, "idle", {}
        if not res["ok"]:
            # honest failure, never a fake success
            return f"Sorry, that did not go through: {self._error_text(res)} Nothing has been changed."
        d = res["data"]
        if d.get("duplicate_request"):
            return self._already_done_text(pa["tool"], d)
        if pa["tool"] == "create_reservation":
            self.state.completed_actions.append(f"booked {d['reservation_id']}")
            self.ltm.add_episode("booking", f"booked {d['model']} ({d['car_id']}) {d['reservation_id']} for {d['pickup_date']} to {d['return_date']}")
            return (f"Done - reservation {d['reservation_id']} is confirmed: {d['model']} from {d['pickup_date']} "
                    f"to {d['return_date']}, total INR {d['total']}.")
        if pa["tool"] == "cancel_reservation":
            self.state.completed_actions.append(f"cancelled {d['reservation_id']}")
            self.ltm.add_episode("cancellation", f"cancelled {d['reservation_id']} (fee INR {d['fee']})")
            fee = f" A cancellation fee of INR {d['fee']} applies." if d["fee"] else " No cancellation fee applies."
            return f"Done - reservation {d['reservation_id']} is cancelled.{fee}"
        self.state.completed_actions.append(f"changed {d['reservation_id']}")
        self.ltm.add_episode("change", f"changed {d['reservation_id']} to {d['pickup_date']} - {d['return_date']}")
        return f"Done - {d['reservation_id']} now runs from {d['pickup_date']} to {d['return_date']}, new total INR {d['total']}."

    # ================================================================== memory & privacy
    def _memory_ops(self, parsed, text) -> str:
        out = []
        explicit = re.search(r"\b(remember|save|note|keep in mind|yaad)\b", text, re.I) is not None
        forgot, nothing = [], False
        for m in parsed.get("memory", []):
            if m["op"] == "forget":
                removed = self.ltm.forget(m["key"], m["value"] or None, state=self.state)
                if sum(removed.values()):
                    forgot.append(MEM_LABEL.get(m["key"], "note"))
                else:
                    nothing = True
            elif m["op"] == "remember" and m["value"]:
                if explicit:
                    res = self.ltm.remember(m["key"], m["value"])
                    lab = MEM_LABEL.get(m["key"], "note")
                    out.append({"updated": f"I've updated your {lab}: {m['value']}.",
                                "inserted": f"I've saved your {lab}: {m['value']}.",
                                "unchanged": f"I already have your {lab} as {m['value']}."}[res])
                else:
                    self.state.pending_memory.append(m)
        if forgot:
            # one message; do not repeat the forgotten value - it would be stored again in the transcript
            out.insert(0, f"Done - I've forgotten your {' and '.join(dict.fromkeys(forgot))} everywhere I had stored it.")
        elif nothing:
            out.insert(0, "I didn't have that saved, so there is nothing to forget.")
        if self.state.pending_memory and not out and not self.state.pending_action:
            m = self.state.pending_memory[0]
            # ask permission; it is answered by the next yes/no
            other = [i for i in parsed["intents"] if i["intent"] not in ("remember_preference",)]
            if not other or all(i["intent"] in ("remember_preference", "greeting") for i in other):
                return f"Would you like me to save your {MEM_LABEL.get(m['key'], 'note')} ({m['value']}) for future bookings? (yes/no)"
        return " ".join(out)

    def _answer_memory_permission(self, yes: bool) -> str:
        items, self.state.pending_memory = self.state.pending_memory, []
        logger.log("memory_permission", granted=yes, n=len(items))
        if not yes:
            return "No problem - I won't save that."
        for m in items:
            self.ltm.remember(m["key"], m["value"])
        return "Saved. " + "; ".join(f"{MEM_LABEL.get(m['key'], 'note')}: {m['value']}" for m in items) + "."

    def _fill_from_memory(self, intent, slots):
        """Personalisation: use saved preferences for missing filters, and SAY so."""
        notes = []
        if intent in ("search_cars", "book_car"):
            if "location" not in slots and "car_id" not in slots:
                loc = self.ltm.get("preferred_location")
                if loc and self.aliases.get(loc.lower()):
                    slots["location"] = self.aliases[loc.lower()]
                    notes.append(f"your usual branch {loc}")
            for key, slot in (("preferred_car_class", "car_class"), ("preferred_transmission", "transmission")):
                if slot not in slots and "car_id" not in slots:
                    v = self.ltm.get(key)
                    if v:
                        slots[slot] = v.lower()
                        notes.append(f"{v} ({MEM_LABEL[key]})")
        note = ("Using " + " and ".join(notes) + ".") if notes else ""
        if note:
            logger.log("personalised", fields=len(notes))
        return slots, note

    # ================================================================== helpers
    def _merge_into_task(self, items):
        task = self.state.task
        new_task_intents = [i for i in items if i["intent"] in AGENT | WORKFLOW and i["intent"] != task["intent"]
                            and i["slots"] and ("location" in i["slots"] or "reservation_id" in i["slots"])]
        if new_task_intents:
            return items        # customer switched to a different task
        merged = dict(task["slots"])
        rest = []
        for i in items:
            if i["intent"] in AGENT | WORKFLOW | {"unclear", "greeting"} or not i["intent"]:
                merged.update(i["slots"])
            else:
                rest.append(i)
        logger.log("slot_merge", intent=task["intent"], slots=list(merged))
        issues = [x for i in items for x in (i.get("rule_issues") or [])]
        return [{"intent": task["intent"], "slots": merged, "rule_issues": issues}] + rest

    def _ask_reservation(self, item) -> str:
        r = self._tool("list_reservations", {"status": "active"})
        self.state.task, self.state.status = item, "collecting"
        if r["ok"] and r["data"]["reservations"]:
            rs = r["data"]["reservations"]
            if len(rs) == 1 and item["intent"] in ("cancel_booking", "modify_booking", "booking_status"):
                x = rs[0]
                item["slots"]["reservation_id"] = x["reservation_id"]
                self.state.status = "running_task"
                return f"You have one active booking ({x['reservation_id']}, {x['model']}, {x['pickup_date']} to {x['return_date']}). " + self._route(item)
            return "Which reservation? You have: " + "; ".join(
                f"{x['reservation_id']} ({x['model']}, {x['pickup_date']} to {x['return_date']})" for x in rs) + "."
        if r["ok"]:
            self.state.status, self.state.task = "idle", {}
            return "I can't find any active reservation on your account."
        return QUESTIONS["reservation_id"]

    def _tool(self, name, args, confirmed=False):
        res = self.tools.call(name, args, confirmed=confirmed)
        self.turn_obs.append({"tool": name, "ok": res["ok"], "data": res.get("data"), "confirmed": confirmed})
        if not res["ok"] and res["error"]["code"].startswith("rule_"):
            self.ltm.add_episode("refusal", f"{name} refused: {res['error']['message']}", importance=0.5)
        return res

    @staticmethod
    def _error_text(res) -> str:
        e = res.get("error", {})
        code, msg = e.get("code", ""), e.get("message", "")
        if code == "internal":
            return "something went wrong while processing that request on our side."
        if code in ("backend_down", "backend_timeout"):
            return "our booking system is not responding right now, so I could not check or change anything. Please try again in a few minutes."
        if code == "not_found":
            return msg[0].upper() + msg[1:] + "." if msg else "Not found."
        return (msg[0].upper() + msg[1:] + ".") if msg else "That request could not be completed."

    def _already_done_text(self, tool, d) -> str:
        if tool == "create_reservation":
            return f"That booking already exists ({d.get('reservation_id')}), so I haven't booked it again."
        if tool == "cancel_reservation":
            return f"{d.get('reservation_id')} is already cancelled; nothing more to do."
        return f"{d.get('reservation_id')} already has those dates; nothing changed."

    def _nlu_context(self) -> str:
        bits = []
        if self.state.last_question:
            bits.append(f"assistant asked: {self.state.last_question[:160]}")
        if self.state.task:
            bits.append(f"open task: {self.state.task['intent']} {json.dumps(self.state.task.get('slots', {}))}")
        if self.state.last_results.get("cars"):
            bits.append(f"cars shown: {', '.join(self.state.last_results['cars'][:6])} for "
                        f"{self.state.last_results.get('pickup_date')} to {self.state.last_results.get('return_date')}")
        return " | ".join(bits)

    def _llm_reply(self, facts: str, instruction: str) -> str:
        """Natural-language reply from tool facts, inside the token budget."""
        sysp = (ROOT / "prompts" / f"system_{CONFIG.system_prompt_version}.txt").read_text().strip()
        sysp = sysp.replace("{session_date}", self.date)
        chunks = [B.Chunk("system", "system", sysp, order=0, pinned=True)]
        for i, m in enumerate(self.ltm.retrieve(facts[:200])):
            chunks.append(B.Chunk("memory", "system", f"Memory: {m['text']}", order=10 + i, rank=m["score"]))
        if self.stm.strategy == "summary_window" and self.state.summary:
            chunks.append(B.Chunk("summary", "system", f"Earlier: {self.state.summary}", order=20))
        hist = self.state.history[:-1]
        for i, m in enumerate(hist):
            chunks.append(B.Chunk("history", m["role"], m["content"], order=30 + i, rank=i))
        chunks.append(B.Chunk("observation", "user", "TOOL RESULTS: " + facts, order=80, rank=100))
        chunks.append(B.Chunk("user", "user", "Customer: " + self.state.history[-1]["content"] + f"\nTask: {instruction}",
                              order=90, pinned=True))
        msgs, rep = B.fit(chunks, purpose="reply")
        self.last_budget = rep
        out = self.llm.chat(msgs, purpose="reply", temperature=CONFIG.temp_reply, max_tokens=CONFIG.reply_reserve)
        return self._guard(out.text.strip())

    def _guard(self, reply: str) -> str:
        """Never claim success that did not happen (applied to every LLM-written reply)."""
        if not _CLAIM.search(reply):
            return reply
        done = any(o["ok"] and o["confirmed"] for o in self.turn_obs)
        asking = reply.rstrip().endswith("?") or "please confirm" in reply.lower()
        mentions_existing = any(o["ok"] and o["tool"] in ("list_reservations", "get_reservation") for o in self.turn_obs)
        if done or asking or mentions_existing or "not " in reply.lower() or "already" in reply.lower():
            return reply
        logger.log("guard_block", reply=logger.redact(reply))
        return "I want to be accurate: nothing has been booked, changed or cancelled yet. Would you like me to go ahead with a booking request?"
