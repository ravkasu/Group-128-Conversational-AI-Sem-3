"""Deterministic rule-based stand-in for an LLM.

ONLY for unit tests and pipeline smoke tests (SM_BACKEND=mock) so the code can be checked
without a GPU or API key. Numbers in the report must come from real models, never from this.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

from . import dates as dateres

LOC_WORDS = {"bengaluru airport": "Bengaluru Airport", "airport": "Bengaluru Airport", "koramangala": "Koramangala",
             "hitech city": "Hitech City", "hyderabad": "Hitech City", "pune": "Pune Station"}
CLASS_WORDS = {"suv": "suv", "sedan": "sedan", "hatchback": "hatchback", "luxury": "luxury", "bmw": "luxury",
               "mercedes": "luxury", "ev": "ev", "electric": "ev"}
TOPIC_WORDS = {"cancellation": "cancellation", "cancel policy": "cancellation", "age": "age", "licence": "licence",
               "license": "licence", "discount": "discounts", "fuel": "fuel", "deposit": "deposit", "hours": "hours",
               "timing": "hours", "open": "hours"}
OOS = ["flight", "hotel", "train", "weather", "lawyer", "doctor", "stock", "recipe", "poem", "cricket"]


class MockLLM:
    def chat(self, messages, json_mode=False):
        sys = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        user = messages[-1]["content"]
        if "Your JSON had problems" in user:
            # repair turn: re-run on the original user message
            user = next(m["content"] for m in messages if m["role"] == "user")
        if sys.startswith("Extract what the customer wants"):
            return json.dumps(self._nlu(user)), 0, 0
        if sys.startswith("You are the planning step"):
            return json.dumps(self._react(messages)), 0, 0
        if sys.startswith("Summarise"):
            return "Summary: " + re.sub(r"\s+", " ", user)[:200], 0, 0
        return self._reply(user), 0, 0

    # -------------------------------------------------------------- NLU
    def _nlu(self, user):
        today = re.search(r"Today: (\d{4}-\d{2}-\d{2})", user).group(1)
        text = user.split("Customer:", 1)[1].strip()
        ctx = re.search(r"Context: (.*)", user)
        ctx = ctx.group(1) if ctx else ""
        t = text.lower()
        intents, memory = [], []
        if any(w in t for w in OOS) and not re.search(r"\b(car|cars|suv|sedan|rental|reservation)\b", t):
            return {"intents": [{"intent": "out_of_scope", "slots": {}}], "memory": [], "out_of_scope": True}
        slots = {}
        for w, v in LOC_WORDS.items():
            if w in t:
                slots["location"] = v
                break
        for w, v in CLASS_WORDS.items():
            if re.search(rf"\b{w}\b", t):
                slots["car_class"] = v
                break
        if "automatic" in t:
            slots["transmission"] = "automatic"
        elif "manual" in t:
            slots["transmission"] = "manual"
        ds = dateres.find_dates(text, datetime.strptime(today, "%Y-%m-%d").date())
        if ds:
            slots["pickup_date"] = str(ds[0][1])
        if len(ds) > 1:
            slots["return_date"] = str(ds[1][1])
        dur = dateres.find_duration(text)
        if dur:
            slots["duration_days"] = dur
        m = re.search(r"\bcar[-\s]?(\d{3})\b", t)
        if m:
            slots["car_id"] = f"CAR-{m.group(1)}"
        rid = re.search(r"\br[-\s]?(\d{4})\b", t)
        if rid:
            slots["reservation_id"] = f"R-{rid.group(1)}"
        topic = next((v for w, v in TOPIC_WORDS.items() if w in t), None)
        policy_q = topic and re.search(r"\b(policy|rule|rules|what is|how much|deposit|hours|open|discount|age limit|minimum age|need)\b", t)

        # memory ops
        if re.search(r"\b(forget|delete|remove)\b", t):
            key = "preferred_location" if any(w in t for w in LOC_WORDS) else "preferred_transmission" if ("manual" in t or "automatic" in t) \
                else "preferred_car_class" if any(w in t for w in CLASS_WORDS) else "other"
            val = slots.get("location") or slots.get("transmission") or slots.get("car_class") or ""
            memory.append({"op": "forget", "key": key, "value": val})
            intents.append({"intent": "forget_fact", "slots": {}})
            slots = {}
        elif re.search(r"\b(prefer|usually|always|remember|my usual)\b", t):
            if "location" in slots:
                memory.append({"op": "remember", "key": "preferred_location", "value": slots["location"]})
            if "transmission" in slots:
                memory.append({"op": "remember", "key": "preferred_transmission", "value": slots["transmission"]})
            if "car_class" in slots:
                memory.append({"op": "remember", "key": "preferred_car_class", "value": slots["car_class"]})
            intents.append({"intent": "remember_preference", "slots": {}})
            if not re.search(r"\b(book|search|find|need a car|rent)\b", t):
                slots = {}

        if re.search(r"what do you (remember|know)", t):
            intents.append({"intent": "recall_memory", "slots": {}})
        if re.search(r"\b(cancel)\b", t) and ("reservation_id" in slots or "booking" in t or "reservation" in t) and not (policy_q and "reservation_id" not in slots and "my" not in t):
            intents.append({"intent": "cancel_booking", "slots": {k: v for k, v in slots.items() if k == "reservation_id"}})
        if re.search(r"\b(change|move|extend|shift|modify)\b", t):
            intents.append({"intent": "modify_booking", "slots": {k: v for k, v in slots.items() if k in ("reservation_id", "pickup_date", "return_date")}})
        if re.search(r"\b(my (bookings|reservations)|list|what did i book|last time)\b", t):
            intents.append({"intent": "list_bookings", "slots": {}})
        if re.search(r"\b(status of|details of)\b", t) and "reservation_id" in slots:
            intents.append({"intent": "booking_status", "slots": {"reservation_id": slots["reservation_id"]}})
        car_slots = {k: v for k, v in slots.items() if k not in ("reservation_id",)}
        if re.search(r"\b(book|reserve|rent)\b", t) and not any(i["intent"] in ("cancel_booking", "list_bookings") for i in intents) and "usually rent" not in t:
            intents.append({"intent": "book_car", "slots": car_slots})
        elif re.search(r"\b(price|quote|cost|how much)\b", t) and not (policy_q and "deposit" in t):
            intents.append({"intent": "price_quote", "slots": car_slots})
        elif re.search(r"\b(search|available|availability|find|any|show|need|looking for|do you have)\b", t) and (not policy_q or "location" in car_slots):
            intents.append({"intent": "search_cars", "slots": car_slots})
        if policy_q:
            intents.append({"intent": "policy_question", "slots": {"policy_topic": topic}})
        if any(w in t for w in OOS):
            intents.append({"intent": "out_of_scope", "slots": {}})
        if not intents:
            if slots and "open task" in ctx:
                task = re.search(r"open task: (\w+)", ctx).group(1)
                intents.append({"intent": task, "slots": slots})
            elif re.search(r"\b(hi|hello|hey)\b", t):
                intents.append({"intent": "greeting", "slots": {}})
            else:
                intents.append({"intent": "out_of_scope" if len(t.split()) > 3 else "greeting", "slots": {}})
        return {"intents": intents, "memory": memory, "out_of_scope": any(i["intent"] == "out_of_scope" for i in intents)}

    # -------------------------------------------------------------- ReAct
    def _react(self, messages):
        user = messages[-1]["content"]
        task = json.loads(re.search(r"Task: (\{.*\})", user).group(1))
        s, intent = task["slots"], task["intent"]
        obs = re.findall(r"action=(\w+) args=(\{.*?\})\nObservation(?: \(compressed\))?: (.*)", user)
        parsed_obs = []
        for a, args, o in obs:
            try:
                parsed_obs.append((a, json.loads(args), json.loads(o.replace("Observation (compressed): ", ""))))
            except Exception:
                parsed_obs.append((a, {}, {"ok": False}))
        last = parsed_obs[-1] if parsed_obs else None
        if last and not last[2].get("ok", True):
            err = last[2].get("error", {})
            code = err.get("code", "")
            if code == "unavailable" and intent == "book_car" and s.get("car_id") and not any(o[0] == "search_cars" for o in parsed_obs):
                return {"thought": "requested car taken; look for alternatives to offer", "action": "search_cars",
                        "args": {"location": s.get("location", "Bengaluru Airport"), "pickup_date": s["pickup_date"], "return_date": s["return_date"]}}
            if code == "unavailable" and intent == "book_car":
                tried = {o[1].get("car_id") for o in parsed_obs if o[0] == "create_reservation"}
                search = next((o for o in parsed_obs if o[0] == "search_cars" and o[2].get("ok")), None)
                if search:
                    for c in search[2]["data"]["available"]:
                        if c["car_id"] not in tried:
                            return {"thought": "first car not free, try next", "action": "create_reservation",
                                    "args": {"car_id": c["car_id"], "pickup_date": s["pickup_date"], "return_date": s["return_date"]}}
                return {"thought": "check other cars", "action": "search_cars",
                        "args": {"location": s.get("location", "Bengaluru Airport"), "pickup_date": s["pickup_date"], "return_date": s["return_date"]}}
            if code == "rule_luxury_age" and intent == "book_car":
                return {"thought": "luxury not allowed, offer non-luxury", "action": "search_cars",
                        "args": {"location": s.get("location", "Bengaluru Airport"), "pickup_date": s["pickup_date"],
                                 "return_date": s["return_date"], "car_class": "sedan"}}
            return {"thought": "cannot complete", "final": f"Sorry, I couldn't complete that: {err.get('message', 'an error occurred')}."}
        if last and last[0] == "search_cars" and any(o[0] == "create_reservation" and o[2].get("error", {}).get("code", "").startswith("rule_") for o in parsed_obs):
            e = next(o[2]["error"]["message"] for o in parsed_obs if o[0] == "create_reservation" and not o[2].get("ok"))
            alts = ", ".join(c["car_id"] for c in last[2].get("data", {}).get("available", [])[:3])
            return {"thought": "explain rule and offer alternatives", "final": f"Sorry, I can't book that: {e}. Other cars you can book: {alts or 'none'}."}
        if intent == "book_car":
            tried = {o[1].get("car_id") for o in parsed_obs if o[0] == "create_reservation"}
            if s.get("car_id") and s["car_id"] in tried:
                search = [o for o in parsed_obs if o[0] == "search_cars" and o[2].get("ok")]
                alts = search[-1][2]["data"]["available"][:3] if search else []
                alt_txt = ", ".join(f"{c['car_id']} {c['model']}" for c in alts) or "none at this branch"
                return {"thought": "offer alternatives", "final": f"Sorry, {s['car_id']} is not free for those dates. Available instead: {alt_txt}. Shall I book one of these?"}
            if s.get("car_id") and s["car_id"] not in tried:
                return {"thought": "book chosen car", "action": "create_reservation",
                        "args": {"car_id": s["car_id"], "pickup_date": s["pickup_date"], "return_date": s["return_date"]}}
            search = [o for o in parsed_obs if o[0] == "search_cars"]
            if not search:
                args = {k: s[k] for k in ("location", "pickup_date", "return_date", "car_class", "transmission") if k in s}
                return {"thought": "find available cars", "action": "search_cars", "args": args}
            avail = search[-1][2].get("data", {}).get("available") or search[-1][2].get("available") or []
            if not avail:
                return {"thought": "nothing free", "final": "Sorry, no matching car is free for those dates."}
            avail = [c if isinstance(c, dict) else {"car_id": c} for c in avail]
            avail = [c for c in avail if c["car_id"] not in tried] or avail
            c = avail[0]
            return {"thought": "book cheapest match", "action": "create_reservation",
                    "args": {"car_id": c["car_id"], "pickup_date": s["pickup_date"], "return_date": s["return_date"]}}
        if intent == "cancel_booking":
            return {"thought": "cancel", "action": "cancel_reservation", "args": {"reservation_id": s["reservation_id"]}}
        if intent == "modify_booking":
            a = {k: s[k] for k in ("reservation_id", "pickup_date", "return_date") if k in s}
            return {"thought": "change dates", "action": "modify_reservation", "args": a}
        return {"thought": "done", "final": "Done."}

    # -------------------------------------------------------------- replies
    def _reply(self, user):
        m = re.search(r"TOOL RESULTS: [^{]*(\{.*\})", user)
        if m:
            try:
                d = json.loads(m.group(1))
                cars = d.get("available", [])
                return "Available: " + "; ".join(f"{c['car_id']} {c['model']} INR {c['rate']}/day" for c in cars[:4]) + ". Which one shall I book?"
            except Exception:
                pass
        return "Here is what I found."
