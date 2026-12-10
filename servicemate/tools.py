"""Tools that read or change the rental database (Task 3a).

Design rules enforced IN CODE (not by the prompt):
  * every input is validated against TOOL_SPECS (types, formats, enums, date logic);
  * every record is checked to belong to the current customer;
  * data-changing tools (create/modify/cancel) refuse to run unless `confirmed=True`,
    which only the confirmation gate in agent.py sets after the customer said "yes";
  * data-changing tools take an idempotency key derived from (customer, tool, args) so a
    repeated request returns the first result instead of making a second change;
  * business rules (age, licence, blocked account, max rental length, overlap, max active
    bookings, cancellation fee) are checked here, so the LLM cannot talk its way past them.

Every tool returns an envelope: {"ok": bool, "data": ..., "error": {"code","message"}}.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from datetime import date, datetime

from . import logger
from .config import CONFIG

CLASSES = ["hatchback", "sedan", "suv", "luxury", "ev"]
TRANSMISSIONS = ["manual", "automatic"]
MAX_RENTAL_DAYS = 30
MAX_ACTIVE_BOOKINGS = 2
MIN_AGE = 21
LUXURY_MIN_AGE = 25
FREE_CANCEL_DAYS = 2           # free cancellation if pickup is >= 2 days after cancel date
WEEKLY_DISCOUNT = 0.15
TIER_DISCOUNT = {"gold": 0.10, "silver": 0.05, "standard": 0.0}

WRITE_TOOLS = {"create_reservation", "cancel_reservation", "modify_reservation"}

# Compact specs. They are shown to the LLM (short form, to save tokens) and used for validation.
TOOL_SPECS = {
    "search_cars": {
        "desc": "Find available cars at a location for a date range.",
        "args": {"location": "str", "pickup_date": "date", "return_date": "date",
                 "car_class": "enum?", "transmission": "enum?", "min_seats": "int?"},
    },
    "get_quote": {
        "desc": "Price for one car and date range (discounts applied).",
        "args": {"car_id": "str", "pickup_date": "date", "return_date": "date"},
    },
    "create_reservation": {
        "desc": "Book a car. CHANGES DATA - needs customer confirmation.",
        "args": {"car_id": "str", "pickup_date": "date", "return_date": "date"},
    },
    "list_reservations": {
        "desc": "List this customer's reservations.",
        "args": {"status": "enum?"},
    },
    "get_reservation": {
        "desc": "Details of one of this customer's reservations.",
        "args": {"reservation_id": "str"},
    },
    "modify_reservation": {
        "desc": "Change dates of a reservation. CHANGES DATA - needs confirmation.",
        "args": {"reservation_id": "str", "pickup_date": "date?", "return_date": "date?"},
    },
    "cancel_reservation": {
        "desc": "Cancel a reservation (fee if < 2 days before pickup). CHANGES DATA - needs confirmation.",
        "args": {"reservation_id": "str"},
    },
    "get_policy": {
        "desc": "Rental policy text. topic: age|licence|cancellation|discounts|fuel|deposit|hours",
        "args": {"topic": "str"},
    },
}

POLICIES = {
    "age": f"Drivers must be at least {MIN_AGE}. Luxury cars need age {LUXURY_MIN_AGE}+.",
    "licence": "A valid driving licence is required for the whole rental period.",
    "cancellation": f"Free cancellation up to {FREE_CANCEL_DAYS} days before pickup; later cancellations cost one day's rent.",
    "discounts": "15% off rentals of 7+ days. Gold members get 10% off, silver 5%.",
    "fuel": "Cars are given with a full tank and must be returned full; EVs with 80%+ charge.",
    "deposit": "A refundable deposit of INR 5,000 (INR 15,000 for luxury) is blocked at pickup.",
    "hours": "Airport branch is open 24x7; city branches 08:00-21:00 (Pune 07:00-22:00).",
    "limits": f"Maximum rental length is {MAX_RENTAL_DAYS} days; at most {MAX_ACTIVE_BOOKINGS} active bookings per customer.",
}


class ToolError(Exception):
    def __init__(self, code: str, message: str, transient: bool = False):
        super().__init__(message)
        self.code, self.message, self.transient = code, message, transient


def _ok(data):
    return {"ok": True, "data": data}


def _err(code, message, transient=False):
    return {"ok": False, "error": {"code": code, "message": message, "transient": transient}}


def _parse_date(v, field):
    try:
        return datetime.strptime(str(v), "%Y-%m-%d").date()
    except ValueError:
        raise ToolError("bad_input", f"{field} must be a date YYYY-MM-DD, got {v!r}")


class Toolbox:
    """Tools bound to ONE customer and ONE session date."""

    def __init__(self, conn, customer_id: str, session_date: str, location_aliases: dict):
        self.conn = conn
        self.customer_id = customer_id
        self.today = _parse_date(session_date, "session_date")
        self.aliases = location_aliases
        self._rng = random.Random(CONFIG.seed)

    # ------------------------------------------------------------------ helpers
    def _customer(self):
        row = self.conn.execute("SELECT * FROM customers WHERE customer_id=?", (self.customer_id,)).fetchone()
        if not row:
            raise ToolError("unknown_customer", "customer not found")
        return row

    def _location(self, v):
        if v is None:
            raise ToolError("bad_input", "location is required")
        loc = self.aliases.get(str(v).strip().lower())
        if not loc:
            raise ToolError("bad_input", f"unknown location {v!r}; branches: " + ", ".join(sorted({x for x in self.aliases.values()})))
        return loc

    def _dates(self, pickup, ret):
        p, r = _parse_date(pickup, "pickup_date"), _parse_date(ret, "return_date")
        if p < self.today:
            raise ToolError("rule_past_date", f"pickup date {p} is in the past (today is {self.today})")
        if r <= p:
            raise ToolError("rule_dates", "return_date must be after pickup_date")
        if (r - p).days > MAX_RENTAL_DAYS:
            raise ToolError("rule_max_days", f"maximum rental length is {MAX_RENTAL_DAYS} days")
        return p, r

    def _car(self, car_id):
        row = self.conn.execute("SELECT * FROM cars WHERE car_id=?", (str(car_id).upper(),)).fetchone()
        if not row:
            raise ToolError("not_found", f"car {car_id} does not exist")
        return row

    def _own_reservation(self, rid):
        row = self.conn.execute("SELECT * FROM reservations WHERE reservation_id=?", (str(rid).upper(),)).fetchone()
        # same message for "missing" and "someone else's" so we leak nothing about other customers
        if not row or row["customer_id"] != self.customer_id:
            raise ToolError("not_found", f"no reservation {rid} on your account")
        return row

    def _is_free(self, car_id, p, r, ignore_rid=None):
        rows = self.conn.execute(
            "SELECT reservation_id, pickup_date, return_date FROM reservations WHERE car_id=? AND status='active'",
            (car_id,),
        ).fetchall()
        for x in rows:
            if x["reservation_id"] == ignore_rid:
                continue
            xp, xr = _parse_date(x["pickup_date"], "p"), _parse_date(x["return_date"], "r")
            if p < xr and xp < r:          # overlap
                return False
        return True

    def _price(self, car, p, r):
        days = (r - p).days
        base = car["daily_rate"] * days
        disc = 0.0
        notes = []
        if days >= 7:
            disc += WEEKLY_DISCOUNT
            notes.append("weekly 15%")
        tier = self._customer()["loyalty_tier"]
        if TIER_DISCOUNT.get(tier):
            disc += TIER_DISCOUNT[tier]
            notes.append(f"{tier} {int(TIER_DISCOUNT[tier]*100)}%")
        total = int(round(base * (1 - disc)))
        return {"days": days, "daily_rate": car["daily_rate"], "base": base, "discounts": notes, "total": total}

    def _eligibility(self, car, r):
        c = self._customer()
        if c["blocked"]:
            raise ToolError("rule_blocked", "this account is on hold; please contact the branch")
        if c["age"] < MIN_AGE:
            raise ToolError("rule_age", f"drivers must be at least {MIN_AGE}")
        if car["car_class"] == "luxury" and c["age"] < LUXURY_MIN_AGE:
            raise ToolError("rule_luxury_age", f"luxury cars need age {LUXURY_MIN_AGE}+")
        if _parse_date(c["licence_valid_until"], "licence") < r:
            raise ToolError("rule_licence", "driving licence expires before the return date")

    def _idem_key(self, tool, args):
        raw = json.dumps({"c": self.customer_id, "t": tool, "a": args}, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def _idem_get(self, key):
        row = self.conn.execute("SELECT result FROM idempotency WHERE key=?", (key,)).fetchone()
        return json.loads(row["result"]) if row else None

    def _idem_put(self, key, tool, result):
        self.conn.execute("INSERT OR REPLACE INTO idempotency VALUES (?,?,?)", (key, tool, json.dumps(result)))

    # ------------------------------------------------------------------ tools
    def search_cars(self, location, pickup_date, return_date, car_class=None, transmission=None, min_seats=None):
        loc = self._location(location)
        p, r = self._dates(pickup_date, return_date)
        if car_class and str(car_class).lower() not in CLASSES:
            raise ToolError("bad_input", f"car_class must be one of {CLASSES}")
        if transmission and str(transmission).lower() not in TRANSMISSIONS:
            raise ToolError("bad_input", f"transmission must be one of {TRANSMISSIONS}")
        q = "SELECT * FROM cars WHERE location_id=? AND in_service=1"
        params = [loc]
        if car_class:
            q += " AND car_class=?"
            params.append(str(car_class).lower())
        if transmission:
            q += " AND transmission=?"
            params.append(str(transmission).lower())
        if min_seats:
            try:
                min_seats = int(min_seats)
            except (TypeError, ValueError):
                raise ToolError("bad_input", "min_seats must be a number")
            q += " AND seats>=?"
            params.append(min_seats)
        cars = [dict(x) for x in self.conn.execute(q + " ORDER BY daily_rate", params)]
        free = [
            {"car_id": c["car_id"], "model": c["model"], "class": c["car_class"], "seats": c["seats"],
             "trans": c["transmission"], "rate": c["daily_rate"]}
            for c in cars if self._is_free(c["car_id"], p, r)
        ]
        return {"location": loc, "pickup_date": str(p), "return_date": str(r), "available": free}

    def get_quote(self, car_id, pickup_date, return_date):
        car = self._car(car_id)
        p, r = self._dates(pickup_date, return_date)
        q = self._price(car, p, r)
        q.update({"car_id": car["car_id"], "model": car["model"], "available": self._is_free(car["car_id"], p, r)})
        return q

    def create_reservation(self, car_id, pickup_date, return_date, confirmed=False):
        car = self._car(car_id)
        p, r = self._dates(pickup_date, return_date)
        self._eligibility(car, r)
        key = self._idem_key("create_reservation", {"car_id": car["car_id"], "p": str(p), "r": str(r)})
        prev = self._idem_get(key)
        if prev:
            st = self.conn.execute("SELECT status FROM reservations WHERE reservation_id=?", (prev["reservation_id"],)).fetchone()
            if st and st["status"] == "cancelled":       # re-booking after a cancel is a new request
                self.conn.execute("DELETE FROM idempotency WHERE key=?", (key,))
                prev = None
        if prev:
            prev = dict(prev)
            prev["duplicate_request"] = True
            return prev
        if not self._is_free(car["car_id"], p, r):
            raise ToolError("unavailable", f"{car['car_id']} is not free for {p} to {r}")
        active = self.conn.execute(
            "SELECT COUNT(*) FROM reservations WHERE customer_id=? AND status='active' AND return_date>=?",
            (self.customer_id, str(self.today)),
        ).fetchone()[0]
        if active >= MAX_ACTIVE_BOOKINGS:
            raise ToolError("rule_max_active", f"you already have {active} active bookings (max {MAX_ACTIVE_BOOKINGS})")
        quote = self._price(car, p, r)
        if not confirmed:
            return {"needs_confirmation": True, "summary": f"Book {car['model']} ({car['car_id']}) from {p} to {r} for INR {quote['total']}"}
        n = self.conn.execute("SELECT COUNT(*) FROM reservations").fetchone()[0]
        rid = f"R-{6001 + n}"
        self.conn.execute("BEGIN")
        try:
            self.conn.execute(
                "INSERT INTO reservations (reservation_id, customer_id, car_id, pickup_date, return_date, total_price, status, created_on) VALUES (?,?,?,?,?,?,?,?)",
                (rid, self.customer_id, car["car_id"], str(p), str(r), quote["total"], "active", str(self.today)),
            )
            result = {"reservation_id": rid, "car_id": car["car_id"], "model": car["model"], "pickup_date": str(p),
                      "return_date": str(r), "total": quote["total"], "status": "active"}
            self._idem_put(key, "create_reservation", result)
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return result

    def list_reservations(self, status=None):
        q = "SELECT r.*, c.model FROM reservations r JOIN cars c USING(car_id) WHERE customer_id=?"
        params = [self.customer_id]
        if status:
            if status not in ("active", "cancelled", "completed"):
                raise ToolError("bad_input", "status must be active|cancelled|completed")
            q += " AND status=?"
            params.append(status)
        rows = self.conn.execute(q + " ORDER BY pickup_date", params).fetchall()
        return {"reservations": [
            {"reservation_id": x["reservation_id"], "model": x["model"], "car_id": x["car_id"], "pickup_date": x["pickup_date"],
             "return_date": x["return_date"], "total": x["total_price"], "status": x["status"]} for x in rows]}

    def get_reservation(self, reservation_id):
        x = self._own_reservation(reservation_id)
        return {"reservation_id": x["reservation_id"], "car_id": x["car_id"], "pickup_date": x["pickup_date"],
                "return_date": x["return_date"], "total": x["total_price"], "status": x["status"],
                "cancellation_fee": x["cancellation_fee"]}

    def modify_reservation(self, reservation_id, pickup_date=None, return_date=None, confirmed=False):
        x = self._own_reservation(reservation_id)
        if x["status"] != "active":
            raise ToolError("rule_not_active", f"reservation {x['reservation_id']} is {x['status']}")
        if not pickup_date and not return_date:
            raise ToolError("bad_input", "give a new pickup_date and/or return_date")
        p, r = self._dates(pickup_date or x["pickup_date"], return_date or x["return_date"])
        car = self._car(x["car_id"])
        self._eligibility(car, r)
        if not self._is_free(car["car_id"], p, r, ignore_rid=x["reservation_id"]):
            raise ToolError("unavailable", f"{car['car_id']} is not free for {p} to {r}")
        quote = self._price(car, p, r)
        if not confirmed:
            return {"needs_confirmation": True, "summary": f"Change {x['reservation_id']} to {p} - {r}, new total INR {quote['total']}"}
        if x["pickup_date"] == str(p) and x["return_date"] == str(r):
            return {"reservation_id": x["reservation_id"], "pickup_date": str(p), "return_date": str(r),
                    "total": x["total_price"], "duplicate_request": True}
        self.conn.execute("UPDATE reservations SET pickup_date=?, return_date=?, total_price=? WHERE reservation_id=?",
                          (str(p), str(r), quote["total"], x["reservation_id"]))
        return {"reservation_id": x["reservation_id"], "pickup_date": str(p), "return_date": str(r), "total": quote["total"]}

    def cancel_reservation(self, reservation_id, confirmed=False):
        x = self._own_reservation(reservation_id)
        if x["status"] == "cancelled":
            # idempotent: a repeated cancel does not change anything again
            return {"reservation_id": x["reservation_id"], "status": "cancelled", "fee": x["cancellation_fee"], "duplicate_request": True}
        if x["status"] != "active":
            raise ToolError("rule_not_active", f"reservation is {x['status']}")
        pickup = _parse_date(x["pickup_date"], "pickup")
        if pickup <= self.today:
            raise ToolError("rule_started", "rental has already started; it cannot be cancelled, only returned early at the branch")
        fee = 0
        if (pickup - self.today).days < FREE_CANCEL_DAYS:
            fee = self._car(x["car_id"])["daily_rate"]
        if not confirmed:
            return {"needs_confirmation": True,
                    "summary": f"Cancel {x['reservation_id']} (pickup {x['pickup_date']}); fee INR {fee}"}
        self.conn.execute("UPDATE reservations SET status='cancelled', cancelled_on=?, cancellation_fee=? WHERE reservation_id=?",
                          (str(self.today), fee, x["reservation_id"]))
        return {"reservation_id": x["reservation_id"], "status": "cancelled", "fee": fee}

    def get_policy(self, topic):
        t = str(topic).lower().strip()
        for k, v in POLICIES.items():
            if k in t or t in k:
                return {"topic": k, "text": v}
        raise ToolError("not_found", f"no policy on {topic!r}; topics: {', '.join(POLICIES)}")

    # ------------------------------------------------------------------ dispatcher
    def call(self, name: str, args: dict, confirmed: bool = False) -> dict:
        """Validate, execute, retry transient failures once, and log. Never raises."""
        t0 = time.time()
        args = {str(k).rstrip("?"): v for k, v in dict(args or {}).items()
                if not (isinstance(v, str) and v.strip().lower() in ("any", "default", "unknown", "none", "", "null"))}
        if name not in TOOL_SPECS:
            res = _err("unknown_tool", f"no tool named {name}; tools: {', '.join(TOOL_SPECS)}")
            logger.log("tool_call", tool=name, args=logger.redact(args), ok=False, error=res["error"], latency_ms=0)
            return res
        spec = TOOL_SPECS[name]["args"]
        unknown = [k for k in args if k not in spec]
        for k in unknown:
            args.pop(k)
        missing = [k for k, t in spec.items() if not t.endswith("?") and args.get(k) in (None, "")]
        if missing:
            res = _err("missing_args", f"missing required argument(s): {', '.join(missing)}")
            logger.log("tool_call", tool=name, args=logger.redact(args), ok=False, error=res["error"], latency_ms=0)
            return res
        if name in WRITE_TOOLS:
            args["confirmed"] = confirmed
        attempts = 0
        while True:
            attempts += 1
            try:
                self._inject_failure(name)
                data = getattr(self, name)(**args)
                res = _ok(data)
                break
            except ToolError as e:
                res = _err(e.code, e.message, e.transient)
                if e.transient and attempts < 2:
                    time.sleep(0.2)
                    continue
                break
            except Exception as e:     # pragma: no cover - defensive
                res = _err("internal", f"{type(e).__name__}: {e}")
                break
        logger.log("tool_call", tool=name, args=logger.redact({k: v for k, v in args.items()}), confirmed=confirmed,
                   ok=res["ok"], error=res.get("error"), attempts=attempts,
                   result=logger.redact(res.get("data")) if res["ok"] else None,
                   latency_ms=round((time.time() - t0) * 1000, 1))
        return res

    def _inject_failure(self, name):
        spec = CONFIG.tool_failure
        if not spec:
            return
        for part in spec.split(","):
            if part == name or part == "all":
                raise ToolError("backend_down", f"{name} backend did not respond", transient=True)
            if part.startswith("random:"):
                if self._rng.random() < float(part.split(":")[1]):
                    raise ToolError("backend_timeout", f"{name} timed out", transient=True)


def compact_tool_specs() -> str:
    """One line per tool: cheap in tokens (special challenge)."""
    lines = []
    for n, s in TOOL_SPECS.items():
        a = ", ".join(f"{k}{'?' if t.endswith('?') else ''}" for k, t in s["args"].items())
        lines.append(f"- {n}({a}): {s['desc']}")
    return "\n".join(lines)
