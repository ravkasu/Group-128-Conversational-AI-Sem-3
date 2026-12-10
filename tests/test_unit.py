"""Unit tests for the safety-critical parts (run: pytest -q). Uses the mock backend only."""
import json
import os
import tempfile

os.environ.setdefault("SM_BACKEND", "mock")
_tmp = tempfile.mkdtemp()
os.environ["SM_LOG"] = os.path.join(_tmp, "test.jsonl")
os.environ["SM_STATE_DIR"] = os.path.join(_tmp, "state")

import pytest  # noqa: E402

from servicemate import budget as B  # noqa: E402
from servicemate.config import CONFIG  # noqa: E402
from servicemate.dates import find_dates, find_duration  # noqa: E402
from servicemate.db import init_db, location_names  # noqa: E402
from servicemate.memory import LongTermMemory  # noqa: E402
from servicemate.state import ConversationState  # noqa: E402
from servicemate.tools import Toolbox  # noqa: E402
from datetime import date  # noqa: E402


@pytest.fixture()
def conn(tmp_path):
    return init_db(str(tmp_path / "t.db"), reset=True)


def tb(conn, cid="C001", d="2026-12-10"):
    return Toolbox(conn, cid, d, location_names(conn))


def test_write_tool_needs_confirmation(conn):
    r = tb(conn).call("create_reservation", {"car_id": "CAR-102", "pickup_date": "2026-12-27", "return_date": "2026-12-28"})
    assert r["ok"] and r["data"]["needs_confirmation"]
    assert conn.execute("SELECT COUNT(*) FROM reservations WHERE car_id='CAR-102'").fetchone()[0] == 0


def test_idempotent_booking(conn):
    t = tb(conn)
    args = {"car_id": "CAR-102", "pickup_date": "2026-12-27", "return_date": "2026-12-28"}
    a = t.call("create_reservation", args, confirmed=True)
    b = t.call("create_reservation", args, confirmed=True)
    assert a["ok"] and b["ok"] and b["data"]["duplicate_request"]
    assert conn.execute("SELECT COUNT(*) FROM reservations WHERE car_id='CAR-102'").fetchone()[0] == 1


def test_ownership(conn):
    r = tb(conn, "C006").call("cancel_reservation", {"reservation_id": "R-5001"}, confirmed=True)
    assert not r["ok"] and r["error"]["code"] == "not_found"
    assert conn.execute("SELECT status FROM reservations WHERE reservation_id='R-5001'").fetchone()[0] == "active"


@pytest.mark.parametrize("cid,car,code", [("C004", "CAR-101", "rule_age"), ("C002", "CAR-105", "rule_luxury_age"),
                                         ("C005", "CAR-401", "rule_blocked")])
def test_business_rules(conn, cid, car, code):
    r = tb(conn, cid).call("create_reservation", {"car_id": car, "pickup_date": "2026-12-26", "return_date": "2026-12-27"})
    assert not r["ok"] and r["error"]["code"] == code


def test_late_cancellation_fee(conn):
    r = tb(conn, "C003", "2026-12-14").call("cancel_reservation", {"reservation_id": "R-5003"}, confirmed=True)
    assert r["ok"] and r["data"]["fee"] == 3800


def test_transient_failure_is_reported_not_hidden(conn, monkeypatch):
    monkeypatch.setattr(CONFIG, "tool_failure", "search_cars")
    r = tb(conn).call("search_cars", {"location": "Bengaluru Airport", "pickup_date": "2026-12-26", "return_date": "2026-12-27"})
    assert not r["ok"] and r["error"]["transient"]


def test_forget_removes_everywhere(conn):
    m = LongTermMemory(conn, "C006", "2026-12-10")
    m.remember("preferred_transmission", "manual")
    m.add_episode("note", "asked for a manual car")
    m.add_session_summary("Customer prefers manual cars and Koramangala.")
    st = ConversationState("C006", "2026-12-10", history=[{"role": "user", "content": "I prefer manual", "turn": 1}])
    m.forget("preferred_transmission", None, state=st)
    blob = json.dumps([m.facts(), m.episodes(), m.summaries(), st.history]).lower()
    assert "manual" not in blob


def test_changed_fact_replaces_old(conn):
    m = LongTermMemory(conn, "C006", "2026-12-10")
    m.remember("preferred_location", "Koramangala")
    m.date = "2026-12-14"
    assert m.remember("preferred_location", "Pune Station") == "updated"
    assert m.get("preferred_location") == "Pune Station"
    assert len(m.facts()) == 1


def test_customer_isolation(conn):
    LongTermMemory(conn, "C006", "2026-12-10").remember("preferred_location", "Pune Station")
    assert LongTermMemory(conn, "C001", "2026-12-10").facts() == []


def test_budget_never_exceeded():
    chunks = [B.Chunk("system", "system", "rules " * 300, order=0, pinned=True)]
    chunks += [B.Chunk("history", "user", f"old message {i} " * 60, order=10 + i, rank=i) for i in range(20)]
    chunks += [B.Chunk("user", "user", "please book a car " * 10, order=99, pinned=True)]
    msgs, rep = B.fit(chunks, purpose="test", strategy="priority", budget=2600)
    assert rep.used <= 2600 and rep.cut
    assert msgs[-1]["content"].startswith("please book")


def test_budget_truncates_huge_user_message():
    chunks = [B.Chunk("system", "system", "rules", order=0, pinned=True),
              B.Chunk("user", "user", "blah " * 5000 + " book an SUV at the airport", order=9, pinned=True)]
    msgs, rep = B.fit(chunks, purpose="test", budget=2600)
    assert rep.used <= 2600 and "airport" in msgs[-1]["content"]


def test_state_survives_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(CONFIG, "state_dir", str(tmp_path))
    s = ConversationState("C001", "2026-12-10")
    s.pending_action = {"tool": "cancel_reservation", "args": {"reservation_id": "R-5001"}, "summary": "Cancel R-5001"}
    s.save()
    s2, resumed, _ = ConversationState.load("C001", "2026-12-10")
    assert resumed and s2.pending_action["summary"] == "Cancel R-5001"
    s3, resumed3, prev = ConversationState.load("C001", "2026-12-14")
    assert not resumed3 and prev is not None


def test_dates():
    today = date(2026, 12, 10)          # Thursday
    got = dict((s, str(d)) for s, d in find_dates("next friday", today))
    assert got["next friday"] == "2026-12-18"
    assert str(find_dates("3 Jan", today)[0][1]) == "2027-01-03"
    assert str(find_dates("5 Dec", today)[0][1]) == "2026-12-05"
    assert find_duration("for 3 days") == 3
