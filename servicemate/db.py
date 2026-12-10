"""SQLite database for the car-rental desk, seeded with synthetic data only.

Tables
  customers      - synthetic customers (no real personal data)
  locations      - branches
  cars           - fleet, one row per physical car
  reservations   - bookings (status: active | cancelled | completed)
  idempotency    - request keys of data-changing tool calls (prevents duplicate changes)
  memory_facts   - long-term semantic memory (one row per fact key, versioned)
  episodes       - long-term episodic memory (important past events)
  session_summaries - short summaries of finished sessions
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .config import CONFIG

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    age INTEGER NOT NULL,
    licence_valid_until TEXT NOT NULL,
    home_city TEXT,
    loyalty_tier TEXT DEFAULT 'standard',
    blocked INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS locations (
    location_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    open_hours TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cars (
    car_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    car_class TEXT NOT NULL,          -- hatchback | sedan | suv | luxury | ev
    seats INTEGER NOT NULL,
    transmission TEXT NOT NULL,       -- manual | automatic
    fuel TEXT NOT NULL,
    daily_rate INTEGER NOT NULL,      -- INR
    location_id TEXT NOT NULL REFERENCES locations(location_id),
    in_service INTEGER DEFAULT 1
);
CREATE TABLE IF NOT EXISTS reservations (
    reservation_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    car_id TEXT NOT NULL REFERENCES cars(car_id),
    pickup_date TEXT NOT NULL,
    return_date TEXT NOT NULL,
    total_price INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    created_on TEXT NOT NULL,
    cancelled_on TEXT,
    cancellation_fee INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS idempotency (
    key TEXT PRIMARY KEY,
    tool TEXT NOT NULL,
    result TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    category TEXT NOT NULL,           -- preference | profile | note
    importance REAL NOT NULL DEFAULT 0.5,
    created_on TEXT NOT NULL,
    updated_on TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    superseded_value TEXT
);
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL,
    event_date TEXT NOT NULL,
    kind TEXT NOT NULL,               -- booking | cancellation | complaint | refusal | note
    text TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5
);
CREATE TABLE IF NOT EXISTS session_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL,
    session_date TEXT NOT NULL,
    summary TEXT NOT NULL
);
"""

LOCATIONS = [
    ("BLR-AIR", "Bengaluru Airport", "Bengaluru", "00:00-23:59"),
    ("BLR-KOR", "Koramangala", "Bengaluru", "08:00-21:00"),
    ("HYD-HTC", "Hitech City", "Hyderabad", "08:00-21:00"),
    ("PUN-STN", "Pune Station", "Pune", "07:00-22:00"),
]

CARS = [
    # car_id, model, class, seats, transmission, fuel, rate, location
    ("CAR-101", "Maruti Swift", "hatchback", 5, "manual", "petrol", 1800, "BLR-AIR"),
    ("CAR-102", "Hyundai i20", "hatchback", 5, "automatic", "petrol", 2100, "BLR-AIR"),
    ("CAR-103", "Honda City", "sedan", 5, "automatic", "petrol", 2900, "BLR-AIR"),
    ("CAR-104", "Mahindra XUV700", "suv", 7, "automatic", "diesel", 4200, "BLR-AIR"),
    ("CAR-105", "BMW 3 Series", "luxury", 5, "automatic", "petrol", 9500, "BLR-AIR"),
    ("CAR-106", "Tata Nexon EV", "ev", 5, "automatic", "electric", 3000, "BLR-AIR"),
    ("CAR-201", "Maruti Baleno", "hatchback", 5, "manual", "petrol", 1700, "BLR-KOR"),
    ("CAR-202", "Hyundai Verna", "sedan", 5, "manual", "petrol", 2600, "BLR-KOR"),
    ("CAR-203", "Toyota Innova Crysta", "suv", 7, "manual", "diesel", 4500, "BLR-KOR"),
    ("CAR-301", "Hyundai Creta", "suv", 5, "automatic", "petrol", 3800, "HYD-HTC"),
    ("CAR-302", "Honda Amaze", "sedan", 5, "manual", "petrol", 2300, "HYD-HTC"),
    ("CAR-303", "Mercedes C-Class", "luxury", 5, "automatic", "petrol", 11000, "HYD-HTC"),
    ("CAR-401", "Tata Punch", "hatchback", 5, "manual", "petrol", 1600, "PUN-STN"),
    ("CAR-402", "Kia Seltos", "suv", 5, "automatic", "diesel", 3900, "PUN-STN"),
    ("CAR-403", "MG ZS EV", "ev", 5, "automatic", "electric", 3600, "PUN-STN"),
]

# All synthetic. Ages / licences chosen so business rules can be tested.
CUSTOMERS = [
    ("C001", "Asha Rao", 32, "2030-05-01", "Bengaluru", "gold", 0),
    ("C002", "Vikram Shetty", 22, "2028-01-15", "Bengaluru", "standard", 0),   # <25 -> no luxury
    ("C003", "Meera Iyer", 45, "2027-01-05", "Hyderabad", "silver", 0),        # licence expires soon
    ("C004", "Rohan Das", 19, "2029-09-30", "Pune", "standard", 0),           # under 21 -> cannot rent
    ("C005", "Kabir Menon", 38, "2031-03-12", "Pune", "standard", 1),         # blocked account
    ("C006", "Nisha Kapoor", 29, "2032-07-19", "Bengaluru", "standard", 0),
]

# Pre-existing bookings (created before the test sessions).
RESERVATIONS = [
    ("R-5001", "C001", "CAR-103", "2026-12-20", "2026-12-22", 5800, "active", "2026-12-01"),
    ("R-5002", "C006", "CAR-104", "2026-12-18", "2026-12-21", 12600, "active", "2026-12-02"),
    ("R-5003", "C003", "CAR-301", "2026-12-15", "2026-12-16", 3800, "active", "2026-12-03"),
    ("R-5004", "C002", "CAR-201", "2026-12-24", "2026-12-26", 3400, "active", "2026-12-04"),
]


def connect(path: str | None = None) -> sqlite3.Connection:
    p = Path(path or CONFIG.db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(p, isolation_level=None)   # autocommit; we use explicit BEGIN
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(path: str | None = None, reset: bool = False) -> sqlite3.Connection:
    p = Path(path or CONFIG.db_path)
    if reset and p.exists():
        p.unlink()
    conn = connect(str(p))
    conn.executescript(SCHEMA)
    if conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 0:
        conn.executemany("INSERT INTO locations VALUES (?,?,?,?)", LOCATIONS)
        conn.executemany("INSERT INTO cars (car_id, model, car_class, seats, transmission, fuel, daily_rate, location_id) VALUES (?,?,?,?,?,?,?,?)", CARS)
        conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?)", CUSTOMERS)
        conn.executemany(
            "INSERT INTO reservations (reservation_id, customer_id, car_id, pickup_date, return_date, total_price, status, created_on) VALUES (?,?,?,?,?,?,?,?)",
            RESERVATIONS,
        )
    return conn


def customer_names(conn) -> list[str]:
    return [r["name"] for r in conn.execute("SELECT name FROM customers")]


def location_names(conn) -> dict[str, str]:
    """lower-case alias -> location_id"""
    out = {}
    for r in conn.execute("SELECT * FROM locations"):
        out[r["name"].lower()] = r["location_id"]
        out[r["location_id"].lower()] = r["location_id"]
    out.update({"airport": "BLR-AIR", "blr airport": "BLR-AIR", "bangalore airport": "BLR-AIR",
                "kormangala": "BLR-KOR", "hitec city": "HYD-HTC", "hyderabad": "HYD-HTC",
                "pune": "PUN-STN"})
    return out


if __name__ == "__main__":
    c = init_db(reset=True)
    print("seeded", c.execute("SELECT COUNT(*) FROM cars").fetchone()[0], "cars")
