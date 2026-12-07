"""Build a small SQLite sales warehouse for the fictional company Trailhead Outfitters.

Column names are deliberately cryptic (rev_rec_dt, dsc_pct, rtn_flg ...), like many
real warehouses. That's the problem V3 (the semantic layer) will solve.

Planted story for later steps: EMEA discounts rise in fiscal Q3 FY2026, so EMEA
net margin drops. A good assistant should find this AND cite the discount policy.

Run:  python scripts/build_warehouse.py
"""
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB = Path(__file__).resolve().parent.parent / "data" / "warehouse.db"

PRODUCTS = [  # sku, name, category, list price, unit cost
    ("TENT-SUM-2P", "Summit 2P Tent", "Shelter", 399.0, 180.0),
    ("TENT-BASE-4P", "Basecamp 4P Tent", "Shelter", 549.0, 260.0),
    ("JKT-RDG", "Ridge Rain Jacket", "Apparel", 249.0, 95.0),
    ("JKT-FLC", "Pine Fleece", "Apparel", 89.0, 30.0),
    ("PCK-45", "Trek 45L Pack", "Packs", 199.0, 80.0),
    ("BOT-HKR", "Granite Hiking Boot", "Footwear", 179.0, 70.0),
]
REGIONS = [("NA", "North America"), ("EMEA", "Europe, Middle East & Africa"), ("APAC", "Asia Pacific")]


def fiscal_quarter(d: date) -> str:
    # FY starts Feb 1. FY2026 = Feb 2026 - Jan 2027.
    fy = d.year if d.month >= 2 else d.year - 1
    q = ((d.month - 2) % 12) // 3 + 1
    return f"FY{fy}-Q{q}"


def build():
    random.seed(42)
    DB.unlink(missing_ok=True)
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.executescript("""
        CREATE TABLE dim_prd (sku TEXT PRIMARY KEY, prd_nm TEXT, cat TEXT, lst_px REAL, unit_cst REAL);
        CREATE TABLE dim_rgn (rgn_cd TEXT PRIMARY KEY, rgn_nm TEXT);
        CREATE TABLE fct_ord (
            ord_id INTEGER PRIMARY KEY,
            ord_dt TEXT,        -- order date
            rev_rec_dt TEXT,    -- revenue recognition date (ship date)
            rgn_cd TEXT,
            sku TEXT,
            qty INTEGER,
            lst_px REAL,        -- list price at time of order
            dsc_pct REAL,       -- discount, 0-1
            rtn_flg INTEGER     -- 1 = returned
        );
    """)
    cur.executemany("INSERT INTO dim_prd VALUES (?,?,?,?,?)", PRODUCTS)
    cur.executemany("INSERT INTO dim_rgn VALUES (?,?)", REGIONS)

    start, end = date(2025, 2, 1), date(2026, 11, 30)
    rows, oid, d = [], 1, start
    while d <= end:
        for _ in range(random.randint(3, 7)):
            rgn = random.choices(["NA", "EMEA", "APAC"], weights=[5, 3, 2])[0]
            sku, _, _, px, _ = random.choice(PRODUCTS)
            disc = random.choice([0, 0, 0.05, 0.1, 0.15])
            # planted story: EMEA discounting spikes in FY2026 Q3 (Aug-Oct 2026)
            if rgn == "EMEA" and fiscal_quarter(d) == "FY2026-Q3":
                disc = random.choice([0.15, 0.2, 0.25, 0.3])
            rec = d + timedelta(days=random.randint(1, 10))
            rows.append((oid, d.isoformat(), rec.isoformat(), rgn, sku, random.randint(1, 4),
                         px, disc, 1 if random.random() < 0.05 else 0))
            oid += 1
        d += timedelta(days=1)
    cur.executemany("INSERT INTO fct_ord VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    print(f"Built {DB.name}: {len(rows)} orders, {len(PRODUCTS)} products, {len(REGIONS)} regions")
    con.close()


if __name__ == "__main__":
    build()
