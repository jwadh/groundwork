"""Step 1 check: is everything in place before we build the assistant?

    python step1_check.py
"""
import json
import sqlite3
from pathlib import Path

from assistant.documents import load_documents
from assistant.llm import LLM

ROOT = Path(__file__).parent

print("\n1) Documents")
docs = load_documents()
for d in docs:
    print(f"   [{d.space:7}] {d.title}  ({len(d.text.split())} words)")

print("\n2) Users and permissions")
users = json.loads((ROOT / "data" / "users.json").read_text())["users"]
for name, u in users.items():
    visible = [d.doc_id for d in docs if d.space in u["spaces"]]
    print(f"   {name:6} ({u['role']}): can see {len(visible)} of {len(docs)} docs")

print("\n3) Sales warehouse")
db = ROOT / "data" / "warehouse.db"
if not db.exists():
    print("   Missing. Run:  python scripts/build_warehouse.py")
else:
    con = sqlite3.connect(db)
    n = con.execute("SELECT COUNT(*) FROM fct_ord").fetchone()[0]
    print(f"   {n} orders. Columns in fct_ord:",
          [r[1] for r in con.execute("PRAGMA table_info(fct_ord)")])
    row = con.execute("""
        SELECT ROUND(SUM(qty*lst_px)) AS gross,
               ROUND(SUM(CASE WHEN rtn_flg=0 THEN qty*lst_px*(1-dsc_pct) END)) AS net
        FROM fct_ord""").fetchone()
    print(f"   All-time gross revenue: {row[0]:,.0f}   net revenue: {row[1]:,.0f}")
    print("   (Same data, two different 'revenue' numbers. Remember this for Step 7.)")

print("\n4) LLM connection")
llm = LLM()
print("   Provider:", llm.describe())
if llm.available():
    reply = llm.complete("You are a concise assistant.", "Reply with exactly: connection OK")
    print("   Test reply:", reply.strip())
else:
    print("   Running offline for now. That's fine for Steps 2-3.")
print()
