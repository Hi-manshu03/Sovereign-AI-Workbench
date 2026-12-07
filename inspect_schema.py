
import sqlite3

conn = sqlite3.connect("data/sih26117.db")

tables = ["documents", "document_chunks", "audit_events"]

for table in tables:
    print(f"\n{'=' * 50}")
    print(f"TABLE: {table}")
    print("=" * 50)

    columns = conn.execute(
        f"PRAGMA table_info({table})"
    ).fetchall()

    for column in columns:
        print(f"Column: {column[1]} | Type: {column[2]}")

    count = conn.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    print(f"Total records: {count}")

conn.close()
