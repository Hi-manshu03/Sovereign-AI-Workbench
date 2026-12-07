import sqlite3

db_path = "data/sih26117.db"

conn = sqlite3.connect(db_path)

tables = conn.execute(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
).fetchall()

print("\nDATABASE TABLES:")
for table in tables:
    print(table[0])

conn.close()
