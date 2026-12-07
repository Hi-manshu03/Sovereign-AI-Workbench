import sqlite3

conn = sqlite3.connect("data/sih26117.db")
conn.row_factory = sqlite3.Row

print("\n--- DOCUMENT RECORDS ---")

for row in conn.execute("SELECT * FROM documents"):
    print(dict(row))

print("\n--- DOCUMENT CHUNKS ---")

for row in conn.execute("""
    SELECT document_id, chunk_index, chunk_text
    FROM document_chunks
"""):
    print(dict(row))

print("\n--- RECENT AUDIT EVENTS ---")

for row in conn.execute("""
    SELECT * FROM audit_events
    ORDER BY id DESC
    LIMIT 10
"""):
    print(dict(row))

conn.close()