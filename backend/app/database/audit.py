"""SQLite audit log for tool operations."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path


def audit_database_path(database_url: str) -> Path:
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        raise ValueError("Only local SQLite audit databases are supported.")
    relative_path = database_url[len(prefix):]
    if not relative_path or relative_path == ":memory:" or "\x00" in relative_path:
        raise ValueError("An on-disk SQLite audit database is required.")

    path = Path(relative_path)
    if ".." in path.parts:
        raise ValueError("Audit database paths must not contain parent traversal.")
    return path


def record_audit_event(
    database_url: str,
    *,
    operation: str,
    tool_name: str | None,
    permitted: bool,
    status: str,
) -> None:
    if not operation.strip() or len(operation) > 100:
        raise ValueError("Invalid audit operation.")
    if tool_name is not None and len(tool_name) > 100:
        raise ValueError("Invalid audit tool name.")
    if not status.strip() or len(status) > 100:
        raise ValueError("Invalid audit status.")

    database_path = audit_database_path(database_url)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                operation TEXT NOT NULL,
                tool_name TEXT,
                permitted INTEGER NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_audit_events_created_at
            ON audit_events(created_at)
            """
        )
        connection.execute(
            """
            INSERT INTO audit_events
                (created_at, operation, tool_name, permitted, status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now(UTC).isoformat(),
                operation,
                tool_name,
                int(permitted),
                status,
            ),
        )


def list_audit_events(database_url: str, limit: int = 50) -> list[dict[str, object]]:
    bounded_limit = max(1, min(limit, 500))
    database_path = audit_database_path(database_url)
    if not database_path.exists():
        return []

    with sqlite3.connect(database_path) as connection:
        connection.row_factory = sqlite3.Row
        table_exists = connection.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table' AND name = ?
            """,
            ("audit_events",),
        ).fetchone()
        if table_exists is None:
            return []
        rows = connection.execute(
            """
            SELECT id, created_at, operation, tool_name, permitted, status
            FROM audit_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (bounded_limit,),
        ).fetchall()
    return [dict(row) for row in rows]
