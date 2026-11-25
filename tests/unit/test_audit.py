"""Tests for the local SQLite audit log."""

import pytest

from backend.app.database.audit import (
    audit_database_path,
    list_audit_events,
    record_audit_event,
)


def test_audit_round_trip(tmp_path) -> None:
    database_url = f"sqlite:///{tmp_path / 'audit.db'}"

    record_audit_event(
        database_url,
        operation="mcp.call_tool",
        tool_name="add_numbers",
        permitted=True,
        status="success",
    )

    events = list_audit_events(database_url)

    assert len(events) == 1
    assert events[0]["operation"] == "mcp.call_tool"
    assert events[0]["tool_name"] == "add_numbers"
    assert events[0]["permitted"] == 1
    assert events[0]["status"] == "success"


@pytest.mark.parametrize(
    "database_url",
    [
        "postgresql:///audit",
        "sqlite:///:memory:",
        "sqlite:///../audit.db",
    ],
)
def test_audit_rejects_unsafe_database_urls(database_url: str) -> None:
    with pytest.raises(ValueError):
        audit_database_path(database_url)


def test_audit_caps_result_limit(tmp_path) -> None:
    database_url = f"sqlite:///{tmp_path / 'audit.db'}"
    for index in range(10):
        record_audit_event(
            database_url,
            operation="test.operation",
            tool_name=f"tool-{index}",
            permitted=True,
            status="success",
        )

    assert len(list_audit_events(database_url, limit=-10)) == 1
    assert len(list_audit_events(database_url, limit=1000)) == 10
