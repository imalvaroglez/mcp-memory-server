"""
Tests for the SQLite storage layer (no embedding model needed).
"""

import pytest

from mcp_memory.storage import MemoryStorage


@pytest.fixture
def storage(tmp_path):
    s = MemoryStorage(tmp_path / "memory.db")
    yield s
    s.close()


def test_store_list_and_search(storage):
    storage.store("a", "first", [1.0, 0.0, 0.0], {"project": "p", "type": "note"})
    storage.store("b", "second", [0.0, 1.0, 0.0], {"project": "p", "type": "decision"})

    assert {m["id"] for m in storage.list(project="p")} == {"a", "b"}
    assert [m["id"] for m in storage.list(type="decision")] == ["b"]

    results = storage.search([0.9, 0.1, 0.0], top_k=1)
    assert [r["id"] for r in results] == ["a"]


def test_db_path_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_MEMORY_DB", str(tmp_path / "env" / "memory.db"))
    s = MemoryStorage()
    try:
        assert s.db_path == tmp_path / "env" / "memory.db"
        assert s.db_path.exists()
    finally:
        s.close()


def test_explicit_db_path_overrides_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_MEMORY_DB", str(tmp_path / "env" / "memory.db"))
    s = MemoryStorage(tmp_path / "explicit.db")
    try:
        assert s.db_path == tmp_path / "explicit.db"
    finally:
        s.close()


def test_db_path_from_env_expands_user(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MCP_MEMORY_DB", "~/custom/memory.db")
    s = MemoryStorage()
    try:
        assert s.db_path == tmp_path / "custom" / "memory.db"
    finally:
        s.close()
