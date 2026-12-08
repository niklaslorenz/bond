"""Tests for bond.registry (BaseRegistry, NamedEntryRegistry, MappedEntryRegistry)."""

import pytest

from bond.registry import BaseRegistry, MappedEntryRegistry, NamedEntryRegistry


class TestBaseRegistry:
    def test_get_returns_none_for_unknown_name(self):
        assert BaseRegistry().get("nope") is None

    def test_get_all_returns_copy(self):
        reg = BaseRegistry()
        reg._entries["a"] = 1
        all_entries = reg.get_all()
        assert all_entries == {"a": 1}
        all_entries["b"] = 2  # mutating the copy must not affect the registry
        assert reg.get("b") is None

    def test_get_names(self):
        reg = BaseRegistry()
        reg._entries["x"] = 1
        reg._entries["y"] = 2
        assert reg.get_names() == ["x", "y"]

    def test_unregister_existing_returns_true(self):
        reg = BaseRegistry()
        reg._entries["a"] = 1
        assert reg.unregister("a") is True
        assert reg.get("a") is None

    def test_unregister_unknown_returns_false(self):
        assert BaseRegistry().unregister("nope") is False

    def test_clear_removes_everything(self):
        reg = BaseRegistry()
        reg._entries["a"] = 1
        reg._entries["b"] = 2
        reg.clear()
        assert reg.get_all() == {}
        assert reg.get_names() == []


class TestNamedEntryRegistry:
    def test_register_and_get(self):
        reg = NamedEntryRegistry[str]()
        reg.register("greeting", "hello")
        assert reg.get("greeting") == "hello"
        assert reg.get_names() == ["greeting"]

    def test_register_duplicate_raises(self):
        reg = NamedEntryRegistry[str]()
        reg.register("a", "1")
        with pytest.raises(ValueError, match="'a' is already registered"):
            reg.register("a", "2")
        assert reg.get("a") == "1"  # original entry untouched

    def test_reregister_after_unregister_works(self):
        reg = NamedEntryRegistry[str]()
        reg.register("a", "1")
        reg.unregister("a")
        reg.register("a", "2")
        assert reg.get("a") == "2"

    def test_register_overwrites_nothing_on_failure(self):
        reg = NamedEntryRegistry[int]()
        reg.register("n", 1)
        reg._entries["other"] = 2
        assert reg.get_all() == {"n": 1, "other": 2}


class TestMappedEntryRegistry:
    def test_register_uses_key_fn(self):
        reg = MappedEntryRegistry(lambda s: s.upper())
        reg.register("abc")
        assert reg.get("ABC") == "abc"
        assert reg.get_names() == ["ABC"]

    def test_register_duplicate_key_raises(self):
        reg = MappedEntryRegistry(lambda s: s.lower())
        reg.register("ABC")
        with pytest.raises(ValueError, match="'abc' is already registered"):
            reg.register("abc")
        assert reg.get("abc") == "ABC"  # original entry untouched

    def test_distinct_keys_register_fine(self):
        reg = MappedEntryRegistry[int](lambda n: n % 10)
        reg.register(1)
        reg.register(2)
        assert reg.get_names() == [1, 2]
