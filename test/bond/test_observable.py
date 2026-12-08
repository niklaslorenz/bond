"""Tests for bond.observable.Observable."""

import pytest

from bond.observable import Observable


class TestInitAndValue:
    def test_initial_value(self):
        obs = Observable(42)
        assert obs.value == 42

    def test_value_setter_updates_value(self):
        obs = Observable("a")
        obs.value = "b"
        assert obs.value == "b"


class TestSubscribeNotify:
    def test_setter_notifies_subscribers_with_new_value(self):
        obs = Observable(1)
        seen: list[int] = []
        obs.subscribe(seen.append)
        obs.value = 2
        assert seen == [2]

    def test_multiple_subscribers_all_notified_in_order(self):
        obs = Observable(0)
        calls: list[str] = []
        obs.subscribe(lambda v: calls.append(f"first:{v}"))
        obs.subscribe(lambda v: calls.append(f"second:{v}"))
        obs.value = 7
        assert calls == ["first:7", "second:7"]

    def test_notify_without_changing_value(self):
        obs = Observable("x")
        seen: list[str] = []
        obs.subscribe(seen.append)
        obs.notify()
        assert seen == ["x"]

    def test_unsubscribed_subscriber_not_notified(self):
        obs = Observable(1)
        seen: list[int] = []
        sub = seen.append
        obs.subscribe(sub)
        obs.unsubscribe(sub)
        obs.value = 2
        assert seen == []

    def test_unsubscribe_unknown_raises_value_error(self):
        obs = Observable(1)
        with pytest.raises(ValueError):
            obs.unsubscribe(lambda v: None)

    def test_same_subscriber_can_be_added_twice(self):
        obs = Observable(1)
        seen: list[int] = []
        obs.subscribe(seen.append)
        obs.subscribe(seen.append)
        obs.value = 2
        assert seen == [2, 2]
        # remove() only removes the first occurrence
        obs.unsubscribe(seen.append)
        obs.value = 3
        assert seen == [2, 2, 3]


class TestIsSubscribed:
    def test_subscribed(self):
        obs = Observable(1)
        sub = lambda v: None  # noqa: E731
        obs.subscribe(sub)
        assert obs.is_subscribed(sub) is True

    def test_not_subscribed(self):
        obs = Observable(1)
        assert obs.is_subscribed(lambda v: None) is False

    def test_after_unsubscribe(self):
        obs = Observable(1)
        sub = lambda v: None  # noqa: E731
        obs.subscribe(sub)
        obs.unsubscribe(sub)
        assert obs.is_subscribed(sub) is False


class TestClearSubscribers:
    def test_clear_removes_all(self):
        obs = Observable(1)
        seen: list[int] = []
        obs.subscribe(seen.append)
        obs.subscribe(seen.append)
        obs.clear_subscribers()
        assert obs.is_subscribed(seen.append) is False
        obs.value = 2
        assert seen == []

    def test_clear_on_empty_is_noop(self):
        obs = Observable(1)
        obs.clear_subscribers()
        obs.notify()  # must not raise
