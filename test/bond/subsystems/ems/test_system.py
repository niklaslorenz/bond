"""Tests for bond.subsystems.ems.system (Ems)."""

import json
from unittest.mock import MagicMock

import pytest
from returns.result import Failure, Success

from bond.capabilities.instruct import InstructResult
from bond.conversation.conversation import Conversation
from bond.conversation.types import (
    AssistantConversationMessage,
    AssistantMessage,
    Episode,
    TextChunk,
    Turn,
    UsageInfo,
    UserConversationMessage,
    UserMessage,
)
from bond.events import EpisodeArchivedEvent, EventBus
from bond.subsystems.base import Subsystem
from bond.subsystems.ems.system import (
    Ems,
    EmsOptions,
    EmsSystemMessageMetadata,
    resolve_turn_ids,
)
from bond.subsystems.ems.tools import create_event
from bond.subsystems.ems.types import EMSMetadata, EpisodicEvent, TaskListItem


def make_turn(text: str = "hi", turn_id: str | None = None) -> Turn:
    kwargs = {}
    if turn_id is not None:
        kwargs["turn_id"] = turn_id
    return Turn(
        user_message=UserConversationMessage(
            message=UserMessage(content=[TextChunk(text=text)]), name="user"
        ),
        assistant_response=AssistantConversationMessage(
            message=AssistantMessage(content=[TextChunk(text="hello")]),
            name="assistant",
        ),
        usage=UsageInfo(completion_tokens=1, prompt_tokens=2, total_tokens=10),
        **kwargs,
    )


EXTRACT_EVENTS_OPTS = {
    "prompt": "p",
    "iterations": 1,
}


def make_ems_options() -> EmsOptions:
    return EmsOptions.model_validate(
        {
            "extract_tasks": {
                "prompt": "extract tasks",
                "iterations": 1,
            },
            "extract_events": {
                "prompt": "extract events",
                "iterations": 1,
            },
        }
    )


def make_subsystem() -> Ems:
    return Ems(make_ems_options(), MagicMock())


def make_conversation_with_task_list(
    items: list[tuple[str, str]],
) -> Conversation:
    """items: (description, status) tuples."""
    conv = Conversation()
    conv.metadata.ems = EMSMetadata(
        task_list=[TaskListItem(description=d, status=s) for d, s in items]  # type: ignore[arg-type]
    )
    return conv


class TestEpisodicEvent:
    def test_schema_and_defaults(self):
        salience_meta = {
            "importance": "It changes the provider used for subsequent requests.",
            "unexpectedness": "The user had not mentioned this provider before.",
        }
        ev = EpisodicEvent(
            type="decision",
            salience={"importance": "high", "unexpectedness": "low"},
            salience_meta=salience_meta,
            summary="subsystems order matters",
        )
        assert ev.id  # uuid generated
        assert ev.turn_ids == []
        assert ev.created_at is not None
        assert ev.salience == {"importance": "high", "unexpectedness": "low"}
        assert ev.salience_meta == salience_meta

    def test_salience_tags_are_validated(self):
        with pytest.raises(Exception):
            EpisodicEvent(
                type="x",
                salience={"importance": "huge"},
                salience_meta={"importance": "free-form explanation"},
                summary="y",
            )

    def test_salience_aspects_are_validated(self):
        with pytest.raises(Exception):
            EpisodicEvent(
                type="x", salience={"vibes": "high"}, salience_meta={}, summary="y"
            )
        with pytest.raises(Exception):
            EpisodicEvent(
                type="x",
                salience={"importance": "high"},
                salience_meta={"vibes": "invalid metadata aspect"},
                summary="y",
            )
        # sparse dict: not every aspect needs an entry
        ev = EpisodicEvent(
            type="x",
            salience={"novelty": "none"},
            salience_meta={"novelty": "free-form explanation"},
            summary="y",
        )
        assert ev.salience == {"novelty": "none"}
        assert ev.salience_meta == {"novelty": "free-form explanation"}

    def test_ems_metadata_has_events_list(self):
        meta = EMSMetadata()
        assert meta.events == []
        ev = EpisodicEvent(
            type="correction",
            salience={"importance": "moderate"},
            salience_meta={"importance": "It affects future provider choices."},
            summary="x",
            turn_ids=["t1", "t2"],
        )
        meta.events.append(ev)
        assert EMSMetadata.model_validate(meta.model_dump(mode="json")).events[
            0
        ].turn_ids == [
            "t1",
            "t2",
        ]


class TestTaskListItemTurnIds:
    def test_default_empty_and_serializes(self):
        item = TaskListItem(description="d", status="open")
        assert item.turn_ids == []
        item.turn_ids.append("t1")
        assert TaskListItem.model_validate(item.model_dump(mode="json")).turn_ids == [
            "t1"
        ]


class TestEmsMetadata:
    def test_is_a_subsystem(self):
        assert isinstance(make_subsystem(), Subsystem)

    def test_type_discriminator(self):
        assert Ems.type == "ems"

    def test_no_ems_metadata_returns_none(self):
        conv = Conversation()
        assert conv.metadata.ems is None
        assert make_subsystem().get_system_message_metadata(conv) is None

    def test_empty_task_list_returns_none(self):
        conv = Conversation()
        conv.metadata.ems = EMSMetadata(task_list=[])
        assert make_subsystem().get_system_message_metadata(conv) is None

    def test_task_list_returns_metadata(self):
        conv = make_conversation_with_task_list(
            [("Task 1", "open"), ("Task 2", "finished")]
        )
        md = make_subsystem().get_system_message_metadata(conv)
        assert isinstance(md, EmsSystemMessageMetadata)
        assert md.title == "task-list"
        assert md.source == "self-maintained"
        assert md.trust_level == "imperfect"
        assert [t.description for t in md.content] == ["Task 1", "Task 2"]
        assert [t.status for t in md.content] == ["open", "finished"]

    def test_metadata_payload_serializes_to_expected_xml_shape(self):
        """The raw payload must survive model_dump(mode="json") for the builder."""
        conv = make_conversation_with_task_list([("Task 1", "open")])
        md = make_subsystem().get_system_message_metadata(conv)
        assert md is not None
        payload = md.model_dump(mode="json", exclude={"title", "source", "trust_level"})
        assert set(payload.keys()) == {"content"}
        assert payload["content"][0]["description"] == "Task 1"
        assert payload["content"][0]["status"] == "open"
        assert "last_update" in payload["content"][0]
        assert "id" in payload["content"][0]


class TestEmsFromConfig:
    def test_from_config_builds_subsystem(self):
        runtime = MagicMock()
        provider = MagicMock()
        provider.instruct.return_value = MagicMock()
        runtime.get_provider.return_value = provider

        subsystem = Ems.from_config(
            {
                "type": "ems",
                "instruct": {"provider": "test-provider"},
                "extract_tasks": {
                    "prompt": "p",
                    "iterations": 2,
                },
                "extract_events": EXTRACT_EVENTS_OPTS,
            },
            runtime,
        )
        assert isinstance(subsystem, Ems)
        runtime.get_provider.assert_called_once_with("test-provider")
        assert subsystem._options.extract_tasks.iterations == 2
        # no extra instruct keys -> empty dict passed down
        provider.instruct.assert_called_once_with({}, runtime)

    def test_from_config_passes_instruct_options_to_provider(self):
        runtime = MagicMock()
        provider = MagicMock()
        provider.instruct.return_value = MagicMock()
        runtime.get_provider.return_value = provider

        Ems.from_config(
            {
                "type": "ems",
                "instruct": {"provider": "test-provider", "include_turn_ids": True},
                "extract_tasks": {
                    "prompt": "p",
                    "iterations": 2,
                },
                "extract_events": EXTRACT_EVENTS_OPTS,
            },
            runtime,
        )
        # "provider" itself is consumed, not passed down
        provider.instruct.assert_called_once_with({"include_turn_ids": True}, runtime)

    def test_from_config_missing_provider_raises(self):
        with pytest.raises(ValueError, match="provider"):
            Ems.from_config(
                {
                    "type": "ems",
                    "extract_tasks": {
                        "prompt": "p",
                        "iterations": 1,
                    },
                    "extract_events": EXTRACT_EVENTS_OPTS,
                },
                MagicMock(),
            )

    def test_from_config_unknown_provider_propagates(self):
        """get_provider returns the provider directly and raises on unknown names."""
        runtime = MagicMock()
        runtime.get_provider.side_effect = ValueError("no such provider")
        with pytest.raises(ValueError, match="no such provider"):
            Ems.from_config(
                {
                    "type": "ems",
                    "instruct": {"provider": "nope"},
                    "extract_tasks": {
                        "prompt": "p",
                        "iterations": 1,
                    },
                    "extract_events": EXTRACT_EVENTS_OPTS,
                },
                runtime,
            )

    def test_from_config_provider_without_instruct_raises(self):
        runtime = MagicMock()
        provider = MagicMock()
        provider.instruct.return_value = None
        runtime.get_provider.return_value = provider
        with pytest.raises(ValueError, match="instruct"):
            Ems.from_config(
                {
                    "type": "ems",
                    "instruct": {"provider": "text-only"},
                    "extract_tasks": {
                        "prompt": "p",
                        "iterations": 1,
                    },
                    "extract_events": EXTRACT_EVENTS_OPTS,
                },
                runtime,
            )

    def test_from_config_invalid_options_raises(self):
        # extract_events present but missing the required "prompt" key
        with pytest.raises(Exception):
            Ems.from_config(
                {
                    "type": "ems",
                    "instruct": {"provider": "x"},
                    "extract_events": {"iterations": 1},
                },
                MagicMock(),
            )

    def test_from_config_without_extraction_sections_needs_no_instruct(self):
        """No extract_tasks/extract_events sections -> valid no-op EMS, no
        provider required, and no inbox (extract_events absent)."""
        runtime = MagicMock()
        subsystem = Ems.from_config({"type": "ems"}, runtime)
        assert isinstance(subsystem, Ems)
        assert subsystem._options.extract_tasks is None
        assert subsystem._options.extract_events is None
        assert subsystem._instruct is None
        runtime.get_provider.assert_not_called()

    def test_from_config_passes_data_dir_from_runtime(self):
        runtime = MagicMock()
        provider = MagicMock()
        provider.instruct.return_value = MagicMock()
        runtime.get_provider.return_value = provider
        subsystem = Ems.from_config(
            {
                "type": "ems",
                "instruct": {"provider": "test-provider"},
                "extract_events": EXTRACT_EVENTS_OPTS,
            },
            runtime,
        )
        assert subsystem._data_dir == runtime.get_data_dir.return_value

    def test_from_config_resolves_prompt_macros(self):
        runtime = MagicMock()
        runtime.get_prompt.return_value = "resolved prompt text"
        provider = MagicMock()
        provider.instruct.return_value = MagicMock()
        runtime.get_provider.return_value = provider

        subsystem = Ems.from_config(
            {
                "type": "ems",
                "instruct": {"provider": "test-provider"},
                "extract_tasks": {
                    "prompt": "prefix {PROMPT:mistral-small/extract_tasks} suffix",
                    "iterations": 1,
                },
                "extract_events": EXTRACT_EVENTS_OPTS,
            },
            runtime,
        )
        runtime.get_prompt.assert_called_with("mistral-small/extract_tasks")
        assert (
            subsystem._options.extract_tasks.prompt
            == "prefix resolved prompt text suffix"
        )


class TestExtractTasks:
    def make_instruct(self, side_effect=None, result=None):
        instruct = MagicMock()
        if side_effect is not None:
            instruct.run.side_effect = side_effect
        else:
            instruct.run.return_value = result or Success(
                InstructResult(text="done", messages=[], tool_calls=[])
            )
        return instruct

    def test_runs_instruct_with_task_toolbox(self):
        instruct = self.make_instruct()
        ems = Ems(make_ems_options(), instruct)
        conv = Conversation()
        conv.metadata.ems = EMSMetadata(task_list=[])
        turns = [make_turn("do something")]

        updates = ems.extract_tasks(turns, conv.metadata.ems, iterations=5)

        assert updates == []
        call = instruct.run.call_args
        assert call.args[0] == turns
        assert call.args[1] == "extract tasks"
        assert call.kwargs["tools"] is not None
        assert call.kwargs["tool_context"] is not None
        assert call.kwargs["max_iterations"] == 5
        assert call.kwargs["max_retries"] == 3

    def test_collects_updates_from_tool_side_effects(self):
        def run_toolbox(turns, instruction, **kwargs):
            # simulate the model calling create_task via the toolbox
            kwargs["tools"].call_tool(
                "create_task",
                {"description": "new task", "status": "open", "progress": None},
                kwargs["tool_context"],
            )
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        ems = Ems(make_ems_options(), self.make_instruct(side_effect=run_toolbox))
        conv = Conversation()
        ems_meta = EMSMetadata(task_list=[])
        conv.metadata.ems = ems_meta

        updates = ems.extract_tasks([make_turn()], ems_meta)

        assert len(updates) == 1
        assert updates[0].description == "new task"
        assert ems_meta.task_list[0].description == "new task"

    def test_instruct_failure_returns_collected_updates_and_logs(self):
        instruct = self.make_instruct()
        instruct.run.return_value = Failure("endpoint down")
        ems = Ems(make_ems_options(), instruct)
        conv = Conversation()
        ems_meta = EMSMetadata(task_list=[])
        conv.metadata.ems = ems_meta

        assert ems.extract_tasks([make_turn()], ems_meta) == []

    def test_passes_context_blocks_through_unchanged(self):
        """extract_tasks adds no blocks itself — the task-list block is assembled
        by extract_entries; without context_blocks the instruct context is None."""
        instruct = self.make_instruct()
        ems = Ems(make_ems_options(), instruct)
        ems_meta = EMSMetadata(
            task_list=[TaskListItem(description="existing", status="open")]
        )

        ems.extract_tasks([make_turn()], ems_meta)

        assert instruct.run.call_args.kwargs["context"] is None

    def test_returns_all_updates_in_call_order(self):
        def run_toolbox(turns, instruction, **kwargs):
            kwargs["tools"].call_tool(
                "create_task",
                {"description": "t1", "turn_id": "turn-a"},
                kwargs["tool_context"],
            )
            kwargs["tools"].call_tool(
                "update_task",
                {"index": 0, "status": "started", "turn_id": "turn-b"},
                kwargs["tool_context"],
            )
            kwargs["tools"].call_tool(
                "update_task",
                {"index": 0, "progress": "halfway", "turn_id": "turn-c"},
                kwargs["tool_context"],
            )
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        ems = Ems(make_ems_options(), self.make_instruct(side_effect=run_toolbox))
        ems_meta = EMSMetadata(task_list=[])

        updates = ems.extract_tasks([make_turn()], ems_meta)

        # all three calls returned, in call order — no last-write-wins dedup
        assert len(updates) == 3
        assert updates[0].turn_ids == ["turn-a"]
        assert updates[1].status == "started"
        assert updates[1].turn_ids == ["turn-a", "turn-b"]
        assert updates[2].progress == "halfway"
        assert updates[2].turn_ids == ["turn-a", "turn-b", "turn-c"]


class TestPreconsolidateTurns:
    def test_merges_updates_and_events_in_chronological_order(self):
        turns = [make_turn("a", "t1"), make_turn("b", "t2"), make_turn("c", "t3")]

        def run_both(turns_arg, instruction, **kwargs):
            if instruction == "extract tasks":
                # model links the task to the *last* turn
                kwargs["tools"].call_tool(
                    "create_task",
                    {"description": "late task", "turn_id": "t3"},
                    kwargs["tool_context"],
                )
                return Success(InstructResult(text="ok", messages=[], tool_calls=[]))
            assert instruction == "extract events"
            # events reference earlier turns, extracted out of order
            kwargs["tools"].call_tool(
                "create_event",
                {
                    "type": "decision",
                    "salience": "importance=high",
                    "summary": "late event",
                    "turn_ids": "t3",
                },
                kwargs["tool_context"],
            )
            kwargs["tools"].call_tool(
                "create_event",
                {
                    "type": "correction",
                    "salience": "novelty=moderate",
                    "summary": "early event",
                    "turn_ids": "t1",
                },
                kwargs["tool_context"],
            )
            # unresolvable id -> dropped, entry sorts last
            kwargs["tools"].call_tool(
                "create_event",
                {
                    "type": "mystery",
                    "salience": "relevance=low",
                    "summary": "unknown turn",
                    "turn_ids": "ffffffff-ffff-ffff-ffff-ffffffffffff",
                },
                kwargs["tool_context"],
            )
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        instruct = MagicMock()
        instruct.run.side_effect = run_both
        ems = Ems(make_ems_options(), instruct)
        conv = Conversation()
        conv.metadata.ems = EMSMetadata(task_list=[])
        conv.episodes.append(Episode(turns=turns))

        entries = ems.extract_entries(conv)

        kinds = [(type(e).__name__, e.turn_ids) for e in entries]
        assert kinds == [
            ("EpisodicEvent", ["t1"]),
            ("TaskListItem", ["t3"]),
            ("EpisodicEvent", ["t3"]),
            ("EpisodicEvent", []),
        ]
        # pointer advanced past all turns
        assert conv.metadata.ems.consolidation_pointer == (len(conv.episodes) - 1, 3)
        # events also stored in the metadata
        assert len(conv.metadata.ems.events) == 3

    def test_consolidated_turns_marked_by_history_ids_context_block(self):
        """EMS runs mid-episode after an archive: fresh turns span episodes from
        the pointer; the already-consolidated turn (t1) is prepended to the
        turn list as history, and its id is communicated via a history-turns
        context block (not by counting turns in the instruction)."""
        conv = Conversation()
        conv.episodes  # empty episode 0
        conv.episodes.append(
            Episode(
                turns=[make_turn("a", "t1"), make_turn("b", "t2")],
                prefix_summary="old summary",
            )
        )
        conv.episodes.append(
            Episode(turns=[make_turn("c", "t3")], prefix_summary="new prefix")
        )
        conv.metadata.ems = EMSMetadata(task_list=[], consolidation_pointer=(1, 1))

        seen: list[tuple[str, object, list[str]]] = []

        def run_both(turns_arg, instruction, **kwargs):
            seen.append(
                (instruction, kwargs.get("context"), [t.turn_id for t in turns_arg])
            )
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        instruct = MagicMock()
        instruct.run.side_effect = run_both
        ems = Ems(make_ems_options(), instruct)
        ems.extract_entries(conv)

        # turn list = history (t1) + fresh turns spanning episodes (t2, t3)
        assert seen[0][2] == ["t1", "t2", "t3"]
        assert seen[1][2] == ["t1", "t2", "t3"]
        # extract_entries appends the task-list block to the tasks call and the
        # extracted-task-updates block to the events call, after the history blocks
        assert [b.title for b in seen[0][1]] == [
            "previous-context",
            "history-turns",
            "task-list",
        ]
        assert [b.title for b in seen[1][1]] == [
            "previous-context",
            "history-turns",
            "extracted-task-updates",
        ]
        for instruction, blocks, _ in seen:
            assert blocks[0].text == "old summary"  # prefix of the FIRST episode
            assert blocks[1].history_turn_ids == ["t1"]  # explicit history ids
            assert "already processed" in blocks[1].description  # model-facing tag
            # no counting note in the instruction — the block carries the info
            assert instruction == "extract tasks" or instruction == "extract events"

    def test_purges_previously_completed_tasks_after_update_run(self):
        """Tasks finished/aborted *before* the run are still shown to the model
        in the task-list context, then removed from the live list. A task that
        only becomes finished *during* the run survives until the next run."""
        conv = Conversation()
        conv.metadata.ems = EMSMetadata(
            task_list=[
                TaskListItem(description="open task", status="open"),
                TaskListItem(description="done task", status="finished"),
                TaskListItem(description="dead task", status="aborted"),
            ]
        )
        conv.episodes.append(Episode(turns=[make_turn("a", "t1")]))

        seen_task_list_block = None

        def run_both(turns_arg, instruction, **kwargs):
            nonlocal seen_task_list_block
            if instruction == "extract tasks":
                blocks = kwargs.get("context") or []
                seen_task_list_block = next(
                    b for b in blocks if b.title == "task-list"
                )
                # model finishes the open task during this run (index 0)
                kwargs["tools"].call_tool(
                    "update_task",
                    {"index": 0, "status": "finished", "turn_id": "t1"},
                    kwargs["tool_context"],
                )
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        instruct = MagicMock()
        instruct.run.side_effect = run_both
        ems = Ems(make_ems_options(), instruct)

        ems.extract_entries(conv)

        # the model saw all three tasks in the context during the run
        assert seen_task_list_block is not None
        assert [t.description for t in seen_task_list_block.content] == [
            "open task",
            "done task",
            "dead task",
        ]
        # pre-completed tasks are purged; the one finished during this run stays
        assert [t.description for t in conv.metadata.ems.task_list] == ["open task"]
        assert conv.metadata.ems.task_list[0].status == "finished"

    def test_episode_archived_event_runs_consolidation(self):
        def run_both(turns_arg, instruction, **kwargs):
            if instruction == "extract tasks":
                kwargs["tools"].call_tool(
                    "create_task",
                    {"description": "t", "turn_id": "t1"},
                    kwargs["tool_context"],
                )
            else:
                kwargs["tools"].call_tool(
                    "create_event",
                    {
                        "type": "decision",
                        "salience": "importance=high",
                        "summary": "e",
                        "turn_ids": "t1",
                    },
                    kwargs["tool_context"],
                )
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        instruct = MagicMock()
        instruct.run.side_effect = run_both
        ems = Ems(make_ems_options(), instruct)
        ems.consolidate_entries = MagicMock()
        conv = Conversation()
        conv.metadata.ems = EMSMetadata(task_list=[])
        conv.episodes.append(Episode(turns=[make_turn("a", "t1")]))

        # subsystem subscribes in on_register; emitting the event drives it
        bus = EventBus()
        ems.register(bus)
        bus.emit(EpisodeArchivedEvent(conversation=conv, episode=conv.last_episode))

        entries = ems.consolidate_entries.call_args.args[0]
        assert [type(e).__name__ for e in entries] == ["TaskListItem", "EpisodicEvent"]


class TestResolveTurnIds:
    KNOWN = [
        "11111111-1111-1111-1111-111111111111",
        "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
    ]

    def test_exact_match_passes_through(self):
        assert resolve_turn_ids([self.KNOWN[0]], self.KNOWN) == [self.KNOWN[0]]

    def test_small_typo_resolves_to_closest(self):
        # one hex char off
        typo = "11111111-1111-1111-1111-111111111112"
        assert resolve_turn_ids([typo], self.KNOWN) == [self.KNOWN[0]]

    def test_within_threshold_accepted(self):
        # exactly 8 hex chars off -> still accepted
        typo = "11111111-1111-1111-1111-111122222222"
        assert resolve_turn_ids([typo], self.KNOWN) == [self.KNOWN[0]]

    def test_beyond_threshold_dropped(self):
        # 9+ chars off (and far from the other known id) -> dropped
        garbage = "ffffffffffffffffffffffffffffffff"
        assert resolve_turn_ids([garbage], self.KNOWN) == []

    def test_abbreviated_id_dropped(self):
        assert resolve_turn_ids(["11111111"], self.KNOWN) == []

    def test_empty_and_whitespace_dropped(self):
        assert resolve_turn_ids(["", "   "], self.KNOWN) == []

    def test_empty_known_list_drops_everything(self):
        assert resolve_turn_ids([self.KNOWN[0]], []) == []


class TestExtractEvents:
    def make_instruct(self, side_effect=None):
        instruct = MagicMock()
        if side_effect is not None:
            instruct.run.side_effect = side_effect
        else:
            instruct.run.return_value = Success(
                InstructResult(text="done", messages=[], tool_calls=[])
            )
        return instruct

    def test_runs_instruct_with_event_toolbox_and_updates_context(self):
        instruct = self.make_instruct()
        ems = Ems(make_ems_options(), instruct)
        ems_meta = EMSMetadata(task_list=[])
        updates = [
            TaskListItem(description="did x", status="finished", turn_ids=["t1"])
        ]
        updates_block = EmsSystemMessageMetadata(
            title="extracted-task-updates",
            source="self-maintained",
            trust_level="imperfect",
            content=updates,
        )

        events = ems.extract_events(
            [make_turn()], ems_meta, iterations=4, context_blocks=[updates_block]
        )

        assert events == []
        call = instruct.run.call_args
        assert call.args[1] == "extract events"
        assert call.kwargs["max_iterations"] == 4
        context = call.kwargs["context"]
        assert context is not None and len(context) == 1
        block = context[0]
        assert isinstance(block, EmsSystemMessageMetadata)
        assert block.title == "extracted-task-updates"
        assert block.content[0].description == "did x"

    def test_collects_events_and_appends_to_meta(self):
        def run_toolbox(turns, instruction, **kwargs):
            kwargs["tools"].call_tool(
                "create_event",
                {
                    "type": "decision",
                    "salience": "importance=high, novelty=low",
                    "salience_meta": {
                        "importance": "It changes the provider for later requests."
                    },
                    "summary": "User chose mistral as provider",
                    "turn_ids": "turn-a, turn-b",
                },
                kwargs["tool_context"],
            )
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        ems = Ems(make_ems_options(), self.make_instruct(side_effect=run_toolbox))
        ems_meta = EMSMetadata(task_list=[])

        events = ems.extract_events([make_turn()], ems_meta)

        assert len(events) == 1
        event = events[0]
        assert event.type == "decision"
        assert event.salience == {"importance": "high", "novelty": "low"}
        assert event.salience_meta == {
            "importance": "It changes the provider for later requests."
        }
        assert event.summary == "User chose mistral as provider"
        assert event.turn_ids == ["turn-a", "turn-b"]
        # appended to the metadata as well
        assert ems_meta.events == events

    def test_create_event_schema_has_optional_salience_meta(self):
        parameters = create_event.description.function.parameters

        assert parameters.properties["salience_meta"].type == "object"
        assert "salience_meta" not in parameters.required

    def test_create_event_salience_meta_is_optional(self):
        def run_toolbox(turns, instruction, **kwargs):
            kwargs["tools"].call_tool(
                "create_event",
                {
                    "type": "decision",
                    "salience": "importance=high",
                    "summary": "No explanation supplied",
                    "turn_ids": "t1",
                },
                kwargs["tool_context"],
            )
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        ems = Ems(make_ems_options(), self.make_instruct(side_effect=run_toolbox))
        ems_meta = EMSMetadata(task_list=[])

        events = ems.extract_events([make_turn()], ems_meta)

        assert len(events) == 1
        assert events[0].salience_meta == {}

    def test_create_event_rejects_invalid_salience(self):
        def run_toolbox(turns, instruction, **kwargs):
            result = kwargs["tools"].call_tool(
                "create_event",
                {
                    "type": "decision",
                    "salience": "importance=huge",
                    "summary": "s",
                    "turn_ids": "t1",
                },
                kwargs["tool_context"],
            )
            assert "error" in str(result)
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        ems = Ems(make_ems_options(), self.make_instruct(side_effect=run_toolbox))
        ems_meta = EMSMetadata(task_list=[])

        events = ems.extract_events([make_turn()], ems_meta)

        assert events == []
        assert ems_meta.events == []

    def test_instruct_failure_appends_nothing(self):
        instruct = self.make_instruct()
        instruct.run.return_value = Failure("endpoint down")
        ems = Ems(make_ems_options(), instruct)
        ems_meta = EMSMetadata(task_list=[])

        assert ems.extract_events([make_turn()], ems_meta) == []
        assert ems_meta.events == []


def make_options(*, tasks: bool = True, events: bool = True) -> EmsOptions:
    cfg: dict = {}
    if tasks:
        cfg["extract_tasks"] = {"prompt": "extract tasks", "iterations": 1}
    if events:
        cfg["extract_events"] = {"prompt": "extract events", "iterations": 1}
    return EmsOptions.model_validate(cfg)


def make_event_instruct(
    summary: str = "e", salience_meta: dict[str, str] | None = None
) -> MagicMock:
    """Instruct mock whose run() calls create_event once, like the model would."""

    def run(turns, instruction, **kwargs):
        kwargs["tools"].call_tool(
            "create_event",
            {
                "type": "decision",
                "salience": "importance=high",
                "salience_meta": salience_meta or {},
                "summary": summary,
                "turn_ids": "t1",
            },
            kwargs["tool_context"],
        )
        return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

    instruct = MagicMock()
    instruct.run.side_effect = run
    return instruct


class TestOptionalExtraction:
    def test_no_sections_runs_no_instruct_but_advances_pointer(self):
        instruct = MagicMock()
        ems = Ems(make_options(tasks=False, events=False), instruct)
        conv = Conversation()
        conv.metadata.ems = EMSMetadata(task_list=[])
        conv.episodes.append(Episode(turns=[make_turn("a", "t1")]))

        entries = ems.extract_entries(conv)

        assert entries == []
        instruct.run.assert_not_called()
        assert conv.metadata.ems.consolidation_pointer == (len(conv.episodes) - 1, 1)

    def test_events_only_skips_task_phase(self):
        seen: list[str] = []

        def run(turns, instruction, **kwargs):
            seen.append(instruction)
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        instruct = MagicMock()
        instruct.run.side_effect = run
        ems = Ems(make_options(tasks=False, events=True), instruct)
        conv = Conversation()
        conv.metadata.ems = EMSMetadata(task_list=[])
        conv.episodes.append(Episode(turns=[make_turn("a", "t1")]))

        ems.extract_entries(conv)

        assert seen == ["extract events"]
        # no task-updates block without a task phase (context may be None when
        # there is no history either)
        blocks = instruct.run.call_args.kwargs["context"] or []
        assert all(b.title != "extracted-task-updates" for b in blocks)

    def test_tasks_only_skips_event_phase(self):
        seen: list[str] = []

        def run(turns, instruction, **kwargs):
            seen.append(instruction)
            return Success(InstructResult(text="ok", messages=[], tool_calls=[]))

        instruct = MagicMock()
        instruct.run.side_effect = run
        ems = Ems(make_options(tasks=True, events=False), instruct)
        conv = Conversation()
        conv.metadata.ems = EMSMetadata(task_list=[])
        conv.episodes.append(Episode(turns=[make_turn("a", "t1")]))

        entries = ems.extract_entries(conv)

        assert seen == ["extract tasks"]
        assert entries == []
        assert conv.metadata.ems.events == []


class TestInbox:
    def make_conversation(self, persona: str | None = "C4") -> Conversation:
        conv = Conversation()
        conv.name = "conv1"
        conv.persona = persona
        conv.metadata.ems = EMSMetadata(task_list=[])
        conv.episodes.append(Episode(turns=[make_turn("a", "t1")]))
        return conv

    def read_inbox(self, data_dir, persona_dir: str) -> list[dict]:
        path = data_dir / "ems" / persona_dir / "inbox.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_consolidate_appends_events_to_persona_inbox(self, tmp_path):
        salience_meta = {"importance": "It affects future provider choices."}
        ems = Ems(
            make_options(tasks=False, events=True),
            make_event_instruct(salience_meta=salience_meta),
            data_dir=tmp_path,
        )
        conv = self.make_conversation(persona="C4")

        ems.consolidate(conv, episode=conv.last_episode)

        records = self.read_inbox(tmp_path, "C4")
        assert len(records) == 1
        rec = records[0]
        assert rec["persona"] == "C4"
        assert rec["conversation"] == "conv1"
        assert rec["episode_id"] == conv.last_episode.episode_id
        assert rec["event"]["type"] == "decision"
        assert rec["event"]["summary"] == "e"
        assert rec["event"]["salience"] == {"importance": "high"}
        assert rec["event"]["salience_meta"] == salience_meta

    def test_persona_fallback_default_and_sanitized(self, tmp_path):
        ems = Ems(make_options(tasks=False, events=True), make_event_instruct(), data_dir=tmp_path)
        conv = self.make_conversation(persona=None)
        ems.consolidate(conv)
        assert len(self.read_inbox(tmp_path, "default")) == 1

        assert Ems._sanitize_persona_name("my persona/2") == "my_persona_2"
        assert Ems._sanitize_persona_name("!!!") == "___"

    def test_no_inbox_without_extract_events(self, tmp_path):
        ems = Ems(make_options(tasks=True, events=False), MagicMock(), data_dir=tmp_path)
        conv = self.make_conversation()
        ems.consolidate(conv)
        assert not (tmp_path / "ems").exists()

    def test_no_inbox_without_data_dir(self):
        ems = Ems(make_options(tasks=False, events=True), make_event_instruct())
        conv = self.make_conversation()
        ems.consolidate(conv)  # must not raise

    def test_write_failure_is_logged_not_raised(self, tmp_path, caplog):
        # a regular file where the inbox directory should be -> mkdir/open fails
        (tmp_path / "ems").write_text("blocker", encoding="utf-8")
        ems = Ems(make_options(tasks=False, events=True), make_event_instruct(), data_dir=tmp_path)
        conv = self.make_conversation()
        with caplog.at_level("ERROR"):
            ems.consolidate(conv)  # must not raise
        assert any("inbox" in r.message.lower() for r in caplog.records)

    def test_only_current_run_events_appended(self, tmp_path):
        """Two consolidations append two lines (one per run) — no re-appending
        of previously extracted events."""
        ems = Ems(make_options(tasks=False, events=True), make_event_instruct(), data_dir=tmp_path)
        conv = self.make_conversation()
        ems.consolidate(conv)
        conv.episodes.append(Episode(turns=[make_turn("b", "t2")]))
        ems.consolidate(conv)

        records = self.read_inbox(tmp_path, "C4")
        assert len(records) == 2
        assert records[0]["event"]["id"] != records[1]["event"]["id"]

    def test_episode_archived_event_writes_inbox(self, tmp_path):
        ems = Ems(make_options(tasks=False, events=True), make_event_instruct(), data_dir=tmp_path)
        conv = self.make_conversation(persona="C4")
        bus = EventBus()
        ems.register(bus)
        bus.emit(EpisodeArchivedEvent(conversation=conv, episode=conv.last_episode))

        records = self.read_inbox(tmp_path, "C4")
        assert len(records) == 1
        assert records[0]["episode_id"] == conv.last_episode.episode_id
