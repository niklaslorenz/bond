"""Tests for bond.subsystems.ems.system (Ems)."""

from unittest.mock import MagicMock

import pytest
from returns.result import Failure, Success

from bond.capabilities.instruct import InstructResult
from bond.conversation.conversation import Conversation
from bond.conversation.types import (
    AssistantConversationMessage,
    AssistantMessage,
    TextChunk,
    Turn,
    UsageInfo,
    UserConversationMessage,
    UserMessage,
)
from bond.subsystems.base import Subsystem
from bond.subsystems.ems.system import (
    Ems,
    EmsOptions,
    EmsSystemMessageMetadata,
)
from bond.subsystems.ems.task_list_item import TaskListItem
from bond.subsystems.ems.types import EMSMetadata


def make_turn(text: str = "hi") -> Turn:
    return Turn(
        user_message=UserConversationMessage(
            message=UserMessage(content=[TextChunk(text=text)]), name="user"
        ),
        assistant_response=AssistantConversationMessage(
            message=AssistantMessage(content=[TextChunk(text="hello")]),
            name="assistant",
        ),
        usage=UsageInfo(completion_tokens=1, prompt_tokens=2, total_tokens=10),
    )


def make_ems_options() -> EmsOptions:
    return EmsOptions.model_validate(
        {
            "extract_tasks": {
                "prompt": "extract tasks",
                "model": "test-model",
                "model_options": {},
                "iterations": 1,
            }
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
        conv = make_conversation_with_task_list([("Task 1", "open"), ("Task 2", "finished")])
        md = make_subsystem().get_system_message_metadata(conv)
        assert isinstance(md, EmsSystemMessageMetadata)
        assert md.title == "task-list"
        assert md.source == "self-maintained"
        assert md.trust_level == "imperfect"
        assert [t.description for t in md.task_list] == ["Task 1", "Task 2"]
        assert [t.status for t in md.task_list] == ["open", "finished"]

    def test_metadata_payload_serializes_to_expected_xml_shape(self):
        """The raw payload must survive model_dump(mode="json") for the builder."""
        conv = make_conversation_with_task_list([("Task 1", "open")])
        md = make_subsystem().get_system_message_metadata(conv)
        assert md is not None
        payload = md.model_dump(mode="json", exclude={"title", "source", "trust_level"})
        assert set(payload.keys()) == {"task_list"}
        assert payload["task_list"][0]["description"] == "Task 1"
        assert payload["task_list"][0]["status"] == "open"
        assert "last_update" in payload["task_list"][0]
        assert "id" in payload["task_list"][0]


class TestEmsFromConfig:
    def test_from_config_builds_subsystem(self):
        runtime = MagicMock()
        provider = MagicMock()
        provider.instruct.return_value = MagicMock()
        runtime.get_provider.return_value = provider

        subsystem = Ems.from_config(
            {
                "type": "ems",
                "provider": "test-provider",
                "extract_tasks": {
                    "prompt": "p",
                    "model": "m",
                    "model_options": {},
                    "iterations": 2,
                },
            },
            runtime,
        )
        assert isinstance(subsystem, Ems)
        runtime.get_provider.assert_called_once_with("test-provider")
        assert subsystem._options.extract_tasks.iterations == 2

    def test_from_config_missing_provider_raises(self):
        with pytest.raises(ValueError, match="provider"):
            Ems.from_config(
                {
                    "type": "ems",
                    "extract_tasks": {
                        "prompt": "p",
                        "model": "m",
                        "model_options": {},
                        "iterations": 1,
                    },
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
                    "provider": "nope",
                    "extract_tasks": {
                        "prompt": "p",
                        "model": "m",
                        "model_options": {},
                        "iterations": 1,
                    },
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
                    "provider": "text-only",
                    "extract_tasks": {
                        "prompt": "p",
                        "model": "m",
                        "model_options": {},
                        "iterations": 1,
                    },
                },
                runtime,
            )

    def test_from_config_invalid_options_raises(self):
        with pytest.raises(Exception):
            Ems.from_config({"type": "ems", "provider": "x"}, MagicMock())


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
        assert call.kwargs["model"] == "test-model"
        assert call.kwargs["model_options"] == {}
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
