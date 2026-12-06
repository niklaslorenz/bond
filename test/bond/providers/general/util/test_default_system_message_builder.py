"""Tests for bond.providers.general.util.default_system_message_builder module."""

from unittest.mock import MagicMock

from returns.result import Failure, Success

from bond.capabilities.types import SystemMessageMetadata
from bond.conversation.conversation import Conversation
from bond.conversation.types import SystemMessage, TextChunk
from bond.conversation.working_set import WorkingSet
from bond.conversation.working_set_item import TextItem
from bond.persona import PersonaConfig
from bond.providers.general.util.default_system_message_builder import (
    DefaultSystemMessageBuilder,
)
from bond.runtime import BondRuntime
from bond.skill import Skill, render_skill_md
from bond.subsystems.ems.task_list_item import TaskListItem

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def make_conversation_with_prefix_summary(
    prefix_summary: str | None = "Previous context summary",
) -> Conversation:
    """Create a conversation with a prefix summary on the last episode."""
    conv = Conversation()
    # Access last_episode to initialize it, then set prefix_summary
    episode = conv.last_episode
    episode.prefix_summary = prefix_summary
    return conv


def make_conversation_with_working_set(
    items: list[str] | None = None,
) -> Conversation:
    """Create a conversation with a working set containing text items."""
    conv = Conversation()
    working_set = WorkingSet()
    for item_text in items or ["Item 1", "Item 2"]:
        working_set.add_item(TextItem(text=item_text))
    conv.working_set = working_set
    return conv


class TaskListMetadata(SystemMessageMetadata):
    """Test-local subsystem metadata carrying a raw task list payload."""

    task_list: list[TaskListItem] = []


def make_task_list_items(items: list[tuple[str, bool]]) -> list[TaskListItem]:
    """Build task list items from (description, completed) tuples.

    Maps the old completed-flag semantics onto the new TaskStatus:
    completed=True -> "finished", completed=False -> "open".
    """
    return [
        TaskListItem(description=desc, status="finished" if done else "open")
        for desc, done in items
    ]


def make_task_list_metadata(
    items: list[tuple[str, bool]],
) -> TaskListMetadata:
    """Build the subsystem metadata entry a task-list subsystem would produce."""
    return TaskListMetadata(
        title="task-list",
        source="self-maintained",
        trust_level="imperfect",
        task_list=make_task_list_items(items),
    )


def make_full_conversation(
    prefix_summary: str | None = None,
    working_set_items: list[str] | None = None,
) -> Conversation:
    """Create a conversation with prefix summary and working set."""
    conv = make_conversation_with_prefix_summary(prefix_summary)
    if working_set_items is not None:
        conv.working_set = WorkingSet()
        for item_text in working_set_items:
            conv.working_set.add_item(TextItem(text=item_text))
    return conv


# ---------------------------------------------------------------------------
# DefaultSystemMessageBuilder - initialization
# ---------------------------------------------------------------------------


class TestDefaultSystemMessageBuilderInit:
    def test_default_parameters(self):
        builder = DefaultSystemMessageBuilder()
        assert builder._include_prefix_summary is False
        assert builder._include_working_set is False

    def test_include_prefix_summary(self):
        builder = DefaultSystemMessageBuilder(include_prefix_summary=True)
        assert builder._include_prefix_summary is True
        assert builder._include_working_set is False

    def test_include_working_set(self):
        builder = DefaultSystemMessageBuilder(include_working_set=True)
        assert builder._include_prefix_summary is False
        assert builder._include_working_set is True

    def test_all_parameters(self):
        builder = DefaultSystemMessageBuilder(
            include_prefix_summary=True,
            include_working_set=True,
        )
        assert builder._include_prefix_summary is True
        assert builder._include_working_set is True


# ---------------------------------------------------------------------------
# DefaultSystemMessageBuilder - basic behavior
# ---------------------------------------------------------------------------


class TestRenderSystemMessageBasic:
    def test_prompt_only_returns_system_message(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        assert isinstance(result, SystemMessage)
        assert result.role == "system"
        assert len(result.content) == 1
        assert isinstance(result.content[0], TextChunk)
        assert result.content[0].text == "You are helpful"

    def test_none_prompt_returns_none(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(conv, None)
        assert result is None

    def test_empty_prompt_returns_system_message(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(conv, "")
        assert result is not None
        assert result.content[0].text == ""

    def test_returns_system_message_type(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(conv, "prompt")
        assert isinstance(result, SystemMessage)


# ---------------------------------------------------------------------------
# DefaultSystemMessageBuilder - prefix summary
# ---------------------------------------------------------------------------


class TestRenderSystemMessagePrefixSummary:
    def test_include_prefix_summary_with_summary(self):
        builder = DefaultSystemMessageBuilder(include_prefix_summary=True)
        conv = make_conversation_with_prefix_summary("Previous context summary")
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        text = result.content[0].text
        assert "You are helpful" in text
        assert "<previous-context>" in text
        assert "Previous context summary" in text
        assert "</previous-context>" in text
        # Prompt should come first, then context
        assert text.index("You are helpful") < text.index("<previous-context>")

    def test_include_prefix_summary_without_summary(self):
        """If enabled but no prefix_summary, should just return prompt."""
        builder = DefaultSystemMessageBuilder(include_prefix_summary=True)
        conv = make_conversation_with_prefix_summary(None)
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        assert result.content[0].text == "You are helpful"

    def test_prefix_summary_without_prompt(self):
        """If enabled and has summary but no prompt, should return just context."""
        builder = DefaultSystemMessageBuilder(include_prefix_summary=True)
        conv = make_conversation_with_prefix_summary("Previous context")
        result = builder.render_system_message(conv, None)
        assert result is not None
        text = result.content[0].text
        assert "<previous-context>" in text
        assert "Previous context" in text

    def test_prefix_summary_disabled_ignores_summary(self):
        """If disabled, should ignore prefix_summary even if present."""
        builder = DefaultSystemMessageBuilder(include_prefix_summary=False)
        conv = make_conversation_with_prefix_summary("Previous context")
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        assert result.content[0].text == "You are helpful"

    def test_prefix_summary_includes_metadata(self):
        builder = DefaultSystemMessageBuilder(include_prefix_summary=True)
        conv = make_conversation_with_prefix_summary("Summary")
        result = builder.render_system_message(conv, "prompt")
        text = result.content[0].text
        assert "<reliability>imperfect</reliability>" in text
        assert "<source>model generated</source>" in text
        assert "<content>" in text


# ---------------------------------------------------------------------------
# DefaultSystemMessageBuilder - working set
# ---------------------------------------------------------------------------


class TestRenderSystemMessageWorkingSet:
    def test_include_working_set_with_items(self):
        builder = DefaultSystemMessageBuilder(include_working_set=True)
        conv = make_conversation_with_working_set(["Item 1", "Item 2"])
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        text = result.content[0].text
        assert "You are helpful" in text
        assert "<working-set>" in text
        assert "Item 1" in text
        assert "Item 2" in text
        assert "</working-set>" in text

    def test_include_working_set_without_working_set(self):
        """If enabled but no working_set, should just return prompt."""
        builder = DefaultSystemMessageBuilder(include_working_set=True)
        conv = Conversation()
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        assert result.content[0].text == "You are helpful"

    def test_include_working_set_empty(self):
        """If enabled but working set is empty, should just return prompt."""
        builder = DefaultSystemMessageBuilder(include_working_set=True)
        conv = Conversation()
        conv.working_set = WorkingSet()  # Empty working set
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        assert result.content[0].text == "You are helpful"

    def test_working_set_without_prompt(self):
        """If enabled and has items but no prompt, should return just context."""
        builder = DefaultSystemMessageBuilder(include_working_set=True)
        conv = make_conversation_with_working_set(["Item 1"])
        result = builder.render_system_message(conv, None)
        assert result is not None
        text = result.content[0].text
        assert "<working-set>" in text
        assert "Item 1" in text

    def test_working_set_disabled_ignores_items(self):
        """If disabled, should ignore working set even if present."""
        builder = DefaultSystemMessageBuilder(include_working_set=False)
        conv = make_conversation_with_working_set(["Item 1"])
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        assert result.content[0].text == "You are helpful"

    def test_working_set_includes_metadata(self):
        builder = DefaultSystemMessageBuilder(include_working_set=True)
        conv = make_conversation_with_working_set(["Item 1"])
        result = builder.render_system_message(conv, "prompt")
        text = result.content[0].text
        assert "<reliability>potentially outdated</reliability>" in text
        assert "<source>updated during summarization</source>" in text
        assert "<content>" in text

    def test_working_set_renders_items_with_index(self):
        builder = DefaultSystemMessageBuilder(include_working_set=True)
        conv = make_conversation_with_working_set(["First item", "Second item"])
        result = builder.render_system_message(conv, "prompt")
        text = result.content[0].text
        assert "<item index=0>" in text
        assert "<item index=1>" in text


# ---------------------------------------------------------------------------
# DefaultSystemMessageBuilder - subsystem metadata (task list via metadata)
# ---------------------------------------------------------------------------


class TestRenderSystemMessageTaskList:
    def test_task_list_metadata_with_items(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(
            conv,
            "You are helpful",
            subsystem_metadata=[
                make_task_list_metadata([("Task 1", False), ("Task 2", True)])
            ],
        )
        assert result is not None
        text = result.content[0].text
        assert "You are helpful" in text
        assert "<task-list>" in text
        assert "Task 1" in text
        assert "Task 2" in text
        assert "</task-list>" in text

    def test_no_metadata_renders_prompt_only(self):
        """Without subsystem metadata, nothing extra is rendered."""
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        assert result.content[0].text == "You are helpful"

    def test_empty_metadata_list_renders_prompt_only(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(
            conv, "You are helpful", subsystem_metadata=[]
        )
        assert result is not None
        assert result.content[0].text == "You are helpful"

    def test_task_list_metadata_without_prompt(self):
        """Metadata section renders even without a prompt."""
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(
            conv, None, subsystem_metadata=[make_task_list_metadata([("Task 1", False)])]
        )
        assert result is not None
        text = result.content[0].text
        assert "<task-list>" in text
        assert "Task 1" in text

    def test_task_list_includes_metadata_headers(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(
            conv, "prompt", subsystem_metadata=[make_task_list_metadata([("Task 1", False)])]
        )
        text = result.content[0].text
        assert "<reliability>imperfect</reliability>" in text
        assert "<source>self-maintained</source>" in text
        assert "<content>" in text

    def test_task_list_renders_payload_fields_as_xml(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(
            conv,
            "prompt",
            subsystem_metadata=[
                make_task_list_metadata(
                    [("Incomplete task", False), ("Complete task", True)]
                )
            ],
        )
        text = result.content[0].text
        # raw payload serialization: fields become XML elements, lists indexed items
        assert "<task-list>" in text
        assert '<item index="0">' in text
        assert "<description>Incomplete task</description>" in text
        assert "<status>open</status>" in text
        assert "<description>Complete task</description>" in text
        assert "<status>finished</status>" in text
        assert "<last-update>" in text
        assert "<id>" in text


# ---------------------------------------------------------------------------
# DefaultSystemMessageBuilder - combined context
# ---------------------------------------------------------------------------


class TestRenderSystemMessageCombined:
    def test_all_sections_combined(self):
        """Test that all context sections are combined correctly."""
        builder = DefaultSystemMessageBuilder(
            include_prefix_summary=True,
            include_working_set=True,
        )
        conv = make_full_conversation(
            prefix_summary="Previous context",
            working_set_items=["Working item"],
        )
        result = builder.render_system_message(
            conv,
            "You are helpful",
            subsystem_metadata=[make_task_list_metadata([("Task 1", False)])],
        )
        assert result is not None
        text = result.content[0].text

        # All sections should be present
        assert "You are helpful" in text
        assert "<working-set>" in text
        assert "Working item" in text
        assert "<task-list>" in text
        assert "Task 1" in text
        assert "<previous-context>" in text
        assert "Previous context" in text

        # Prompt should come first
        assert text.index("You are helpful") < text.index("<working-set>")
        assert text.index("You are helpful") < text.index("<task-list>")
        assert text.index("You are helpful") < text.index("<previous-context>")

    def test_section_order(self):
        """Test that sections appear in the correct order: working-set, task-list, previous-context."""
        builder = DefaultSystemMessageBuilder(
            include_prefix_summary=True,
            include_working_set=True,
        )
        conv = make_full_conversation(
            prefix_summary="Previous",
            working_set_items=["WS item"],
        )
        result = builder.render_system_message(
            conv,
            "prompt",
            subsystem_metadata=[make_task_list_metadata([("TL item", False)])],
        )
        text = result.content[0].text

        # Order: working-set, task-list, previous-context
        ws_idx = text.index("<working-set>")
        tl_idx = text.index("<task-list>")
        pc_idx = text.index("<previous-context>")
        assert ws_idx < tl_idx < pc_idx

    def test_prompt_and_context_separated_by_newlines(self):
        """Prompt and context should be separated by double newline."""
        builder = DefaultSystemMessageBuilder(include_prefix_summary=True)
        conv = make_conversation_with_prefix_summary("Summary")
        result = builder.render_system_message(conv, "You are helpful")
        text = result.content[0].text
        assert "You are helpful\n\n<previous-context>" in text

    def test_only_prompt_and_no_context_sections(self):
        """When no context is included, should just be the prompt."""
        builder = DefaultSystemMessageBuilder()
        conv = make_full_conversation()
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        assert result.content[0].text == "You are helpful"

    def test_no_prompt_and_no_context_returns_none(self):
        """When no prompt and no context sections are included, returns None."""
        builder = DefaultSystemMessageBuilder()
        conv = make_full_conversation()
        result = builder.render_system_message(conv, None)
        assert result is None

    def test_partial_context_without_prompt(self):
        """Test context sections without a prompt."""
        builder = DefaultSystemMessageBuilder(
            include_working_set=True,
        )
        conv = make_conversation_with_working_set(["WS item"])
        result = builder.render_system_message(
            conv,
            None,
            subsystem_metadata=[
                TaskListMetadata(
                    title="task-list",
                    source="self-maintained",
                    trust_level="imperfect",
                    task_list=[TaskListItem(description="TL item", status="open")],
                )
            ],
        )
        assert result is not None
        text = result.content[0].text
        assert "<working-set>" in text
        assert "<task-list>" in text
        # Should be joined with newline
        assert "</working-set>\n<task-list>" in text


# ---------------------------------------------------------------------------
# DefaultSystemMessageBuilder - edge cases
# ---------------------------------------------------------------------------


class TestDefaultSystemMessageBuilderEdgeCases:
    def test_empty_conversation_with_all_options(self):
        """Empty conversation with all options enabled and no prompt."""
        builder = DefaultSystemMessageBuilder(
            include_prefix_summary=True,
            include_working_set=True,
        )
        conv = Conversation()
        result = builder.render_system_message(conv, None)
        assert result is None

    def test_empty_conversation_with_prompt(self):
        """Empty conversation with all options enabled but with prompt."""
        builder = DefaultSystemMessageBuilder(
            include_prefix_summary=True,
            include_working_set=True,
        )
        conv = Conversation()
        result = builder.render_system_message(conv, "You are helpful")
        assert result is not None
        assert result.content[0].text == "You are helpful"

    def test_special_characters_in_prompt(self):
        """Test that special characters in prompt are preserved."""
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        prompt = 'You are a "helpful" <assistant> & friend'
        result = builder.render_system_message(conv, prompt)
        assert result is not None
        assert result.content[0].text == prompt

    def test_multiline_prompt(self):
        """Test that multiline prompts are preserved."""
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        prompt = "Line 1\nLine 2\nLine 3"
        result = builder.render_system_message(conv, prompt)
        assert result is not None
        assert result.content[0].text == prompt


# ---------------------------------------------------------------------------
# DefaultSystemMessageBuilder - skills
# ---------------------------------------------------------------------------

SKILL_PDF = Skill(
    name="pdf", description="PDF tools", instructions="Use pdf tools when asked."
)
SKILL_GIT = Skill(
    name="git", description="Git helpers", instructions="Use git helpers when asked."
)


def make_mock_runtime(
    skills: dict[str, Skill] | None = None,
    persona_config: PersonaConfig | None = None,
    persona_failure: str | None = None,
) -> MagicMock:
    """Mock BondRuntime serving the given skills / persona resolution."""
    runtime = MagicMock()
    skills = skills or {}
    runtime.get_skill.side_effect = lambda name: Success(skills[name])
    if persona_failure is not None:
        runtime.get_persona.return_value = Failure(persona_failure)
    else:
        runtime.get_persona.return_value = Success(
            persona_config
            or PersonaConfig(name="p", generation={}, available_skills=[])
        )
    return runtime


def make_persona_config(
    available_skills: list[str], active_skills: list[str] | None = None
) -> PersonaConfig:
    return PersonaConfig(
        name="p",
        generation={},
        available_skills=available_skills,
        active_skills=active_skills or [],
    )


class TestRenderSystemMessageSkillsInit:
    def test_include_skills_defaults_false(self):
        builder = DefaultSystemMessageBuilder()
        assert builder._include_skills is False
        assert builder._runtime is None

    def test_include_skills_and_runtime_stored(self):
        runtime = MagicMock()
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        assert builder._include_skills is True
        assert builder._runtime is runtime


class TestRenderSystemMessageAvailableSkills:
    def test_available_skills_from_conversation_list(self):
        runtime = make_mock_runtime({"pdf": SKILL_PDF, "git": SKILL_GIT})
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(available_skills=["pdf", "git"])

        result = builder.render_system_message(conv, "You are helpful")

        text = result.content[0].text
        assert "You are helpful" in text
        assert "<available-skills>" in text
        assert "- pdf: PDF tools" in text
        assert "- git: Git helpers" in text
        assert "</available-skills>" in text
        # active-skills must not be rendered when nothing is active
        assert "<active-skills>" not in text

    def test_available_skills_fall_back_to_persona(self):
        runtime = make_mock_runtime(
            {"pdf": SKILL_PDF}, persona_config=make_persona_config(["pdf"])
        )
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(persona="p")  # available_skills=None -> inherit persona

        result = builder.render_system_message(conv, "prompt")

        text = result.content[0].text
        assert "<available-skills>" in text
        assert "- pdf: PDF tools" in text
        runtime.get_persona.assert_called_once_with("p")

    def test_conversation_empty_list_suppresses_available_section(self):
        runtime = make_mock_runtime(
            {"pdf": SKILL_PDF}, persona_config=make_persona_config(["pdf"])
        )
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(persona="p", available_skills=[])

        result = builder.render_system_message(conv, "prompt")

        assert "<available-skills>" not in result.content[0].text

    def test_no_available_skills_renders_no_section(self):
        runtime = make_mock_runtime()
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation()

        result = builder.render_system_message(conv, "prompt")

        assert result.content[0].text == "prompt"

    def test_unknown_available_skill_is_skipped(self):
        runtime = make_mock_runtime({"pdf": SKILL_PDF})
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(available_skills=["ghost", "pdf"])

        result = builder.render_system_message(conv, "prompt")

        text = result.content[0].text
        assert "<available-skills>" in text
        assert "- pdf: PDF tools" in text
        assert "ghost" not in text

    def test_all_available_skills_unknown_renders_no_section(self):
        runtime = make_mock_runtime()
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(available_skills=["ghost"])

        result = builder.render_system_message(conv, "prompt")

        assert "<available-skills>" not in result.content[0].text

    def test_persona_resolution_failure_falls_back_leniently(self):
        runtime = make_mock_runtime(persona_failure="no such persona")
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(persona="missing", available_skills=["pdf"])
        runtime.get_skill.side_effect = lambda name: Success({"pdf": SKILL_PDF}[name])

        result = builder.render_system_message(conv, "prompt")

        # conversation list still wins; no crash
        text = result.content[0].text
        assert "- pdf: PDF tools" in text

    def test_persona_resolution_failure_without_conversation_list(self):
        runtime = make_mock_runtime(persona_failure="no such persona")
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(persona="missing")

        result = builder.render_system_message(conv, "prompt")

        assert result.content[0].text == "prompt"

    def test_no_persona_on_conversation_uses_empty_persona(self):
        runtime = make_mock_runtime()
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation()  # persona is None

        result = builder.render_system_message(conv, "prompt")

        assert result.content[0].text == "prompt"
        runtime.get_persona.assert_not_called()

    def test_runtime_fallback_to_singleton(self, monkeypatch):
        runtime = make_mock_runtime({"pdf": SKILL_PDF})
        get_instance = MagicMock(return_value=runtime)
        monkeypatch.setattr(BondRuntime, "get_instance", get_instance)
        builder = DefaultSystemMessageBuilder(include_skills=True)  # runtime=None
        conv = Conversation(available_skills=["pdf"])

        result = builder.render_system_message(conv, "prompt")

        get_instance.assert_called_once_with()
        assert "- pdf: PDF tools" in result.content[0].text


class TestRenderSystemMessageActiveSkills:
    def test_active_skills_render_full_content(self):
        runtime = make_mock_runtime({"pdf": SKILL_PDF})
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(available_skills=["pdf"], active_skills=["pdf"])

        result = builder.render_system_message(conv, "prompt")

        text = result.content[0].text
        assert "<active-skills>" in text
        assert render_skill_md(SKILL_PDF) in text
        assert "Use pdf tools when asked." in text
        assert "</active-skills>" in text
        assert "<available-skills>" in text

    def test_multiple_active_skills(self):
        runtime = make_mock_runtime({"pdf": SKILL_PDF, "git": SKILL_GIT})
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(
            available_skills=["pdf", "git"], active_skills=["pdf", "git"]
        )

        result = builder.render_system_message(conv, "prompt")

        text = result.content[0].text
        assert "Use pdf tools when asked." in text
        assert "Use git helpers when asked." in text

    def test_unknown_active_skill_is_skipped(self):
        runtime = make_mock_runtime({"pdf": SKILL_PDF})
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(
            available_skills=["ghost", "pdf"], active_skills=["ghost", "pdf"]
        )

        result = builder.render_system_message(conv, "prompt")

        text = result.content[0].text
        assert "<active-skills>" in text
        assert "Use pdf tools when asked." in text
        assert "ghost" not in text

    def test_all_active_skills_unknown_renders_no_section(self):
        runtime = make_mock_runtime()
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(available_skills=["ghost"], active_skills=["ghost"])

        result = builder.render_system_message(conv, "prompt")

        assert result.content[0].text == "prompt"

    def test_active_skills_inherited_from_persona_when_none(self):
        """conversation.active_skills=None inherits the persona's defaults."""
        runtime = make_mock_runtime(
            {"pdf": SKILL_PDF},
            persona_config=make_persona_config(["pdf"], active_skills=["pdf"]),
        )
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(persona="p")  # active_skills=None -> inherit

        result = builder.render_system_message(conv, "prompt")

        text = result.content[0].text
        assert "<active-skills>" in text
        assert "Use pdf tools when asked." in text

    def test_empty_active_list_suppresses_persona_defaults(self):
        runtime = make_mock_runtime(
            {"pdf": SKILL_PDF},
            persona_config=make_persona_config(["pdf"], active_skills=["pdf"]),
        )
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(persona="p", active_skills=[])  # explicit override

        result = builder.render_system_message(conv, "prompt")

        assert "<active-skills>" not in result.content[0].text


class TestRenderSystemMessageActiveAvailabilityInvariant:
    """active ⊆ available: active skills outside the effective available list
    are skipped (state can diverge e.g. on persona switch while inheriting)."""

    def test_active_skill_not_in_available_is_skipped(self):
        runtime = make_mock_runtime({"pdf": SKILL_PDF, "git": SKILL_GIT})
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        # git is loadable but not available -> must not be rendered as active
        conv = Conversation(available_skills=["pdf"], active_skills=["git", "pdf"])

        result = builder.render_system_message(conv, "prompt")

        text = result.content[0].text
        assert "<active-skills>" in text
        assert "Use pdf tools when asked." in text
        assert "Use git helpers when asked." not in text
        assert "git" not in text.split("<active-skills>")[1]

    def test_all_active_not_in_available_renders_no_section(self):
        runtime = make_mock_runtime({"git": SKILL_GIT})
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(available_skills=[], active_skills=["git"])

        result = builder.render_system_message(conv, "prompt")

        assert "<active-skills>" not in result.content[0].text

    def test_active_inherited_from_persona_available(self):
        runtime = make_mock_runtime(
            {"pdf": SKILL_PDF}, persona_config=make_persona_config(["pdf"])
        )
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(persona="p", active_skills=["pdf"])  # inherits available

        result = builder.render_system_message(conv, "prompt")

        text = result.content[0].text
        assert "Use pdf tools when asked." in text

    def test_persona_switch_divergence_is_filtered(self):
        # conversation inherits, but the *current* persona (resolved here)
        # has a different available list than what was active before
        runtime = make_mock_runtime(
            {"git": SKILL_GIT}, persona_config=make_persona_config(["git"])
        )
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(persona="p", active_skills=["pdf", "git"])

        result = builder.render_system_message(conv, "prompt")

        text = result.content[0].text
        assert "Use git helpers when asked." in text
        assert "pdf" not in text.split("<active-skills>")[1]

    def test_skills_disabled_ignores_everything(self):
        runtime = make_mock_runtime({"pdf": SKILL_PDF})
        builder = DefaultSystemMessageBuilder(include_skills=False, runtime=runtime)
        conv = Conversation(available_skills=["pdf"], active_skills=["pdf"])

        result = builder.render_system_message(conv, "prompt")

        assert result.content[0].text == "prompt"

    def test_skills_sections_without_prompt(self):
        runtime = make_mock_runtime({"pdf": SKILL_PDF})
        builder = DefaultSystemMessageBuilder(include_skills=True, runtime=runtime)
        conv = Conversation(available_skills=["pdf"], active_skills=["pdf"])

        result = builder.render_system_message(conv, None)

        assert result is not None
        text = result.content[0].text
        assert "<available-skills>" in text
        assert "<active-skills>" in text

    def test_skill_section_order(self):
        """Order: working-set, task-list, available-skills, active-skills, previous-context."""
        runtime = make_mock_runtime({"pdf": SKILL_PDF})
        builder = DefaultSystemMessageBuilder(
            include_prefix_summary=True,
            include_working_set=True,
            include_skills=True,
            runtime=runtime,
        )
        conv = make_full_conversation(
            prefix_summary="Previous",
            working_set_items=["WS item"],
        )
        conv.available_skills = ["pdf"]
        conv.active_skills = ["pdf"]

        result = builder.render_system_message(
            conv,
            "prompt",
            subsystem_metadata=[make_task_list_metadata([("TL item", False)])],
        )

        text = result.content[0].text
        ws_idx = text.index("<working-set>")
        tl_idx = text.index("<task-list>")
        av_idx = text.index("<available-skills>")
        ac_idx = text.index("<active-skills>")
        pc_idx = text.index("<previous-context>")
        assert ws_idx < tl_idx < av_idx < ac_idx < pc_idx


# ---------------------------------------------------------------------------
# DefaultSystemMessageBuilder - managed directories
# ---------------------------------------------------------------------------


def make_persona_config_with_dirs() -> PersonaConfig:
    return PersonaConfig(
        name="p",
        generation={},
        managed_directories=[
            {"name": "sandbox", "path": "/tmp/sandbox"},
            {"name": "archive", "path": "/tmp/archive", "read_only": True},
        ],
    )


class TestRenderSystemMessageManagedDirectories:
    def test_include_managed_directories_defaults_false(self):
        builder = DefaultSystemMessageBuilder()
        assert builder._include_managed_directories is False

    def test_section_rendered_with_dirs_and_flag_on(self):
        runtime = make_mock_runtime(persona_config=make_persona_config_with_dirs())
        builder = DefaultSystemMessageBuilder(
            include_managed_directories=True, runtime=runtime
        )
        conv = Conversation(persona="p")

        result = builder.render_system_message(conv, "prompt")

        text = result.content[0].text
        assert "prompt" in text
        assert "<managed-directories>" in text
        assert "- sandbox -> /tmp/sandbox (read-write)" in text
        assert "- archive -> /tmp/archive (read-only)" in text
        assert "</managed-directories>" in text

    def test_omitted_when_flag_off_even_with_dirs(self):
        runtime = make_mock_runtime(persona_config=make_persona_config_with_dirs())
        builder = DefaultSystemMessageBuilder(
            include_managed_directories=False, runtime=runtime
        )
        conv = Conversation(persona="p")

        result = builder.render_system_message(conv, "prompt")

        assert "<managed-directories>" not in result.content[0].text

    def test_omitted_when_no_dirs_even_with_flag_on(self):
        runtime = make_mock_runtime(
            persona_config=PersonaConfig(name="p", generation={})
        )
        builder = DefaultSystemMessageBuilder(
            include_managed_directories=True, runtime=runtime
        )
        conv = Conversation(persona="p")

        result = builder.render_system_message(conv, "prompt")

        assert "<managed-directories>" not in result.content[0].text

    def test_omitted_without_persona_on_conversation(self):
        runtime = make_mock_runtime(persona_config=make_persona_config_with_dirs())
        builder = DefaultSystemMessageBuilder(
            include_managed_directories=True, runtime=runtime
        )
        conv = Conversation()  # persona is None

        result = builder.render_system_message(conv, "prompt")

        assert "<managed-directories>" not in result.content[0].text
        runtime.get_persona.assert_not_called()

    def test_persona_resolution_failure_omits_section(self):
        runtime = make_mock_runtime(persona_failure="no such persona")
        builder = DefaultSystemMessageBuilder(
            include_managed_directories=True, runtime=runtime
        )
        conv = Conversation(persona="missing")

        result = builder.render_system_message(conv, "prompt")

        assert "<managed-directories>" not in result.content[0].text

    def test_section_without_prompt(self):
        runtime = make_mock_runtime(persona_config=make_persona_config_with_dirs())
        builder = DefaultSystemMessageBuilder(
            include_managed_directories=True, runtime=runtime
        )
        conv = Conversation(persona="p")

        result = builder.render_system_message(conv, None)

        assert result is not None
        assert "<managed-directories>" in result.content[0].text


# ---------------------------------------------------------------------------
# DefaultSystemMessageBuilder - generic subsystem metadata sections
# ---------------------------------------------------------------------------


class OtherMetadata(SystemMessageMetadata):
    note: str = ""
    count: int = 0


class TestRenderSystemMessageSubsystemMetadata:
    def test_multiple_metadata_sections_render_in_order(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(
            conv,
            "prompt",
            subsystem_metadata=[
                make_task_list_metadata([("Task 1", False)]),
                OtherMetadata(
                    title="other", source="test", trust_level="trusted", note="hi", count=2
                ),
            ],
        )
        text = result.content[0].text
        assert text.index("<task-list>") < text.index("<other>")
        assert "<note>hi</note>" in text
        assert "<count>2</count>" in text
        assert "<reliability>trusted</reliability>" in text

    def test_metadata_section_after_working_set_before_skills(self):
        runtime = make_mock_runtime({"pdf": SKILL_PDF})
        builder = DefaultSystemMessageBuilder(
            include_working_set=True, include_skills=True, runtime=runtime
        )
        conv = make_conversation_with_working_set(["WS item"])
        conv.available_skills = ["pdf"]
        result = builder.render_system_message(
            conv,
            "prompt",
            subsystem_metadata=[make_task_list_metadata([("T", False)])],
        )
        text = result.content[0].text
        assert (
            text.index("<working-set>")
            < text.index("<task-list>")
            < text.index("<available-skills>")
        )

    def test_payload_text_is_escaped(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(
            conv,
            "prompt",
            subsystem_metadata=[
                OtherMetadata(
                    title="other",
                    source="test",
                    trust_level="trusted",
                    note='a < b & "c"',
                )
            ],
        )
        text = result.content[0].text
        assert "<note>a &lt; b &amp; \"c\"</note>" in text
        assert "< b" not in text

    def test_header_fields_are_escaped(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(
            conv,
            "prompt",
            subsystem_metadata=[
                OtherMetadata(
                    title="other",
                    source="a<b",
                    trust_level="x&y",
                    note="n",
                )
            ],
        )
        text = result.content[0].text
        assert "<source>a&lt;b</source>" in text
        assert "<reliability>x&amp;y</reliability>" in text

    def test_title_is_sanitized_into_tag(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(
            conv,
            "prompt",
            subsystem_metadata=[
                OtherMetadata(
                    title="My Custom Section!",
                    source="test",
                    trust_level="trusted",
                    note="n",
                )
            ],
        )
        text = result.content[0].text
        assert "<my-custom-section>" in text
        assert "</my-custom-section>" in text

    def test_none_metadata_default_renders_no_section(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(conv, "prompt")
        assert result is not None
        assert result.content[0].text == "prompt"

    def test_metadata_only_no_prompt_returns_section(self):
        builder = DefaultSystemMessageBuilder()
        conv = Conversation()
        result = builder.render_system_message(
            conv, None, subsystem_metadata=[make_task_list_metadata([("T", False)])]
        )
        assert result is not None
        assert "<task-list>" in result.content[0].text
