"""Tests for DefaultSystemMessageBuilder — a stateless, generic renderer.

``render_system_message(prompt, metadata)`` renders the prompt followed by
one XML section per metadata block: the block's ``title`` becomes the section
tag (sanitized) and all remaining fields become direct children via
``dict_to_xml``. No conversation state, no feature flags.
"""

from bond.capabilities.types import SystemMessageMetadata, TextMetadata
from bond.conversation.types import SystemMessage, TextChunk
from bond.providers.general.util.default_system_message_builder import (
    DefaultSystemMessageBuilder,
)


class NoteMetadata(SystemMessageMetadata):
    text: str


class ItemsMetadata(SystemMessageMetadata):
    items: list[dict]
    optional: str | None = None


def make_builder() -> DefaultSystemMessageBuilder:
    return DefaultSystemMessageBuilder()


def render_text(
    builder: DefaultSystemMessageBuilder,
    prompt: str | None,
    metadata: list[SystemMessageMetadata] | None = None,
) -> str | None:
    msg = builder.render_system_message(prompt, metadata)
    if msg is None:
        return None
    assert isinstance(msg, SystemMessage)
    return "".join(c.text for c in msg.content or [] if isinstance(c, TextChunk))


class TestPromptOnly:
    def test_prompt_only(self):
        text = render_text(make_builder(), "You are helpful.")
        assert text == "You are helpful."

    def test_no_prompt_no_metadata_returns_none(self):
        assert make_builder().render_system_message(None, None) is None
        assert make_builder().render_system_message(None, []) is None

    def test_empty_prompt_string_is_kept(self):
        # "" is a valid prompt; only None means "no prompt"
        text = render_text(make_builder(), "")
        assert text == ""


class TestSectionRendering:
    def test_section_wraps_payload_in_title_tag(self):
        block = NoteMetadata(
            title="my-note", source="test", trust_level="trusted", text="hello"
        )
        text = render_text(make_builder(), None, [block])
        assert text == (
            '<my-note>\n<source>test</source><trust-level>trusted</trust-level>'
            "<text>hello</text>\n</my-note>"
        )

    def test_title_is_sanitized_to_kebab_case(self):
        block = NoteMetadata(
            title="My Custom Title!", source="s", trust_level="t", text="x"
        )
        text = render_text(make_builder(), None, [block])
        assert text.startswith("<my-custom-title>\n")
        assert text.endswith("</my-custom-title>")

    def test_payload_text_is_escaped(self):
        block = NoteMetadata(
            title="n", source="s", trust_level="t", text="<b> & \"quotes\""
        )
        text = render_text(make_builder(), None, [block])
        # xml.sax.saxutils.escape escapes &, <, > (quotes pass through in text content)
        assert '<text>&lt;b&gt; &amp; "quotes"</text>' in text

    def test_header_fields_are_escaped_too(self):
        block = NoteMetadata(
            title="n", source="a<b", trust_level="t", text="x"
        )
        text = render_text(make_builder(), None, [block])
        assert "<source>a&lt;b</source>" in text

    def test_none_payload_fields_are_skipped(self):
        block = ItemsMetadata(
            title="items", source="s", trust_level="t", items=[], optional=None
        )
        text = render_text(make_builder(), None, [block])
        assert "<optional>" not in text
        assert "<items></items>" in text

    def test_list_payload_renders_indexed_items(self):
        block = ItemsMetadata(
            title="items",
            source="s",
            trust_level="t",
            items=[{"name": "a", "count": 1}, {"name": "b", "count": 2}],
        )
        text = render_text(make_builder(), None, [block])
        assert (
            '<items><item index="0"><name>a</name><count>1</count></item>'
            '<item index="1"><name>b</name><count>2</count></item></items>'
        ) in text

    def test_field_names_are_sanitized(self):
        # snake_case payload field -> kebab-case tag
        block = NoteMetadata(title="n", source="s", trust_level="t", text="x")
        text = render_text(make_builder(), None, [block])
        assert "<trust-level>" in text


class TestPromptAndMetadataCombination:
    def test_prompt_and_blocks_joined_with_blank_line(self):
        block = TextMetadata(
            title="previous-context",
            source="model generated",
            trust_level="imperfect",
            text="earlier talk",
        )
        text = render_text(make_builder(), "prompt text", [block])
        assert text is not None
        head, _, section = text.partition("\n\n")
        assert head == "prompt text"
        assert section.startswith("<previous-context>\n")
        assert "<text>earlier talk</text>" in section

    def test_multiple_blocks_keep_order_and_single_newline_separator(self):
        b1 = NoteMetadata(title="first", source="s", trust_level="t", text="1")
        b2 = NoteMetadata(title="second", source="s", trust_level="t", text="2")
        text = render_text(make_builder(), None, [b1, b2])
        assert text is not None
        first_end = text.index("</first>") + len("</first>")
        assert text[first_end : first_end + 1] == "\n"
        assert text[first_end + 1 :].startswith("<second>")

    def test_returns_system_message_with_text_chunk(self):
        msg = make_builder().render_system_message(
            "p",
            [NoteMetadata(title="n", source="s", trust_level="t", text="x")],
        )
        assert isinstance(msg, SystemMessage)
        assert msg.content is not None
        assert all(isinstance(c, TextChunk) for c in msg.content)
