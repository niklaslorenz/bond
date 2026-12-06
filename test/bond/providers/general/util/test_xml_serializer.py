"""Tests for the dict→XML serializer used for subsystem metadata payloads."""

from bond.providers.general.util.xml_serializer import dict_to_xml, sanitize_tag_name


class TestSanitizeTagName:
    def test_snake_case_becomes_kebab_case(self):
        assert sanitize_tag_name("task_list") == "task-list"
        assert sanitize_tag_name("last_update") == "last-update"

    def test_uppercase_is_lowercased(self):
        assert sanitize_tag_name("My Custom Section!") == "my-custom-section"

    def test_already_valid_name_unchanged(self):
        assert sanitize_tag_name("task-list") == "task-list"
        assert sanitize_tag_name("content") == "content"

    def test_invalid_chars_become_dashes(self):
        assert sanitize_tag_name("a b&c") == "a-b-c"

    def test_leading_digit_gets_prefix(self):
        assert sanitize_tag_name("2fa") == "item-2fa"

    def test_empty_becomes_item(self):
        assert sanitize_tag_name("") == "item"
        assert sanitize_tag_name("___") == "item"


class TestDictToXml:
    def test_scalar_values(self):
        assert dict_to_xml({"name": "ems", "count": 3}) == (
            "<name>ems</name><count>3</count>"
        )

    def test_boolean_serializes_as_json_style(self):
        assert dict_to_xml({"done": True, "flag": False}) == (
            "<done>true</done><flag>false</flag>"
        )

    def test_none_values_are_skipped(self):
        assert dict_to_xml({"a": None, "b": "x"}) == "<b>x</b>"

    def test_text_is_escaped(self):
        result = dict_to_xml({"desc": 'a < b & "c" > d'})
        assert result == "<desc>a &lt; b &amp; \"c\" &gt; d</desc>"

    def test_nested_dict(self):
        result = dict_to_xml({"task_list": {"count": 1}})
        assert result == "<task-list><count>1</count></task-list>"

    def test_list_becomes_indexed_items(self):
        result = dict_to_xml({"task_list": [{"description": "a"}, {"description": "b"}]})
        assert result == (
            '<task-list><item index="0"><description>a</description></item>'
            '<item index="1"><description>b</description></item></task-list>'
        )

    def test_list_of_scalars(self):
        assert dict_to_xml({"tags": ["x", "y"]}) == (
            '<tags><item index="0">x</item><item index="1">y</item></tags>'
        )

    def test_empty_dict(self):
        assert dict_to_xml({}) == ""

    def test_task_list_item_payload_shape(self):
        """End-to-end shape of an EMS task list payload as the builder sees it."""
        payload = {
            "task_list": [
                {
                    "id": "abc",
                    "description": "Do thing",
                    "status": "open",
                    "progress": None,
                    "last_update": "2024-01-01T00:00:00Z",
                }
            ]
        }
        result = dict_to_xml(payload)
        assert result == (
            '<task-list><item index="0">'
            "<id>abc</id>"
            "<description>Do thing</description>"
            "<status>open</status>"
            "<last-update>2024-01-01T00:00:00Z</last-update>"
            "</item></task-list>"
        )
