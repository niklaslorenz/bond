"""Serialize plain-python structures (from ``BaseModel.model_dump``) to XML text.

Used by ``DefaultSystemMessageBuilder`` to render subsystem metadata payloads
into ``<content>`` sections of the system message.

Rules:
- dict keys become tag names, sanitized via :func:`sanitize_tag_name`
  (``snake_case`` → ``kebab-case``, invalid chars → ``-``)
- lists become repeated ``<item index="N">`` elements (matching the existing
  working-set style)
- str/int/float/bool become escaped text content
- ``None`` values are skipped entirely
"""

import re
from typing import Any
from xml.sax.saxutils import escape

_INVALID_TAG_CHARS = re.compile(r"[^a-zA-Z0-9._-]")


def sanitize_tag_name(name: str) -> str:
    """Turn an arbitrary string into a valid XML tag name.

    Lowercased for consistency with the existing sections (``<task-list>``,
    ``<working-set>``); ``task_list`` → ``task-list``, ``last_update`` →
    ``last-update``. Characters invalid in XML names become ``-``; if the
    result would start with a non-letter, ``item-`` is prepended; empty
    input → ``item``.
    """
    tag = _INVALID_TAG_CHARS.sub("-", name.replace("_", "-")).strip("-").lower()
    if not tag:
        return "item"
    if not tag[0].isalpha():
        tag = "item-" + tag
    return tag


def _render_value(tag: str, value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        inner = "".join(_render_value(sanitize_tag_name(k), v) for k, v in value.items())
        inner = inner or ""
        return f"<{tag}>{inner}</{tag}>"
    if isinstance(value, list):
        parts = []
        for i, v in enumerate(value):
            if isinstance(v, dict):
                # dict items: fields go directly inside <item index="N">
                inner = "".join(_render_value(sanitize_tag_name(k), x) for k, x in v.items())
            elif isinstance(v, list):
                inner = _render_value("item", v)[len("<item>") : -len("</item>")]
            else:
                inner = escape("true" if v is True else "false" if v is False else str(v))
            parts.append(f'<item index="{i}">{inner}</item>')
        return f"<{tag}>{''.join(parts)}</{tag}>"
    if isinstance(value, bool):
        text = "true" if value else "false"
    else:
        text = str(value)
    return f"<{tag}>{escape(text)}</{tag}>"


def dict_to_xml(data: dict[str, Any]) -> str:
    """Serialize a dict to XML text. Top-level keys become the root elements."""
    return "".join(_render_value(sanitize_tag_name(k), v) for k, v in data.items())
