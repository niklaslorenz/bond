import logging
from dataclasses import dataclass, field
from typing import Iterable, get_args

from bond.capabilities.types import SystemMessageMetadata, TextMetadata
from bond.conversation.conversation import Conversation
from bond.conversation.types import Turn
from bond.subsystems.ems.types import (
    EmsEntry,
    HistoryTurnsMetadata,
    SalienceAspect,
    SalienceTag,
)

TURN_ID_HAMMING_THRESHOLD = 8

logger = logging.getLogger(__name__)


def parse_turn_ids(raw: str) -> list[str]:
    """Split a comma-separated turn-id string; empty entries are dropped."""
    return [t.strip() for t in raw.split(",") if t.strip()]


def parse_salience(raw: str) -> dict[SalienceAspect, SalienceTag] | None:
    """Parse ``"importance=high, unexpectedness=low"`` into a salience dict.

    Returns ``None`` on any unknown aspect or tag.
    """
    salience: dict[SalienceAspect, SalienceTag] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        aspect, sep, tag = pair.partition("=")
        aspect, tag = aspect.strip(), tag.strip()
        if (
            not sep
            or aspect not in get_args(SalienceAspect)
            or tag not in get_args(SalienceTag)
        ):
            return None
        salience[aspect] = tag  # type: ignore[typeddict-item]
    return salience


def resolve_turn_ids(model_ids: Iterable[str], known_ids: Iterable[str]) -> list[str]:
    """Map model-provided turn ids to known turn ids.

    Exact matches pass through. Otherwise the closest known id by hamming
    distance over hex chars is accepted if the distance is
    ≤ ``TURN_ID_HAMMING_THRESHOLD`` (a few typos, not a different uuid);
    unmatched ids are dropped with a warning.
    """
    known = list(known_ids)
    resolved: list[str] = []
    for raw in model_ids:
        rid = raw.strip()
        if not rid:
            continue
        if rid in known:
            resolved.append(rid)
            continue
        best, best_dist = None, None
        for k in known:
            d = _hamming_hex(rid, k)
            if best_dist is None or d < best_dist:
                best, best_dist = k, d
        if (
            best is not None
            and best_dist is not None
            and best_dist <= TURN_ID_HAMMING_THRESHOLD
        ):
            resolved.append(best)
        else:
            logger.warning(
                f"Dropping unresolvable turn id {rid!r} "
                f"(closest known id distance {best_dist})"
            )
    return resolved


def _hamming_hex(a: str, b: str) -> int:
    """Hamming distance over hex chars; length difference counts as mismatch."""
    ha, hb = a.replace("-", ""), b.replace("-", "")
    return sum(x != y for x, y in zip(ha, hb)) + abs(len(ha) - len(hb))


@dataclass
class FreshTurns:
    """The turns not yet consolidated by EMS, starting at the consolidation pointer.

    The pointer may reference an older (even finished) episode — e.g. when EMS
    ran before summarization archived turns — so ``turns`` spans all episodes
    from the pointer onward, not just the last one.

    Attributes:
        turns: All turns after the pointer, across episodes.
        prefix_summary: Prefix summary of the first episode the turns come from —
            the conversation context preceding them.
        consolidated_turns: The turns of that first episode lying *before* the
            pointer (already consolidated); not part of ``turns`` but provided
            to extraction as extra context.
    """

    turns: list[Turn] = field(default_factory=list)
    prefix_summary: str | None = None
    consolidated_turns: list[Turn] = field(default_factory=list)


def get_fresh_turns(conversation: Conversation) -> FreshTurns:
    ems_meta = conversation.metadata.ems
    assert ems_meta is not None
    episodes = conversation.episodes  # lazy cache: only index access, never materialize
    num_episodes = len(episodes)
    if ems_meta.consolidation_pointer is None:
        ems_meta.consolidation_pointer = (num_episodes - 1, 0)
    cons_ep, cons_tn = ems_meta.consolidation_pointer
    cons_ep = min(cons_ep, num_episodes - 1)
    first = episodes[cons_ep]
    turns = list(first.turns[cons_tn:])
    # only episodes from the pointer onward are loaded
    for ep_idx in range(cons_ep + 1, num_episodes):
        turns.extend(episodes[ep_idx].turns)
    return FreshTurns(
        turns=turns,
        prefix_summary=first.prefix_summary,
        consolidated_turns=list(first.turns[:cons_tn]),
    )


def create_history_context(fresh: FreshTurns) -> list[SystemMessageMetadata]:
    """History context blocks for the EMS extraction calls (the task list /
    task updates blocks are added separately in ``system.py``):

    - ``previous-context``: prefix summary of the first episode the fresh
      turns come from (the conversation context preceding them).
    - ``history-turns``: the ids of the already-consolidated turns that are
      prepended to the turn list as history — the model must not extract
      from them again. Explicit ids (not a count) so the model can match
      them against the ``## Turn: <id>`` headings.
    """
    blocks: list[SystemMessageMetadata] = []
    if fresh.prefix_summary is not None:
        blocks.append(
            TextMetadata(
                title="previous-context",
                source="model generated",
                trust_level="imperfect",
                text=fresh.prefix_summary,
            )
        )
    if fresh.consolidated_turns:
        blocks.append(
            HistoryTurnsMetadata(
                title="history-turns",
                source="system-generated",
                trust_level="trusted",
                history_turn_ids=[t.turn_id for t in fresh.consolidated_turns],
            )
        )
    return blocks


def turn_order(entry: EmsEntry, turn_index: dict[str, int]) -> int:
    """Sort key: index of the earliest referenced turn; unknown/absent → last."""
    positions = [turn_index[t] for t in entry.turn_ids if t in turn_index]
    return min(positions) if positions else len(turn_index)
