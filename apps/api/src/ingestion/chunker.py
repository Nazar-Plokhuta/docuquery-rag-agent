"""Structure-aware, token-bounded Markdown chunker for document ingestion.

Blind fixed-width token windows cut through tables, sentences and section
boundaries, which degrades both embedding quality and citation accuracy. This
chunker packs whole Markdown blocks instead and only falls back to finer cuts
when a block cannot fit into a chunk on its own.

Algorithm:
1. Normalise line endings (``\\r\\n`` / ``\\r`` -> ``\\n``) so carriage returns
   never leak into chunk text or ``section`` metadata.
2. Parse the text into blocks: ATX headings, fenced code, Markdown tables and
   paragraphs (separated by blank lines). Each block records the heading that
   is active where it starts.
3. Pack blocks greedily into chunks of at most ``chunk_size`` tokens
   (``cl100k_base``). A heading always opens a new chunk, so chunks never
   straddle sections; a block that fits into an empty chunk is never split.
4. A block larger than ``chunk_size`` is split into atoms on its natural
   boundaries (table rows, lines, sentences) and, as a last resort, into
   evenly sized token pieces. Only cuts *inside* such a block carry
   ``chunk_overlap`` tokens of trailing context into the next chunk; cuts on
   block boundaries are already semantically clean. Table rows that open a
   chunk are prefixed with the table's header rows so columns stay labelled.
5. A tiny trailing chunk of a section is merged into, or rebalanced with, its
   predecessor so no near-empty orphan chunks reach the index.
6. Each chunk's ``section`` is the heading covering the majority of its tokens,
   and its ID is ``{document_id}#c{chunk_index:04d}``.

Every chunk is a contiguous slice of the normalised text (plus the optional
table header prefix), so the stored content stays faithful to the source.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum

import tiktoken

from src.core.models import DocumentChunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# cl100k_base is used by text-embedding-3-small and GPT-4 family models.
_ENCODING_NAME: str = "cl100k_base"

# CommonMark ATX heading: the optional closing ``#`` run must follow whitespace,
# so headings such as ``Using C#`` keep their trailing hash.
_HEADING_RE: re.Pattern[str] = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_FENCE_RE: re.Pattern[str] = re.compile(r"^ {0,3}(```|~~~)")
_TABLE_ROW_RE: re.Pattern[str] = re.compile(r"^\s*\|")
_TABLE_SEPARATOR_RE: re.Pattern[str] = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
# Sentence boundary: terminal punctuation (optionally closed by a quote or
# bracket) followed by whitespace.
_SENTENCE_BREAK_RE: re.Pattern[str] = re.compile(r"(?<=[.!?…])[\"')\]»]*\s+")
_LINE_BREAK_RE: re.Pattern[str] = re.compile(r"\n")

# A trailing chunk with fewer fresh tokens than ``chunk_size // _TAIL_RATIO``
# is treated as an orphan and folded into its predecessor where possible.
_TAIL_RATIO: int = 8

# How many tokens back a forced mid-text cut may move to land on whitespace.
_SNAP_WINDOW_TOKENS: int = 8


# ---------------------------------------------------------------------------
# Internal structures
# ---------------------------------------------------------------------------


class _BlockKind(Enum):
    HEADING = "heading"
    CODE = "code"
    TABLE = "table"
    TEXT = "text"


@dataclass(frozen=True, slots=True)
class _Block:
    """A top-level Markdown block, addressed by character span."""

    kind: _BlockKind
    start: int
    end: int
    section: str


@dataclass(frozen=True, slots=True)
class _Atom:
    """The smallest unit the packer places into a chunk.

    Attributes:
        start: Inclusive character offset in the normalised text.
        end: Exclusive character offset in the normalised text.
        tokens: Token count of ``text[start:end]``.
        block_index: Index of the owning block; cuts between atoms of the same
            block are mid-block cuts and receive overlap.
        section: Heading active at the owning block.
        is_heading: Whether the atom is a heading line (carries no body content).
        prefix: Text restated before the atom when it opens a chunk (the
            header rows of a split table).
    """

    start: int
    end: int
    tokens: int
    block_index: int
    section: str
    is_heading: bool = False
    prefix: str = ""


@dataclass(slots=True)
class _Draft:
    """A chunk under construction: fresh atoms plus optional carried overlap."""

    atoms: list[_Atom]
    prefix: str = ""
    carry_start: int | None = None

    @property
    def start(self) -> int:
        return self.carry_start if self.carry_start is not None else self.atoms[0].start

    @property
    def end(self) -> int:
        return self.atoms[-1].end

    @property
    def has_body(self) -> bool:
        return any(not atom.is_heading for atom in self.atoms)

    def content(self, text: str) -> str:
        body = text[self.start : self.end]
        return f"{self.prefix}\n{body}" if self.prefix else body


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------


@dataclass
class TokenSlidingWindowChunker:
    """Splits a document into structure-aware, token-bounded ``DocumentChunk`` objects.

    The class name is kept for API stability; the overlapping token window now
    only applies inside blocks too large for a single chunk.

    Attributes:
        chunk_size: Hard maximum token count per chunk (default 400).
        chunk_overlap: Tokens of trailing context repeated after a cut inside an
            oversized block (default 50). Must be strictly less than ``chunk_size``.
    """

    chunk_size: int = 400
    chunk_overlap: int = 50
    # Populated in __post_init__; excluded from dataclass __repr__ for brevity.
    _encoding: tiktoken.Encoding = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less than "
                f"chunk_size ({self.chunk_size})."
            )
        self._encoding = tiktoken.get_encoding(_ENCODING_NAME)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_document(self, document_id: str, text: str) -> list[DocumentChunk]:
        """Split ``text`` into structure-aware, token-bounded ``DocumentChunk`` objects.

        Args:
            document_id: Unique identifier for the parent document
                (typically the source file stem).
            text: Full plain-text or Markdown document content.

        Returns:
            Ordered list of ``DocumentChunk`` instances.  Returns ``[]`` for
            empty or whitespace-only input without raising.
        """
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            return []

        blocks = _parse_blocks(text)
        groups = self._pack(text, blocks)
        for group in groups:
            self._rebalance_tail(text, group)

        chunks: list[DocumentChunk] = []
        for draft in (draft for group in groups for draft in group):
            content = draft.content(text)
            chunk_index = len(chunks)
            token_count = self._count(content)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document_id}#c{chunk_index:04d}",
                    document_id=document_id,
                    content=content,
                    metadata={
                        "document_id": document_id,
                        "section": _majority_section(draft.atoms),
                        "chunk_index": chunk_index,
                        "token_count": token_count,
                    },
                    token_count=token_count,
                )
            )

        logger.debug(
            "Chunked document %r → %d chunks (size=%d, overlap=%d).",
            document_id,
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks

    # ------------------------------------------------------------------
    # Packing
    # ------------------------------------------------------------------

    def _pack(self, text: str, blocks: list[_Block]) -> list[list[_Draft]]:
        """Greedily pack blocks into drafts, grouped by section.

        Returns:
            One list of drafts per run of chunks between heading-driven
            flushes; tail rebalancing never crosses group boundaries.
        """
        groups: list[list[_Draft]] = [[]]
        current: _Draft | None = None

        def finish() -> None:
            nonlocal current
            if current is not None:
                groups[-1].append(current)
                current = None

        for index, block in enumerate(blocks):
            if block.kind is _BlockKind.HEADING and current is not None and current.has_body:
                finish()
                groups.append([])

            whole = self._atom(text, block.start, block.end, index, block)
            if current is None:
                if whole.tokens <= self.chunk_size:
                    current = _Draft(atoms=[whole])
                    continue
            elif self._fits(text, current, whole):
                current.atoms.append(whole)
                continue
            elif whole.tokens <= self.chunk_size and current.has_body:
                # Keep the block intact (e.g. a whole table) by opening a new chunk.
                finish()
                current = _Draft(atoms=[whole])
                continue

            # Oversized block, or a heading-only draft that must not be
            # flushed as an orphan: split the block on its natural boundaries.
            for atom in self._atomize(text, block, index):
                if current is None:
                    current = self._open(text, atom, carry_from=None)
                elif self._fits(text, current, atom):
                    current.atoms.append(atom)
                else:
                    mid_block = current.atoms[-1].block_index == atom.block_index
                    previous = current
                    finish()
                    current = self._open(text, atom, carry_from=previous if mid_block else None)

        finish()
        return [group for group in groups if group]

    def _open(self, text: str, atom: _Atom, carry_from: _Draft | None) -> _Draft:
        """Start a draft on ``atom``, adding overlap and table prefix when they fit."""
        carry_start = self._carry_start(text, carry_from) if carry_from is not None else None
        candidates: list[_Draft] = []
        if carry_start is not None:
            carry_prefix = self._prefix_at(carry_from, carry_start) if carry_from else ""
            candidates.append(_Draft([atom], prefix=carry_prefix, carry_start=carry_start))
        if atom.prefix:
            candidates.append(_Draft([atom], prefix=atom.prefix))
        for candidate in candidates:
            if self._count(candidate.content(text)) <= self.chunk_size:
                return candidate
        return _Draft([atom])

    def _carry_start(self, text: str, draft: _Draft) -> int | None:
        """Return where the overlap carried from ``draft`` begins, if any.

        Whole trailing atoms (sentences, rows) are preferred so the overlap
        starts on a clean boundary; otherwise the last ``chunk_overlap`` tokens
        are carried verbatim.
        """
        if self.chunk_overlap == 0:
            return None
        end = draft.end
        for atom in draft.atoms:
            if (
                atom.start > draft.start
                and self._count(text[atom.start : end]) <= self.chunk_overlap
            ):
                return atom.start

        body = text[draft.start : end]
        tokens = self._encoding.encode(body)
        if len(tokens) <= self.chunk_overlap:
            return None
        tail_bytes = sum(
            len(self._encoding.decode_single_token_bytes(token))
            for token in tokens[-self.chunk_overlap :]
        )
        body_bytes = body.encode("utf-8")
        # Decoding with ``ignore`` snaps a boundary that falls inside a
        # multi-byte character back to that character's start.
        head = body_bytes[: len(body_bytes) - tail_bytes].decode("utf-8", errors="ignore")
        return draft.start + _next_word_start(body, len(head))

    @staticmethod
    def _prefix_at(draft: _Draft, offset: int) -> str:
        """Return the table prefix of the atom in ``draft`` containing ``offset``."""
        for atom in draft.atoms:
            if atom.start <= offset < atom.end:
                return atom.prefix
        return ""

    def _rebalance_tail(self, text: str, group: list[_Draft]) -> None:
        """Fold an orphan tail chunk into its predecessor, or rebalance the pair."""
        if len(group) < 2:
            return
        prev, tail = group[-2], group[-1]
        min_tail = max(1, self.chunk_size // _TAIL_RATIO)
        if self._count(text[tail.atoms[0].start : tail.end]) >= min_tail:
            return

        merged = _Draft(prev.atoms + tail.atoms, prefix=prev.prefix, carry_start=prev.carry_start)
        if self._count(merged.content(text)) <= self.chunk_size:
            group[-2:] = [merged]
            return

        # Shift trailing atoms of the predecessor into the tail until the tail
        # is no longer an orphan; the predecessor must keep body content.
        kept, moved = list(prev.atoms), list(tail.atoms)
        while True:
            if len(kept) < 2 or not any(not atom.is_heading for atom in kept[:-1]):
                break
            if self._count(text[moved[0].start : moved[-1].end]) >= min_tail:
                break
            candidate = self._open(text, kept[-1], carry_from=None)
            candidate.atoms.extend(moved)
            if self._count(candidate.content(text)) > self.chunk_size:
                break
            moved.insert(0, kept.pop())
        if len(moved) == len(tail.atoms):
            return
        rebuilt_tail = self._open(text, moved[0], carry_from=None)
        rebuilt_tail.atoms.extend(moved[1:])
        group[-2:] = [
            _Draft(kept, prefix=prev.prefix, carry_start=prev.carry_start),
            rebuilt_tail,
        ]

    def _fits(self, text: str, draft: _Draft, atom: _Atom) -> bool:
        candidate = _Draft([*draft.atoms, atom], prefix=draft.prefix, carry_start=draft.carry_start)
        return self._count(candidate.content(text)) <= self.chunk_size

    # ------------------------------------------------------------------
    # Atomisation
    # ------------------------------------------------------------------

    def _atomize(self, text: str, block: _Block, index: int) -> Iterator[_Atom]:
        """Split a block into atoms that each fit into a chunk."""
        if block.kind is _BlockKind.TABLE:
            yield from self._table_atoms(text, block, index)
            return
        if block.kind is _BlockKind.TEXT:
            for line_start, line_end in _split_span(text, block.start, block.end, _LINE_BREAK_RE):
                for start, end in _split_span(text, line_start, line_end, _SENTENCE_BREAK_RE):
                    yield from self._bounded_atoms(text, start, end, index, block)
            return
        # Code and headings: lines are the only safe boundary.
        for start, end in _split_span(text, block.start, block.end, _LINE_BREAK_RE):
            yield from self._bounded_atoms(text, start, end, index, block)

    def _table_atoms(self, text: str, block: _Block, index: int) -> Iterator[_Atom]:
        """Yield the header rows as one atom and every body row with that header as prefix."""
        rows = list(_split_span(text, block.start, block.end, _LINE_BREAK_RE))
        header_rows = 2 if len(rows) > 1 and _TABLE_SEPARATOR_RE.match(text[slice(*rows[1])]) else 1
        header_end = rows[header_rows - 1][1]
        header = text[block.start : header_end]
        yield from self._bounded_atoms(text, block.start, header_end, index, block)
        for start, end in rows[header_rows:]:
            yield from self._bounded_atoms(text, start, end, index, block, prefix=header)

    def _bounded_atoms(
        self,
        text: str,
        start: int,
        end: int,
        index: int,
        block: _Block,
        prefix: str = "",
    ) -> Iterator[_Atom]:
        """Yield the span as one atom, or as even token pieces if it is oversized.

        Pieces are capped at ``chunk_size - chunk_overlap`` so a piece plus the
        carried overlap still fits, and are evenly sized so the last piece is
        never a tiny remainder.
        """
        tokens = self._encoding.encode(text[start:end])
        if len(tokens) <= self.chunk_size:
            yield self._atom(text, start, end, index, block, prefix=prefix, tokens=len(tokens))
            return

        limit = self.chunk_size - self.chunk_overlap
        boundaries = _token_char_boundaries(self._encoding, text[start:end], tokens)
        pieces = math.ceil(len(tokens) / limit)
        segment = text[start:end]
        while True:
            cuts = [0]
            for i in range(1, pieces):
                ideal = round(i * len(tokens) / pieces)
                cuts.append(boundaries[_snap_to_space(segment, boundaries, ideal, cuts[-1])])
            cuts.append(len(segment))
            spans = [(start + a, start + b) for a, b in zip(cuts, cuts[1:], strict=False) if b > a]
            counts = [self._count(text[a:b]) for a, b in spans]
            if max(counts) <= limit or pieces >= len(tokens):
                break
            pieces += 1
        for (a, b), count in zip(spans, counts, strict=True):
            yield self._atom(text, a, b, index, block, prefix=prefix, tokens=count)

    def _atom(
        self,
        text: str,
        start: int,
        end: int,
        index: int,
        block: _Block,
        prefix: str = "",
        tokens: int | None = None,
    ) -> _Atom:
        return _Atom(
            start=start,
            end=end,
            tokens=self._count(text[start:end]) if tokens is None else tokens,
            block_index=index,
            section=block.section,
            is_heading=block.kind is _BlockKind.HEADING,
            prefix=prefix,
        )

    def _count(self, text: str) -> int:
        return len(self._encoding.encode(text))


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _parse_blocks(text: str) -> list[_Block]:
    """Segment normalised Markdown into heading, code, table and text blocks.

    Blank lines delimit paragraphs and tables, except inside fenced code,
    which is kept as a single block up to its closing fence (or end of text).
    """
    blocks: list[_Block] = []
    section = ""
    kind: _BlockKind | None = None
    block_start = block_end = 0
    fence: str | None = None

    def close() -> None:
        nonlocal kind
        if kind is not None:
            blocks.append(_Block(kind, block_start, block_end, section_at_open))
            kind = None

    section_at_open = ""
    offset = 0
    for line in text.split("\n"):
        line_start, line_end = offset, offset + len(line)
        offset = line_end + 1

        if fence is not None:
            block_end = line_end
            if line.lstrip().startswith(fence):
                fence = None
                close()
            continue

        fence_match = _FENCE_RE.match(line)
        heading_match = _HEADING_RE.match(line)
        if not line.strip():
            close()
            continue
        if fence_match:
            close()
            fence = fence_match.group(1)
            kind, block_start, block_end, section_at_open = (
                _BlockKind.CODE,
                line_start,
                line_end,
                section,
            )
            continue
        if heading_match:
            close()
            section = heading_match.group(1).strip()
            blocks.append(_Block(_BlockKind.HEADING, line_start, line_end, section))
            continue

        line_kind = _BlockKind.TABLE if _TABLE_ROW_RE.match(line) else _BlockKind.TEXT
        if kind is not line_kind:
            close()
            kind, block_start, section_at_open = line_kind, line_start, section
        block_end = line_end

    close()
    return blocks


def _split_span(
    text: str, start: int, end: int, pattern: re.Pattern[str]
) -> Iterator[tuple[int, int]]:
    """Yield whitespace-trimmed sub-spans of ``text[start:end]`` separated by ``pattern``."""
    cursor = start
    for match in pattern.finditer(text, start, end):
        yield from _trimmed(text, cursor, match.start())
        cursor = match.end()
    yield from _trimmed(text, cursor, end)


def _trimmed(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        yield start, end


def _token_char_boundaries(
    encoding: tiktoken.Encoding, segment: str, tokens: list[int]
) -> list[int]:
    """Map every token boundary of ``segment`` to a character offset.

    A token may end inside a multi-byte UTF-8 character (common for Cyrillic
    and CJK); such boundaries snap back to the start of that character.
    """
    char_at_byte: list[int] = []
    for char_index, char in enumerate(segment):
        char_at_byte.extend([char_index] * len(char.encode("utf-8")))
    char_at_byte.append(len(segment))

    boundaries = [0]
    byte_offset = 0
    for token in tokens:
        byte_offset += len(encoding.decode_single_token_bytes(token))
        boundaries.append(char_at_byte[byte_offset])
    return boundaries


def _snap_to_space(segment: str, boundaries: list[int], ideal: int, floor: int) -> int:
    """Move a token cut back to the nearest boundary that falls on whitespace.

    Searching only a few tokens back keeps pieces evenly sized while avoiding
    cuts through the middle of a word. Falls back to ``ideal`` when no
    whitespace boundary lies in range (e.g. a long URL or base64 run).

    Returns:
        Index into ``boundaries`` of the chosen cut.
    """
    for index in range(ideal, max(ideal - _SNAP_WINDOW_TOKENS, 0), -1):
        offset = boundaries[index]
        if offset <= floor:
            break
        if offset < len(segment) and segment[offset].isspace():
            return index
    return ideal


def _next_word_start(body: str, offset: int) -> int:
    """Advance ``offset`` to the start of the next whole word, if one follows.

    Keeps the carried overlap from opening on a word fragment; the overlap
    shrinks by at most one word.
    """
    if offset == 0 or body[offset - 1].isspace():
        return offset
    cursor = offset
    while cursor < len(body) and not body[cursor].isspace():
        cursor += 1
    while cursor < len(body) and body[cursor].isspace():
        cursor += 1
    return cursor if cursor < len(body) else offset


def _majority_section(atoms: list[_Atom]) -> str:
    """Return the section covering most of the atoms' tokens (earliest wins ties)."""
    weights: dict[str, int] = {}
    for atom in atoms:
        weights[atom.section] = weights.get(atom.section, 0) + atom.tokens
    return max(weights, key=lambda section: weights[section])
