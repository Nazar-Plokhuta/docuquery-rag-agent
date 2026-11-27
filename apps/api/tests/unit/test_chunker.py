"""Unit tests for TokenSlidingWindowChunker.

Validates:
- Chunk ID format and sequential ordering.
- Token-size boundary adherence (no chunk exceeds chunk_size).
- Overlap correctness between adjacent chunks.
- Markdown section header capture in metadata, including parent-heading
  inheritance at chunk starts.
- Structure awareness: CRLF normalisation, intact tables and code fences,
  header-prefixed table splits, and no orphan tail chunks.
- Graceful handling of empty / sub-threshold documents.
- Agreement between ``chunk.token_count`` and ``chunk.metadata["token_count"]``.
- ValueError on invalid overlap configuration.
"""

from __future__ import annotations

import re

import pytest
import tiktoken

from src.ingestion.chunker import TokenSlidingWindowChunker

_ENC: tiktoken.Encoding = tiktoken.get_encoding("cl100k_base")


def _token_count(text: str) -> int:
    """Return the cl100k_base token count of ``text``."""
    return len(_ENC.encode(text))


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_chunker(chunk_size: int = 100, chunk_overlap: int = 20) -> TokenSlidingWindowChunker:
    return TokenSlidingWindowChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _long_text(n_words: int = 300) -> str:
    """Generate a simple space-separated word sequence for deterministic tests."""
    return " ".join(f"word{i}" for i in range(n_words))


# ---------------------------------------------------------------------------
# Chunk ID format
# ---------------------------------------------------------------------------


class TestChunkIdFormat:
    def test_ids_match_pattern(self) -> None:
        """Chunk IDs must follow ``{document_id}#c{index:04d}``."""
        chunker = _make_chunker()
        chunks = chunker.chunk_document("doc-001", _long_text())
        pattern = re.compile(r"^doc-001#c\d{4}$")
        for chunk in chunks:
            assert pattern.match(chunk.chunk_id), (
                f"ID {chunk.chunk_id!r} does not match expected pattern."
            )

    def test_ids_are_zero_based_and_sequential(self) -> None:
        """Chunk indices must start at 0 and increment by 1 with no gaps."""
        chunker = _make_chunker()
        chunks = chunker.chunk_document("seq-doc", _long_text())
        for expected_idx, chunk in enumerate(chunks):
            assert chunk.chunk_id == f"seq-doc#c{expected_idx:04d}", (
                f"Expected seq-doc#c{expected_idx:04d}, got {chunk.chunk_id!r}."
            )

    def test_document_id_embedded_in_chunk_id(self) -> None:
        """The document ID prefix must match exactly the supplied ``document_id``."""
        chunker = _make_chunker()
        doc_id = "annual-report-2026"
        chunks = chunker.chunk_document(doc_id, _long_text())
        assert all(c.chunk_id.startswith(f"{doc_id}#c") for c in chunks)


# ---------------------------------------------------------------------------
# Chunk size boundary
# ---------------------------------------------------------------------------


class TestChunkSizeBoundary:
    def test_no_chunk_exceeds_chunk_size(self) -> None:
        """Every chunk's token_count must be ≤ configured chunk_size."""
        chunk_size = 80
        chunker = TokenSlidingWindowChunker(chunk_size=chunk_size, chunk_overlap=15)
        text = "The quick brown fox jumps over the lazy dog. " * 100

        for chunk in chunker.chunk_document("size-test", text):
            assert chunk.token_count <= chunk_size, (
                f"Chunk {chunk.chunk_id} has {chunk.token_count} tokens; limit is {chunk_size}."
            )

    def test_token_count_matches_actual_encoding(self) -> None:
        """``chunk.token_count`` must equal tiktoken's count of the chunk text."""
        chunker = _make_chunker(chunk_size=80, chunk_overlap=10)
        for chunk in chunker.chunk_document("encode-check", _long_text()):
            actual = _token_count(chunk.content)
            assert chunk.token_count == actual, (
                f"Declared token_count={chunk.token_count} but tiktoken says {actual}."
            )


# ---------------------------------------------------------------------------
# Overlap correctness
# ---------------------------------------------------------------------------


class TestChunkOverlap:
    """Overlap applies to cuts inside a block too large for one chunk."""

    @staticmethod
    def _shared_suffix_tokens(prev: str, nxt: str) -> int:
        """Token length of the longest suffix of ``prev`` that opens ``nxt``."""
        for size in range(min(len(prev), len(nxt)), 0, -1):
            if nxt.startswith(prev[-size:].lstrip()) and prev[-size:].strip():
                return _token_count(prev[-size:].lstrip())
        return 0

    @pytest.mark.parametrize(
        ("chunk_size", "chunk_overlap", "n_words"), [(60, 12, 400), (60, 10, 500)]
    )
    def test_adjacent_chunks_share_about_overlap_tokens(
        self, chunk_size: int, chunk_overlap: int, n_words: int
    ) -> None:
        """Each chunk must open with ≈ ``chunk_overlap`` tokens from its predecessor's tail."""
        chunker = TokenSlidingWindowChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = chunker.chunk_document("overlap-test", _long_text(n_words))

        assert len(chunks) >= 2, "Need at least 2 chunks to verify overlap."
        for prev, nxt in zip(chunks, chunks[1:], strict=False):
            shared = self._shared_suffix_tokens(prev.content, nxt.content)
            # Snapping the overlap to a word start may drop one partial word.
            assert chunk_overlap - 4 <= shared <= chunk_overlap, (
                f"{prev.chunk_id} -> {nxt.chunk_id}: shared={shared}, overlap={chunk_overlap}."
            )

    def test_no_overlap_across_paragraph_boundaries(self) -> None:
        """A cut on a paragraph boundary is clean, so no text is repeated."""
        chunker = _make_chunker(chunk_size=40, chunk_overlap=10)
        paragraphs = [f"Paragraph {i} " + "filler words here. " * 5 for i in range(6)]
        chunks = chunker.chunk_document("paras", "\n\n".join(p.strip() for p in paragraphs))

        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.content.startswith("Paragraph"), chunk.content

    def test_overlap_snaps_to_word_start(self) -> None:
        """Carried overlap must not open on a word fragment."""
        chunker = _make_chunker(chunk_size=60, chunk_overlap=10)
        words = {"Привіт", "світ"}
        for chunk in chunker.chunk_document("uk", "Привіт світ " * 80):
            assert chunk.content.split()[0] in words, chunk.content[:20]


# ---------------------------------------------------------------------------
# Metadata — section headers
# ---------------------------------------------------------------------------


class TestMarkdownSectionMetadata:
    def test_first_chunk_captures_h2_section(self) -> None:
        """Chunks following an H2 heading must record its text as ``section``."""
        chunker = _make_chunker(chunk_size=60, chunk_overlap=5)
        text = "## Introduction\n" + "Content sentence. " * 40
        chunks = chunker.chunk_document("md-doc", text)

        # The first chunk starts after the Introduction heading.
        assert chunks[0].metadata.get("section") == "Introduction", (
            f"Expected section='Introduction', got {chunks[0].metadata.get('section')!r}."
        )

    def test_section_transitions_across_chunks(self) -> None:
        """Chunks must reflect the section heading that precedes them."""
        chunker = _make_chunker(chunk_size=40, chunk_overlap=5)
        intro_body = "Intro sentence. " * 10
        methods_body = "Methods sentence. " * 10
        text = "## Introduction\n" + intro_body + "\n## Methods\n" + methods_body
        chunks = chunker.chunk_document("sections-doc", text)

        # At least some chunks should be in 'Methods' after the heading.
        sections = {c.metadata.get("section") for c in chunks}
        assert "Methods" in sections, (
            f"Expected 'Methods' section to appear in metadata; got {sections!r}."
        )

    def test_no_heading_yields_empty_section(self) -> None:
        """Documents without headings should have ``section=''`` on every chunk."""
        chunker = _make_chunker(chunk_size=60, chunk_overlap=5)
        text = "Plain paragraph. " * 100
        chunks = chunker.chunk_document("no-heading", text)

        for chunk in chunks:
            assert chunk.metadata.get("section") == "", (
                f"Expected empty section, got {chunk.metadata.get('section')!r}."
            )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_string_returns_empty_list(self) -> None:
        """Empty input must return an empty list without raising."""
        assert _make_chunker().chunk_document("empty", "") == []

    def test_whitespace_only_returns_empty_list(self) -> None:
        """Whitespace-only input must return an empty list without raising."""
        assert _make_chunker().chunk_document("ws", "   \n\t  ") == []

    def test_short_document_yields_single_chunk(self) -> None:
        """A document shorter than ``chunk_size`` must produce exactly one chunk."""
        chunker = TokenSlidingWindowChunker(chunk_size=400, chunk_overlap=50)
        chunks = chunker.chunk_document("short", "Hello world.")
        assert len(chunks) == 1
        assert chunks[0].chunk_id == "short#c0000"

    def test_document_exactly_chunk_size_yields_single_chunk(self) -> None:
        """A document of exactly ``chunk_size`` tokens must produce one chunk."""
        chunk_size = 50
        chunker = TokenSlidingWindowChunker(chunk_size=chunk_size, chunk_overlap=5)
        # Construct text that tokenises to exactly ``chunk_size`` tokens.
        tokens = list(range(chunk_size))
        text = _ENC.decode(tokens)
        chunks = chunker.chunk_document("exact", text)
        assert len(chunks) == 1

    def test_invalid_overlap_raises_value_error(self) -> None:
        """``chunk_overlap >= chunk_size`` must raise ``ValueError`` on construction."""
        with pytest.raises(ValueError, match="chunk_overlap"):
            TokenSlidingWindowChunker(chunk_size=50, chunk_overlap=50)

    def test_overlap_greater_than_size_raises_value_error(self) -> None:
        """``chunk_overlap > chunk_size`` must also raise ``ValueError``."""
        with pytest.raises(ValueError, match="chunk_overlap"):
            TokenSlidingWindowChunker(chunk_size=50, chunk_overlap=60)


# ---------------------------------------------------------------------------
# Metadata field consistency
# ---------------------------------------------------------------------------


class TestMetadataConsistency:
    def test_token_count_agrees_between_field_and_metadata(self) -> None:
        """``chunk.token_count`` and ``chunk.metadata['token_count']`` must agree."""
        chunker = _make_chunker(chunk_size=80, chunk_overlap=10)
        for chunk in chunker.chunk_document("meta-check", _long_text()):
            assert chunk.token_count == chunk.metadata["token_count"], (
                f"Mismatch on {chunk.chunk_id}: field={chunk.token_count}, "
                f"metadata={chunk.metadata['token_count']}."
            )

    def test_chunk_index_in_metadata_matches_id(self) -> None:
        """``metadata['chunk_index']`` must equal the numeric suffix in ``chunk_id``."""
        chunker = _make_chunker()
        for chunk in chunker.chunk_document("idx-check", _long_text()):
            suffix = int(chunk.chunk_id.split("#c")[1])
            assert chunk.metadata["chunk_index"] == suffix, (
                f"chunk_id={chunk.chunk_id!r} but metadata chunk_index="
                f"{chunk.metadata['chunk_index']}."
            )

    def test_document_id_in_metadata_matches_argument(self) -> None:
        """``metadata['document_id']`` must equal the ``document_id`` argument."""
        doc_id = "my-document"
        chunker = _make_chunker()
        for chunk in chunker.chunk_document(doc_id, _long_text()):
            assert chunk.metadata["document_id"] == doc_id


# ---------------------------------------------------------------------------
# Structure awareness
# ---------------------------------------------------------------------------


_TABLE = "| Plan | Price | Credit |\n|---|---|---|\n| Basic | 10 | 5% |\n| Pro | 50 | 10% |"


class TestLineEndingNormalisation:
    @pytest.mark.parametrize("newline", ["\r\n", "\r"])
    def test_carriage_returns_never_leak(self, newline: str) -> None:
        """CRLF and bare CR must not appear in chunk text or section metadata."""
        text = newline.join(
            ["## Service Credits", "Credits apply monthly.", "", "## Refunds", "None."]
        )
        chunks = _make_chunker(chunk_size=20, chunk_overlap=5).chunk_document("crlf", text)

        assert {c.metadata["section"] for c in chunks} == {"Service Credits", "Refunds"}
        for chunk in chunks:
            assert "\r" not in chunk.content
            assert "\r" not in chunk.metadata["section"]


class TestTablePreservation:
    def test_table_that_fits_is_never_split(self) -> None:
        """A table that fits in one chunk must land whole in exactly one chunk."""
        chunker = _make_chunker(chunk_size=60, chunk_overlap=10)
        lead = "Lead sentence about plans. " * 6
        text = f"## Pricing\n{lead}\n\n{_TABLE}\n\nTrailing note."
        chunks = chunker.chunk_document("table", text)

        holders = [c for c in chunks if "| Basic |" in c.content or "| Pro |" in c.content]
        assert len(holders) == 1
        assert _TABLE in holders[0].content
        assert holders[0].metadata["section"] == "Pricing"

    def test_oversized_table_splits_on_rows_with_header_repeated(self) -> None:
        """Every piece of a split table must restate the header and keep rows whole."""
        rows = "\n".join(f"| row{i} | value {i} |" for i in range(40))
        header = "| Key | Value |\n|---|---|"
        chunker = _make_chunker(chunk_size=60, chunk_overlap=10)
        chunks = chunker.chunk_document("big-table", f"{header}\n{rows}")

        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.token_count <= 60
            assert chunk.content.startswith(header)
            for line in chunk.content.split("\n"):
                assert line.startswith("|") and line.endswith("|"), line

    def test_fenced_code_with_blank_lines_stays_one_block(self) -> None:
        """Blank lines inside a code fence must not split it."""
        code = "```python\ndef a() -> int:\n    return 1\n\n\ndef b() -> int:\n    return 2\n```"
        text = "Intro paragraph. " * 8 + "\n\n" + code
        chunks = _make_chunker(chunk_size=60, chunk_overlap=10).chunk_document("code", text)

        assert sum(code in c.content for c in chunks) == 1


class TestSectionInheritance:
    def test_chunk_keeps_parent_heading_of_its_start(self) -> None:
        """A chunk must never be labelled with a heading that only appears after its body."""
        chunker = _make_chunker(chunk_size=50, chunk_overlap=10)
        alpha = "Alpha fact sentence. " * 30
        beta = "Beta fact sentence. " * 30
        chunks = chunker.chunk_document("sec", f"## Alpha\n{alpha}\n## Beta\n{beta}")

        for chunk in chunks:
            if "Alpha fact" in chunk.content:
                assert chunk.metadata["section"] == "Alpha", chunk.content
                assert "## Beta" not in chunk.content
            if "Beta fact" in chunk.content:
                assert chunk.metadata["section"] == "Beta", chunk.content

    def test_stacked_headings_do_not_form_an_orphan_chunk(self) -> None:
        """A heading directly followed by a sub-heading must stay with the body."""
        chunks = _make_chunker().chunk_document("stack", "# Title\n## Intro\nIntro body text.")

        assert len(chunks) == 1
        assert chunks[0].metadata["section"] == "Intro"

    def test_closing_hash_rule_preserves_csharp_heading(self) -> None:
        """Only a whitespace-separated closing ``#`` run is stripped from headings."""
        chunks = _make_chunker().chunk_document("cs", "## Using C#\nBody.\n\n## Notes ##\nMore.")

        assert [c.metadata["section"] for c in chunks] == ["Using C#", "Notes"]


class TestOrphanTails:
    @pytest.mark.parametrize("n_words", [101, 157, 233, 311, 389])
    def test_run_on_text_has_no_tiny_tail(self, n_words: int) -> None:
        """Even token splitting must leave no near-empty final chunk."""
        chunker = _make_chunker(chunk_size=60, chunk_overlap=10)
        chunks = chunker.chunk_document("tail", _long_text(n_words))

        assert len(chunks) >= 2
        assert chunks[-1].token_count >= 60 // 8

    def test_tiny_trailing_sentence_is_merged_or_rebalanced(self) -> None:
        """A one-word trailing sentence must not become a chunk of its own."""
        chunker = _make_chunker(chunk_size=60, chunk_overlap=0)
        sentences = " ".join(f"Sentence number {i} is here." for i in range(9))
        chunks = chunker.chunk_document("tiny", f"{sentences} Done.")

        assert chunks[-1].content != "Done."
        assert chunks[-1].token_count >= 60 // 8
        assert all(c.token_count <= 60 for c in chunks)

    def test_orphan_paragraph_pulls_predecessor_paragraph_into_tail(self) -> None:
        """When the tail cannot merge, trailing blocks of the full predecessor move into it."""
        alpha = ("Alpha clause covers uptime credits. " * 4).strip()
        beta = ("Beta clause covers support. " * 3).strip()
        chunker = _make_chunker(chunk_size=40, chunk_overlap=10)
        chunks = chunker.chunk_document("rebalance", f"{alpha}\n\n{beta}\n\nDone.")

        assert [c.content for c in chunks] == [alpha, f"{beta}\n\nDone."]
        assert all(c.token_count <= 40 for c in chunks)
