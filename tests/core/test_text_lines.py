"""Tests for line joining, paragraph splitting and note markers."""

import pytest

from core.text_lines import (
    build_lines,
    collect_vocabulary,
    join_lines,
    join_text,
    merge_hanging_blocks,
    restore_superscripts,
    split_paragraphs,
    strip_superscripts,
)

SIZE = 11.0
STEP = 15.0


def span(text, size=SIZE, flags=4, baseline=10.0):
    return {"text": text, "size": size, "flags": flags, "font": "Serif", "origin": (0, baseline)}


def raw_line(text, x0=87.0, x1=407.0, row=0, size=SIZE):
    y0 = row * STEP
    return {"spans": [span(text, size)], "bbox": (x0, y0, x1, y0 + size), "dir": (1.0, 0.0)}


def paragraphs(raw_lines):
    return [join_lines(p.lines) for p in split_paragraphs(build_lines(raw_lines))]


class TestJoinText:
    @pytest.mark.parametrize("left, right, expected", [
        ("não consegue encon\u00ad", "trar uma forma", "não consegue encontrar uma forma"),
        ("viria a assemelhar\u00ad", "-se ao Norte", "viria a assemelhar-se ao Norte"),
        ("reação latino-", "-americana", "reação latino-americana"),
        ("inter-", "active", "interactive"),
        ("the Anglo-", "American world", "the Anglo-American world"),
        ("pages 12-", "15", "pages 12- 15"),
        ("two", "words", "two words"),
        ("", "start", "start"),
    ])
    def test_line_end(self, left, right, expected):
        assert join_text(left, right) == expected

    def test_vocabulary_keeps_real_compounds(self):
        vocabulary = collect_vocabulary(["a well-known author", "it is inter-", "interactive"])
        assert join_text("the well-", "known", vocabulary) == "the well-known"
        assert join_text("an inter-", "active", vocabulary) == "an interactive"


class TestNoteMarkers:
    def _text(self, spans):
        line = {"spans": spans, "bbox": (0, 0, 100, 11), "dir": (1.0, 0.0)}
        return restore_superscripts(build_lines([line])[0].text)

    def test_flagged_superscript(self):
        assert self._text([span("aqui"), span("4", 6.4, flags=5), span("”.")]) == "aqui⁴”."

    def test_small_digit_without_flag(self):
        assert self._text([span("62", 6.5), span(" Part of")]) == "⁶² Part of"

    def test_subscript_and_exponent_are_not_notes(self):
        assert self._text([span("H"), span("2", 6.5, baseline=12.0), span("O")]) == "H2O"
        assert self._text([span("10"), span("2", 6.5, flags=5)]) == "102"

    def test_strip_superscripts(self):
        assert strip_superscripts("A brasilianização do mundo¹") == "A brasilianização do mundo"


class TestBuildLines:
    def test_fragments_on_one_baseline_are_merged(self):
        lines = build_lines([
            raw_line("1\t", x0=87, x1=92), raw_line("First note", x0=101, x1=200),
        ])
        assert [line.text for line in lines] == ["1  First note"]


class TestSplitParagraphs:
    def test_first_line_indent(self):
        assert paragraphs([
            raw_line("Opening paragraph that wraps", row=0),
            raw_line("and ends.", x1=150, row=1),
            raw_line("Second paragraph wraps", x0=102, row=2),
            raw_line("and ends.", x1=150, row=3),
        ]) == ["Opening paragraph that wraps and ends.", "Second paragraph wraps and ends."]

    def test_hanging_indent(self):
        assert paragraphs([
            raw_line("ARANTES, Paulo. A fratura. São Paulo:", row=0),
            raw_line("Conrad, 2004.", x0=101, x1=170, row=1),
            raw_line("BECK, Ulrich. The Brave New World.", x1=350, row=2),
            raw_line("BELINELLI, Leonardo. O marxismo e as", row=3),
            raw_line("interpretações do Brasil.", x0=101, x1=200, row=4),
        ]) == [
            "ARANTES, Paulo. A fratura. São Paulo: Conrad, 2004.",
            "BECK, Ulrich. The Brave New World.",
            "BELINELLI, Leonardo. O marxismo e as interpretações do Brasil.",
        ]

    def test_numbered_notes_without_indent(self):
        assert paragraphs([raw_line("1  One.", row=0), raw_line("2  Two.", row=1)]) == ["1  One.", "2  Two."]

    def test_centered_lines_are_not_split(self):
        assert paragraphs([
            raw_line("A Long Centered", x0=150, x1=350, row=0),
            raw_line("Title", x0=180, x1=320, row=1),
        ]) == ["A Long Centered Title"]

    def test_empty(self):
        assert split_paragraphs([]) == []


class TestMergeHangingBlocks:
    def test_entry_cut_at_its_indent_is_regrouped(self):
        blocks = [
            build_lines([raw_line("ARANTES, Paulo. A fratura. São Paulo:", row=0)]),
            build_lines([
                raw_line("Conrad, 2004.", x0=101, x1=170, row=1),
                raw_line("BECK, Ulrich. The Brave", x1=350, row=2),
            ]),
        ]
        assert len(merge_hanging_blocks(blocks)) == 1

    def test_first_line_indented_blocks_stay_apart(self):
        blocks = [
            build_lines([raw_line("A paragraph.", x1=150, row=0)]),
            build_lines([raw_line("Another one", x0=102, row=1), raw_line("ends.", x1=120, row=2)]),
        ]
        assert merge_hanging_blocks(blocks) == blocks
