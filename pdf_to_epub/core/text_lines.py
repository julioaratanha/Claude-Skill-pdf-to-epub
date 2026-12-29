"""
Line-level text assembly for PDF extraction.

Turns PyMuPDF "dict" blocks into visual lines, rejoins words that were
hyphenated at line ends, splits blocks into paragraphs by indentation and
marks superscript note references.
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Set

SOFT_HYPHEN = "\u00ad"

# Superscript note markers travel through canonicalization (whose NFKC step would
# flatten "⁴" to "4") wrapped in private-use characters.
_SUP_OPEN, _SUP_CLOSE = "\ue000", "\ue001"
_SUPERSCRIPT_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_TO_SUPERSCRIPT = str.maketrans("0123456789", _SUPERSCRIPT_DIGITS)
_FROM_SUPERSCRIPT = str.maketrans(_SUPERSCRIPT_DIGITS, "0123456789")
SUPERSCRIPT_RUN = re.compile(f"[{_SUPERSCRIPT_DIGITS}]+")

_NOTE_LINE_START = re.compile(rf"^\s*(?:{_SUP_OPEN}\d{{1,3}}{_SUP_CLOSE}|\d{{1,3}}(?:\t|\s{{2,}}))\s*\S")
_TRAILING_WORD = re.compile(r"([^\W\d_]+)-$")
_LEADING_WORD = re.compile(r"^([^\W\d_]+)")
_SENTENCE_END = re.compile(r"[.!?…][\"'”’»)\]]*$")

# Indents, in ems of the block's font size.
_MIN_INDENT = 0.8
_MAX_INDENT = 4.0
# A line ending this many ems before the right margin did not wrap.
_SHORT_LINE = 1.5


@dataclass
class Line:
    """One visual line of text."""
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    fonts: Counter
    flags: Counter


def restore_superscripts(text: str) -> str:
    """Replace the internal superscript markers with Unicode superscript digits."""
    return re.sub(
        f"{_SUP_OPEN}(\\d+){_SUP_CLOSE}",
        lambda m: m.group(1).translate(_TO_SUPERSCRIPT),
        text,
    )


def superscript_to_int(text: str) -> int:
    """'¹²' -> 12"""
    return int(text.translate(_FROM_SUPERSCRIPT))


def int_to_superscript(number: int) -> str:
    """12 -> '¹²'"""
    return str(number).translate(_TO_SUPERSCRIPT)


def strip_superscripts(text: str) -> str:
    """Remove superscript note markers (for tables of contents, titles...)."""
    return re.sub(r"\s{2,}", " ", SUPERSCRIPT_RUN.sub("", text)).strip()


def build_lines(raw_lines: List[dict]) -> List[Line]:
    """Convert PyMuPDF lines to visual lines, merging fragments on one baseline."""
    lines: List[Line] = []
    for raw in raw_lines:
        spans = [s for s in raw.get("spans", []) if s.get("text")]
        if not "".join(s["text"] for s in spans).strip():
            continue

        largest = max(s.get("size", 0.0) for s in spans if s["text"].strip())
        baseline = next(
            s.get("origin", (0.0, 0.0))[1] for s in spans
            if s["text"].strip() and s.get("size", 0.0) == largest
        )
        fonts: Counter = Counter()
        flags: Counter = Counter()
        text = ""
        for span in spans:
            span_text = span["text"]
            if span_text.strip():
                fonts[(span.get("font", "Unknown"), span.get("size", 0.0))] += len(span_text)
                flags[span.get("flags", 0)] += len(span_text)
            if _is_note_marker(span, largest, baseline, text):
                span_text = f"{_SUP_OPEN}{span_text.strip()}{_SUP_CLOSE}"
            text += span_text

        x0, y0, x1, y1 = raw.get("bbox", (0, 0, 0, 0))
        line = Line(text, x0, y0, x1, y1, largest, fonts, flags)
        horizontal = tuple(raw.get("dir", (1.0, 0.0))) == (1.0, 0.0)
        previous = lines[-1] if lines else None
        if previous and horizontal and _same_baseline(previous, line):
            wide_gap = previous.text.endswith("\t") or line.x0 - previous.x1 > largest * 0.5
            previous.text = previous.text.rstrip() + ("  " if wide_gap else " ") + line.text.lstrip()
            previous.y0, previous.y1 = min(previous.y0, y0), max(previous.y1, y1)
            previous.x1 = max(previous.x1, x1)
            previous.size = max(previous.size, largest)
            previous.fonts.update(fonts)
            previous.flags.update(flags)
        else:
            lines.append(line)
    return lines


def _is_note_marker(span: dict, largest_size: float, line_baseline: float, preceding: str) -> bool:
    if not re.fullmatch(r"\s*\d{1,3}\s*", span["text"]):
        return False
    if preceding.rstrip()[-1:].isdigit():  # 10² is an exponent, not a note
        return False
    size = span.get("size", 0.0)
    if span.get("flags", 0) & 1:  # MuPDF's superscript flag
        return size < largest_size
    # MuPDF misses slightly raised digits; a lowered one is a subscript (H₂O).
    baseline = span.get("origin", (0.0, 0.0))[1]
    return size <= largest_size * 0.75 and baseline <= line_baseline + 0.5


def _same_baseline(a: Line, b: Line) -> bool:
    overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
    height = min(a.y1 - a.y0, b.y1 - b.y0)
    return height > 0 and overlap >= height * 0.6 and b.x0 >= a.x1 - 1.0


def join_text(left: str, right: str, vocabulary: Optional[Set[str]] = None) -> str:
    """
    Join two consecutive pieces of running text, undoing end-of-line hyphenation.

    A soft hyphen always marks a split word. A hard hyphen is ambiguous
    ("inter-/active" vs "well-/known"), so the words found elsewhere in the
    document decide; without evidence it is taken as a split word.
    """
    left, right = left.rstrip(), right.lstrip()
    if not left or not right:
        return left or right

    if left.endswith(SOFT_HYPHEN):
        return left.rstrip(SOFT_HYPHEN) + right

    tail = _TRAILING_WORD.search(left)
    if tail:
        if right.startswith("-"):  # Portuguese repeats the hyphen: "latino-/-americana"
            return left + right[1:]
        head = _LEADING_WORD.match(right)
        if head and head.group(1)[0].islower():
            compound = f"{tail.group(1)}-{head.group(1)}".lower()
            whole = f"{tail.group(1)}{head.group(1)}".lower()
            if vocabulary and compound in vocabulary and whole not in vocabulary:
                return left + right
            return left[:-1] + right
        if head and head.group(1)[0].isupper():  # "Anglo-/American"
            return left + right

    return f"{left} {right}"


def join_lines(lines: List[Line], vocabulary: Optional[Set[str]] = None) -> str:
    """Join the lines of one paragraph into running text."""
    text = ""
    for line in lines:
        text = join_text(text, line.text, vocabulary)
    return text


def split_paragraphs(lines: List[Line]) -> List["Paragraph"]:
    """
    Split the lines of one PDF block into paragraphs.

    PyMuPDF groups lines by vertical spacing only, so paragraphs separated just
    by an indent end up in the same block. Handles first-line indents, hanging
    indents (bibliographies, notes) and numbered notes.
    """
    if not lines:
        return []

    indented = [False] * len(lines) if _is_centered(lines) else _indented_lines(lines)
    short = _short_lines(lines)
    has_indents = any(indented)
    hanging = has_indents and _is_hanging(lines, indented, short)

    paragraphs = [Paragraph([lines[0]], True if has_indents and indented[0] != hanging else None)]
    for i in range(1, len(lines)):
        if _NOTE_LINE_START.match(lines[i].text) and not indented[i]:
            starts = True
        elif not has_indents:
            starts = False
        elif hanging:
            starts = not indented[i]
        else:
            starts = indented[i] and (not indented[i - 1] or short[i - 1])
        if starts:
            paragraphs.append(Paragraph([lines[i]], True))
        else:
            paragraphs[-1].lines.append(lines[i])
    return paragraphs


def merge_hanging_blocks(blocks: List[List[Line]]) -> List[List[Line]]:
    """
    Regroup blocks that PyMuPDF cut in the middle of hanging-indent entries.

    It starts a block at every indented line, which is right for first-line
    indents but separates a bibliography entry from its own continuation. Runs of
    evenly spaced blocks are merged only when, seen together, they hang.
    """
    runs: List[List[List[Line]]] = []
    for lines in blocks:
        if runs and _follows_closely(runs[-1][-1], lines):
            runs[-1].append(lines)
        else:
            runs.append([lines])

    result: List[List[Line]] = []
    for run in runs:
        merged = [line for lines in run for line in lines]
        if len(run) > 1 and _is_hanging(merged, _indented_lines(merged), _short_lines(merged)):
            result.append(merged)
        else:
            result.extend(run)
    return result


def _follows_closely(above: List[Line], below: List[Line]) -> bool:
    last, first = above[-1], below[0]
    size = max(last.size, 1.0)
    return (
        abs(last.size - first.size) <= 0.3
        and 0 < first.y0 - last.y0 <= size * 1.6
        and abs(min(line.x0 for line in above) - min(line.x0 for line in below)) <= _MAX_INDENT * size
    )


def _indented_lines(lines: List[Line]) -> List[bool]:
    size = max(line.size for line in lines) or 1.0
    margin = min(line.x0 for line in lines)
    return [_MIN_INDENT * size <= line.x0 - margin <= _MAX_INDENT * size for line in lines]


def _short_lines(lines: List[Line]) -> List[bool]:
    size = max(line.size for line in lines) or 1.0
    right = max(line.x1 for line in lines)
    return [line.x1 < right - _SHORT_LINE * size for line in lines]


@dataclass
class Paragraph:
    """Lines of one paragraph; starts is True when its first line is known to open it."""
    lines: List[Line]
    starts: Optional[bool]


def _is_centered(lines: List[Line]) -> bool:
    centers = [(line.x0 + line.x1) / 2 for line in lines]
    return len(lines) > 1 and max(centers) - min(centers) <= 2.0


def _is_hanging(lines: List[Line], indented: List[bool], short: List[bool]) -> bool:
    """
    Tell a hanging indent from a first-line indent.

    Before a hanging continuation the text has just wrapped, so the line is full
    and usually stops mid-sentence; before a first-line indent a paragraph ended,
    usually with a short line. A full line that ends a sentence proves nothing.
    """
    votes = 0
    for i in range(1, len(lines)):
        if indented[i] and not indented[i - 1]:
            if short[i - 1]:
                votes -= 1
            elif not _SENTENCE_END.search(lines[i - 1].text.rstrip()):
                votes += 1
    return votes > 0


def collect_vocabulary(texts: List[str]) -> Set[str]:
    """Words and hyphenated compounds that appear unbroken in the given lines."""
    words: Set[str] = set()
    for text in texts:
        tokens = re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*-?", text)
        words.update(token.lower() for token in tokens if not token.endswith("-"))
    return words
