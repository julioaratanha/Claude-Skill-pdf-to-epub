# ADAPTABLE: New footnote patterns can be added to PATTERNS dict
# See ~/.claude/skills/pdf-to-epub/reference/code-adaptation.md
"""Detects footnote references in text blocks and converts them to hyperlinks."""

from typing import Iterable, List, Optional, Set
from dataclasses import dataclass
import re

from core.text_lines import SUPERSCRIPT_RUN, superscript_to_int

from .models import SemanticBlock


@dataclass
class FootnoteRef:
    """Represents a footnote reference in text."""
    number: int
    original_text: str  # e.g., ".1", "[1]", "(1)"
    start_pos: int
    end_pos: int


class FootnoteDetector:
    """
    Detects footnote references in text blocks and converts them to hyperlinks.

    Supports multiple reference styles:
    - bracket: [1], [12]
    - paren: (1), (12)
    - period: .1, .12 (after words)
    - superscript: word1, word12 (number immediately after letters)
    - spaced: sentence. 12   Next (PDF extraction often inserts a space before the marker)
    - spaced_closer: word 20 ]... (marker before a closing bracket/paren without an opener)
    - keyword: See endnotes 2 and 8 (marker preceded by "note(s)" / "endnote(s)")
    """

    # Patterns for different footnote styles
    PATTERNS = {
        # [1], [12] - bracket style
        'bracket': re.compile(r'\[(\d{1,2})\]'),
        # (1), (12) - parenthesis style
        'paren': re.compile(r'\((\d{1,2})\)'),
        # word.1, sentence.1 - period style (common in some books)
        'period': re.compile(r'(?<=\w)\.(\d{1,2})(?=\s|$|[,;:!?])'),
        # Superscript-like patterns (number at end of word without space)
        'superscript': re.compile(r'(?<=[a-zA-Z])(\d{1,2})(?=\s|$|[.,;:!?])'),
        # word¹² - superscripts found by the PDF extractor
        'superscript_marker': re.compile(f'({SUPERSCRIPT_RUN.pattern})'),
        # sentence. 12   Next OR ...) 12 (end-of-paragraph)
        # Important: do not match across newlines (list items often start on a new line).
        'spaced': re.compile(
            r'(?<=[.!?;:\)\]”"’\'])[\t ]+(\d{1,2})(?=(?:[\t ]{2,}|$|[\t ]*[,.;:!?…]))'
        ),
        # word 20 ]... (common extraction artifact where the opener is far away, so we only see the closer)
        'spaced_closer': re.compile(
            r'(?<=\w)[\t ]+(\d{1,2})(?=[\t ]*[\]\)])'
        ),
        # "See endnotes 2 and 8" / "see notes 2, 4" (case-insensitive).
        # Keep this conservative: only link numbers immediately following the keyword.
        'keyword': re.compile(r'(?i)\b(?:endnotes?|notes?)\s+(\d{1,2})\b'),
    }

    # Some patterns include surrounding context in the full match (e.g. leading spaces);
    # we only want to replace the numeric part in those cases.
    _SPAN_GROUP = {
        "spaced": 1,
        "spaced_closer": 1,
        "keyword": 1,
    }

    def __init__(self, patterns: Optional[List[str]] = None, valid_numbers: Optional[Iterable[int]] = None):
        """
        Initialize detector with pattern selection.

        Args:
            patterns: List of pattern types to use ('bracket', 'paren', 'period', 'superscript', 'spaced', 'spaced_closer')
                     If None, uses a conservative default set.
            valid_numbers: Numbers of the existing notes. Other numbers are ignored,
                     so no link points to a missing note. If None, accepts any number.
        """
        self.valid_numbers = None if valid_numbers is None else set(valid_numbers)
        self.linked_numbers: Set[int] = set()  # Notes already linked by this detector
        self.active_patterns = patterns or ['bracket', 'paren', 'spaced', 'spaced_closer', 'keyword']

    def process(self, blocks: List[SemanticBlock]) -> List[SemanticBlock]:
        """
        Scan blocks for footnote references and tag them in metadata.

        Args:
            blocks: List of SemanticBlock objects

        Returns:
            Same blocks with footnote_refs added to metadata
        """
        for sb in blocks:
            if sb.role not in ["body", "list-item"]:
                continue

            refs = self.find_references(sb.original_block.text)
            if refs:
                sb.metadata["footnote_refs"] = [
                    {"num": r.number, "text": r.original_text,
                     "start": r.start_pos, "end": r.end_pos}
                    for r in refs
                ]

        return blocks

    def find_references(self, text: str) -> List[FootnoteRef]:
        """
        Find all footnote references in text.

        Args:
            text: Text to search for footnote references

        Returns:
            List of FootnoteRef objects sorted by position
        """
        refs = []

        for pattern_type in self.active_patterns:
            pattern = self.PATTERNS.get(pattern_type)
            if not pattern:
                continue

            for match in pattern.finditer(text):
                num_str = match.group(1)
                num = superscript_to_int(num_str)
                if self.valid_numbers is not None:
                    accepted = num in self.valid_numbers
                else:
                    accepted = 1 <= num <= 99  # Reasonable range
                if accepted:
                    span_group = self._SPAN_GROUP.get(pattern_type, 0)
                    if span_group == 0:
                        start_pos, end_pos = match.start(), match.end()
                        original_text = match.group(0)
                    else:
                        start_pos, end_pos = match.start(span_group), match.end(span_group)
                        original_text = match.group(span_group)
                    refs.append(FootnoteRef(
                        number=num,
                        original_text=original_text,
                        start_pos=start_pos,
                        end_pos=end_pos
                    ))

        # Sort by position and remove duplicates (same position)
        refs.sort(key=lambda r: r.start_pos)

        # Remove duplicates at same position
        seen_positions = set()
        unique_refs = []
        for ref in refs:
            if ref.start_pos not in seen_positions:
                seen_positions.add(ref.start_pos)
                unique_refs.append(ref)

        return unique_refs

    def convert_to_hyperlinks(self, text: str, endnotes_file: str = "endnotes.xhtml") -> str:
        """
        Convert footnote references in text to hyperlinks.

        Args:
            text: Source text with footnote references
            endnotes_file: Filename of endnotes chapter for href

        Returns:
            Text with references converted to hyperlinks
        """
        refs = self.find_references(text)
        if not refs:
            return text

        parts = []
        position = 0
        for ref in refs:
            if ref.start_pos < position:  # Overlaps the previous reference
                continue
            # The first reference to each note is the target of its back-link
            anchor = "" if ref.number in self.linked_numbers else f' id="ref{ref.number}"'
            self.linked_numbers.add(ref.number)
            parts.append(text[position:ref.start_pos])
            parts.append(
                f'<a href="{endnotes_file}#note{ref.number}" '
                f'class="footnote-ref"{anchor}><sup>{ref.number}</sup></a>'
            )
            position = ref.end_pos
        parts.append(text[position:])

        return "".join(parts)

    def detect_reference_style(self, text: str) -> Optional[str]:
        """
        Detect which reference style is used in the text.

        Useful for auto-detecting which patterns to use.

        Args:
            text: Text to analyze

        Returns:
            Pattern type ('bracket', 'paren', 'period', 'superscript') or None
        """
        for pattern_type, pattern in self.PATTERNS.items():
            if pattern.search(text):
                return pattern_type
        return None
