"""Formats endnote blocks as HTML with anchor IDs for hyperlinking."""

import re
from typing import Callable, Dict, List, Union

from .models import SemanticBlock

# Pattern to extract endnote number and content.
# Be permissive: PDFs vary (e.g., "12  Text", "12. Text", "12) Text").
ENDNOTE_PATTERN = re.compile(r'^(\d{1,3})[.)]?\s+(.*)$', re.DOTALL)


class EndnoteFormatter:
    """
    Converts endnote blocks to HTML with proper anchor IDs.

    Each endnote gets:
    - An `id="noteN"` anchor for hyperlink targets
    - A styled number span
    - The endnote content
    """

    def format_endnotes(self, blocks: List[SemanticBlock]) -> str:
        """
        Convert endnote blocks to HTML with anchors.

        Args:
            blocks: List of SemanticBlocks with role='endnote'

        Returns:
            HTML string with anchored endnotes
        """
        return self._format(blocks, lambda num: "")

    def format_endnotes_with_backlinks(
        self,
        blocks: List[SemanticBlock],
        ref_files: Union[str, Dict[int, str]] = "chapter1.xhtml"
    ) -> str:
        """
        Convert endnote blocks to HTML with anchors and back-links.

        Args:
            blocks: List of SemanticBlocks with role='endnote'
            ref_files: Filename holding all the references, or a mapping from note
                number to the file of its first reference (notes without one get
                no back-link)

        Returns:
            HTML string with anchored endnotes and back-links
        """
        def backlink(num: int) -> str:
            filename = ref_files if isinstance(ref_files, str) else ref_files.get(num)
            if not filename:
                return ""
            return (
                f'<a href="{filename}#ref{num}" '
                f'class="endnote-backlink" title="Go back"> [^]</a>'
            )

        return self._format(blocks, backlink)

    def _format(self, blocks: List[SemanticBlock], backlink: Callable[[int], str]) -> str:
        html_parts = []
        used_numbers = set()

        for block in blocks:
            if block.role != "endnote":
                continue

            text = block.original_block.text.strip().rstrip("\u00ad")
            num = block.endnote_num
            match = ENDNOTE_PATTERN.match(text)

            if num is None and not match:
                # Cannot determine number, render without anchor
                html_parts.append(f'    <p class="endnote">{self._escape_html(text)}</p>')
                continue

            if num is None:
                num = int(match.group(1))
            content = match.group(2).strip() if match else text

            # Ids must be unique: only the first note with a number is a target
            anchor = "" if num in used_numbers else f' id="note{num}"'
            link = "" if num in used_numbers else backlink(num)
            used_numbers.add(num)
            html_parts.append(
                f'    <p class="endnote"{anchor}>'
                f'<span class="endnote-num">{num}.</span> '
                f'{self._escape_html(content)}'
                f'{link}'
                f'</p>'
            )

        return '\n'.join(html_parts)

    def _escape_html(self, text: str) -> str:
        """Escape HTML special characters."""
        if not text:
            return ""
        return (text
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace('"', "&quot;")
                .replace("'", "&#39;"))

    def get_endnote_numbers(self, blocks: List[SemanticBlock]) -> List[int]:
        """
        Get list of endnote numbers from blocks.

        Useful for verification.

        Args:
            blocks: List of SemanticBlocks

        Returns:
            List of endnote numbers
        """
        numbers = []
        for block in blocks:
            if block.role == "endnote" and block.endnote_num is not None:
                numbers.append(block.endnote_num)
        return sorted(numbers)
