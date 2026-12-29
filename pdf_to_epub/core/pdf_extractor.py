"""
PDF Extraction module using PyMuPDF (fitz) to extract text content.
Integrates with text_canonicalizer for clean output.
"""

import re
import fitz
from pathlib import Path
from collections import Counter
from typing import Iterator, List, Dict, Any, Optional, Set

from .text_lines import (
    SOFT_HYPHEN,
    SUPERSCRIPT_RUN,
    Line,
    Paragraph,
    build_lines,
    collect_vocabulary,
    join_lines,
    merge_hanging_blocks,
    restore_superscripts,
    split_paragraphs,
    superscript_to_int,
)
from .utils import get_logger
from validation.text_canonicalizer import canonicalize

logger = get_logger(__name__)

class PDFExtractor:
    """
    Handles PDF document reading and text extraction.
    Supports memory-efficient page iteration and automatic text canonicalization.
    """
    
    # Fraction of the page height, at top and bottom, where running lines may appear.
    RUNNING_LINE_MARGIN = 0.12

    def __init__(self, file_path: Path):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.file_path}")
        
        self.doc: Optional[fitz.Document] = None
        self.noise_patterns: List[re.Pattern] = []
        self.running_lines: Set[str] = set()  # Normalized recurring header/footer lines
        self.vocabulary: Set[str] = set()
        self.body_font_size: Optional[float] = None

    def __enter__(self):
        try:
            self.doc = fitz.open(self.file_path)
            if self.doc.is_encrypted:
                logger.error(f"File {self.file_path.name} is encrypted and cannot be processed.")
                raise RuntimeError("Encrypted PDF files are not supported.")
            
            # Automatically identify noise patterns (headers/footers)
            self._identify_noise_patterns()
            
            return self
        except Exception as e:
            logger.error(f"Failed to open PDF {self.file_path}: {str(e)}")
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.doc:
            self.doc.close()

    def get_metadata(self) -> Dict[str, Any]:
        """
        Returns document metadata (Title, Author, etc.)
        """
        if not self.doc:
            raise RuntimeError("Document is not open. Use with context manager.")
        return self.doc.metadata

    def _identify_noise_patterns(self):
        """
        Scans the document to find recurring lines (headers, footers, copyrights).
        """
        if not self.doc or len(self.doc) < 2:
            return

        line_counts = Counter()
        font_size_counts = Counter()
        margin_counts: Counter = Counter()
        line_texts: List[str] = []
        # Sample up to 100 pages for better statistics
        sample_pages = self.doc[:100]
        
        for page in sample_pages:
            page_dict = page.get_text("dict")
            page_height = page.rect.height
            seen_on_page = set()
            seen_in_margin = set()
            for b in page_dict.get("blocks", []):
                if b.get("type") != 0:
                    continue
                for line in b.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = "".join(span.get("text", "") for span in spans).strip()
                    if not line_text:
                        continue
                    for span in spans:
                        span_text = span.get("text", "")
                        if not span_text.strip():
                            continue
                        font_size_counts[round(span.get("size", 0.0), 1)] += len(span_text)
                    trimmed = line_text.strip()
                    line_texts.append(trimmed)
                    y0, y1 = line["bbox"][1], line["bbox"][3]
                    if self._is_in_margin(y0, y1, page_height, self.RUNNING_LINE_MARGIN):
                        seen_in_margin.add(self._normalize_running_line(trimmed))
                    if len(trimmed) < 10:
                        continue
                    # Normalize digits to # to catch page numbers
                    normalized = re.sub(r'\d+', '#', trimmed)
                    if normalized not in seen_on_page:
                        line_counts[normalized] += 1
                        seen_on_page.add(normalized)
            margin_counts.update(seen_in_margin)

        # A line is noise if it appears in more than 20% of sampled pages
        threshold = max(2, len(sample_pages) * 0.2)
        self.noise_patterns = [
            # We use regex to match the pattern (replacing # back with \d+)
            re.compile(re.escape(p).replace("\\#", r"\d+"))
            for p, count in line_counts.items() if count >= threshold
        ]

        # Short running lines ("v.16") are only noise inside the page margins
        self.running_lines = {text for text, count in margin_counts.items() if count >= threshold}
        self.vocabulary = collect_vocabulary(line_texts)

        if font_size_counts:
            self.body_font_size = font_size_counts.most_common(1)[0][0]
        
        if self.noise_patterns:
            logger.info(f"Identified {len(self.noise_patterns)} noise patterns in {self.file_path.name}")

    def _extract_page_content(self, page: fitz.Page) -> str:
        """
        Extracts and cleans text from a single page, stripping embedded noise.
        """
        page_text = []
        for lines in self._iter_page_lines(page):
            block_text = self._clean_text(join_lines(lines, self.vocabulary))
            if block_text:
                page_text.append(block_text)

        return canonicalize("\n\n".join(page_text))

    def _iter_page_lines(self, page: fitz.Page) -> Iterator[List[Line]]:
        """
        Yields the visual lines of each text block, without headers and footers.
        """
        page_height = page.rect.height
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            # Filter before fragments on one baseline are merged: a page number and a
            # copyright notice side by side are recognizable only separately.
            raw_lines = [
                raw for raw in block.get("lines", [])
                if not self._is_page_furniture(
                    "".join(span.get("text", "") for span in raw.get("spans", [])),
                    raw["bbox"], page_height,
                    max((span.get("size", 0.0) for span in raw.get("spans", [])), default=0.0),
                )
            ]
            lines = [
                line for line in build_lines(raw_lines)
                if not self._is_header_footer_line(line.text, line.y0, line.y1, page_height, line.size)
            ]
            if lines:
                yield lines

    def _clean_text(self, text: str) -> str:
        """
        Strips embedded noise and canonicalizes, keeping note markers and a
        final soft hyphen (the word may continue on the next page).
        """
        for pattern in self.noise_patterns:
            text = pattern.sub("", text)
        split_word = text.rstrip().endswith(SOFT_HYPHEN)
        text = restore_superscripts(canonicalize(text)).strip()
        return text + SOFT_HYPHEN if text and split_word else text

    def iter_pages(self) -> Iterator[str]:
        """
        Yields canonicalized text for each page one by one.
        """
        if not self.doc:
            raise RuntimeError("Document is not open. Use with context manager.")
        
        for i, page in enumerate(self.doc):
            logger.debug(f"Extracting page {i+1}/{len(self.doc)}")
            yield self._extract_page_content(page)

    def get_full_text(self) -> str:
        """
        Returns the entire document text as a single canonicalized string.
        """
        return "\n\n".join(list(self.iter_pages()))

    @property
    def page_count(self) -> int:
        return len(self.doc) if self.doc else 0

    def get_structural_blocks(self):
        """
        Extracts blocks with detailed font information for structure detectors.
        Uses 'dict' output from PyMuPDF.
        """
        if not self.doc:
            raise RuntimeError("Document is not open.")
            
        all_blocks = []
        
        for page_num, page in enumerate(self.doc, start=1):
            for lines in merge_hanging_blocks(list(self._iter_page_lines(page))):
                for paragraph in split_paragraphs(lines):
                    text_block = self._build_text_block(paragraph, page_num)
                    if text_block:
                        all_blocks.append(text_block)

        self._mark_unindented_paragraphs(all_blocks)
        return all_blocks

    def _build_text_block(self, paragraph: Paragraph, page_num: int):
        """Creates a TextBlock carrying the dominant font of the paragraph."""
        from conversion.detectors.models import TextBlock

        lines = paragraph.lines
        # flags decoding: 2^0=superscript, 2^1=italic, 2^2=serif, 2^3=monospace, 2^4=bold
        fonts: Counter = Counter()
        flags: Counter = Counter()
        for line in lines:
            fonts.update(line.fonts)
            flags.update(line.flags)
        font_name, font_size = fonts.most_common(1)[0][0]

        text = self._clean_text(join_lines(lines, self.vocabulary))
        if not text:
            return None

        # A note printed as "¹ Text" is normalized to "1  Text", as detectors expect.
        marker = SUPERSCRIPT_RUN.match(text)
        if marker and marker.end() < len(text):
            text = f"{superscript_to_int(marker.group())}  {text[marker.end():].lstrip()}"

        return TextBlock(
            text=text,
            page=page_num,  # 1-based indexing for humans
            x0=min(line.x0 for line in lines),
            y0=min(line.y0 for line in lines),
            x1=max(line.x1 for line in lines),
            y1=max(line.y1 for line in lines),
            font_name=font_name,
            font_size=font_size,
            flags=flags.most_common(1)[0][0],
            paragraph_start=paragraph.starts,
        )

    def _mark_unindented_paragraphs(self, blocks) -> None:
        """
        In documents that indent paragraphs, a body block whose first line is not
        indented continues the previous paragraph.
        """
        body = [
            b for b in blocks
            if self.body_font_size and abs(b.font_size - self.body_font_size) <= 0.3
        ]
        if sum(b.paragraph_start is True for b in body) < max(3, len(body) * 0.4):
            return
        for block in body:
            if block.paragraph_start is None:
                block.paragraph_start = False

    def _is_header_footer_line(
        self,
        text: str,
        y0: float,
        y1: float,
        page_height: float,
        font_size: float
    ) -> bool:
        if not self._is_header_footer_position(y0, y1, page_height):
            return False
        if self.body_font_size and font_size >= self.body_font_size * 1.2:
            return False
        return self._looks_like_header_footer(text)

    def _is_header_footer_position(self, y0: float, y1: float, page_height: float) -> bool:
        return self._is_in_margin(y0, y1, page_height, 0.08)

    def _is_in_margin(self, y0: float, y1: float, page_height: float, margin: float) -> bool:
        if page_height <= 0:
            return False
        return y1 <= page_height * margin or y0 >= page_height * (1 - margin)

    def _normalize_running_line(self, text: str) -> str:
        """Same header on different pages -> same key, whatever the page number."""
        return re.sub(r"\d+", "#", " ".join(text.split()))

    def _is_page_furniture(self, text: str, bbox, page_height: float, font_size: float) -> bool:
        """True for header/footer lines, by appearance or because they recur across pages."""
        y0, y1 = bbox[1], bbox[3]
        if self._is_header_footer_line(text, y0, y1, page_height, font_size):
            return True
        return (
            self._normalize_running_line(text) in self.running_lines
            and self._is_in_margin(y0, y1, page_height, self.RUNNING_LINE_MARGIN)
        )

    def _looks_like_header_footer(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        if re.fullmatch(r"[\d\W]+", stripped):
            return True

        letters = [ch for ch in stripped if ch.isalpha()]
        upper = [ch for ch in letters if ch.isupper()]
        upper_ratio = (len(upper) / len(letters)) if letters else 0.0

        digits = sum(1 for ch in stripped if ch.isdigit())
        digit_ratio = digits / len(stripped)
        word_count = len(stripped.split())

        if digits and digit_ratio >= 0.3 and word_count <= 8:
            return True
        if digits and upper_ratio >= 0.6 and word_count <= 10:
            return True
        if upper_ratio >= 0.75 and len(stripped) <= 80:
            return True

        return False
