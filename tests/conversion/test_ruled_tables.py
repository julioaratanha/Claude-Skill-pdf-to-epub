"""
Tests for rule-delimited table detection, soft-hyphen joining and table
rendering (RuledTableDetector + SimpleStrategy integration).
"""
import glob
import itertools

import fitz
import pytest
from conversion.detectors.ruled_table_detector import (
    RuledTable,
    RuledTableDetector,
    join_lines,
    span_join,
)
from conversion.models import (
    BookMetadata,
    ConversionConfig,
    ExcludeRegions,
    FootnoteConfig,
    HeadingConfig,
    MultiColumnConfig,
    PageRanges,
)
from conversion.strategies.simple_strategy import SimpleStrategy

COLS = [40, 160, 380, 560]


def make_config():
    return ConversionConfig(
        page_ranges=PageRanges(), exclude_regions=ExcludeRegions(), multi_column=MultiColumnConfig(),
        reading_order_strategy="y_sort", heading_detection=HeadingConfig(), footnote_processing=FootnoteConfig(),
        metadata=BookMetadata(title="T", author="A", language="pt"),
    )


def draw_rule(page, y, bounds=COLS):
    for a, b in itertools.pairwise(bounds):
        page.draw_line((a, y), (b, y), width=0.5)


@pytest.fixture
def table_pdf(tmp_path):
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((40, 60), "Body paragraph before the table with several words.", fontsize=11)
    page.insert_text((40, 120), "Seven mountains", fontsize=28)
    page.insert_text((40, 140), "SPHERE", fontsize=7)
    page.insert_text((160, 140), "ORIGINAL", fontsize=7)
    page.insert_text((380, 140), "LATER", fontsize=7)
    draw_rule(page, 146)
    rows = [("Family", "Basic unit of", "Patriarchal order"), ("Religion", "Worship and", "Mobilise the")]
    y = 165
    for label, a, b in rows:
        page.insert_text((40, y), label, fontsize=14)
        page.insert_text((160, y), a, fontsize=10)
        page.insert_text((160, y + 12), "discipleship.", fontsize=10)
        page.insert_text((380, y), b, fontsize=10)
        page.insert_text((380, y + 12), "of the home.", fontsize=10)
        y += 45
    draw_rule(page, y)
    page.insert_text((40, y + 40), "Body paragraph after the table with more words.", fontsize=11)
    draw_rule(page, 760, [40, 560])  # single-segment footer rule: never a table
    path = tmp_path / "table.pdf"
    doc.save(str(path))
    doc.close()
    return path


class TestHelpers:
    def test_join_lines_glues_soft_hyphen(self):
        assert join_lines(["parti\u00ad", "cipante da mesma"]) == "participante da mesma"

    def test_join_lines_trailing_soft_hyphen_becomes_visible(self):
        assert join_lines(["fim de linha revolu\u00ad"]) == "fim de linha revolu-"

    def test_join_lines_collapses_whitespace(self):
        assert join_lines(["a  b ", "", "c"]) == "a b c"

    def test_span_join_uses_layout_gaps(self):
        spans = [
            {"text": "Abundance", "bbox": (0, 0, 50, 10), "size": 10},
            {"text": ",", "bbox": (50.2, 0, 52, 10), "size": 10},
            {"text": "obra", "bbox": (60, 0, 80, 10), "size": 10},
        ]
        assert span_join(spans) == "Abundance, obra"

    def test_plain_text_and_dict(self):
        t = RuledTable(bbox=(0, 0, 1, 1), rows=[["a", "b"]], header=["H1", ""], caption="Cap")
        assert t.plain_text() == "Cap H1 a b"
        assert t.as_dict() == {"caption": "Cap", "header": ["H1", ""], "rows": [["a", "b"]]}


class TestDetector:
    def test_detects_table_with_caption_header_rows(self, table_pdf):
        page = fitz.open(str(table_pdf))[0]
        tables = RuledTableDetector().detect(page)
        assert len(tables) == 1
        t = tables[0]
        assert t.caption == "Seven mountains"
        assert t.header == ["SPHERE", "ORIGINAL", "LATER"]
        assert t.rows == [
            ["Family", "Basic unit of discipleship.", "Patriarchal order of the home."],
            ["Religion", "Worship and discipleship.", "Mobilise the of the home."],
        ]

    def test_no_table_without_segmented_rules(self, tmp_path):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((40, 60), "Plain text", fontsize=11)
        page.draw_line((40, 80), (500, 80))
        page.draw_line((40, 300), (500, 300))
        assert RuledTableDetector().detect(page) == []

    def test_single_row_is_not_a_table(self, tmp_path):
        doc = fitz.open()
        page = doc.new_page(width=600, height=800)
        draw_rule(page, 100)
        page.insert_text((40, 120), "Only", fontsize=12)
        page.insert_text((160, 120), "one row", fontsize=10)
        draw_rule(page, 140)
        assert RuledTableDetector().detect(page) == []


class TestStrategyIntegration:
    def test_table_replaces_loose_blocks_and_renders_html(self, table_pdf):
        strategy = SimpleStrategy()
        config = make_config()
        blocks, images, meta = strategy.extract(table_pdf, config)
        tables = [b for b in blocks if b.table]
        assert len(tables) == 1
        assert not any(b.text == "Family" or b.text == "Seven mountains" for b in blocks if not b.table)
        ordered, _ = strategy.order_blocks(blocks, config)
        structured = strategy.detect_structure(ordered, config, images, meta)
        html = "\n".join(c.content for c in structured.rendered_chapters)
        assert html.count("<table") == 1
        assert "<caption" in html and ">Seven mountains</caption>" in html
        assert '<th scope="row"' in html and "Patriarchal order of the home." in html
        assert html.index("before the table") < html.index("<table") < html.index("after the table")

    def test_render_table_html_escapes_and_skips_empty_header(self):
        html = SimpleStrategy()._render_table_html({"caption": "", "header": ["", ""], "rows": [["a<b", "c"]]})
        assert "<thead>" not in html and "<caption" not in html
        assert "a&lt;b" in html

    def test_soft_hyphen_block_rebuilt(self, tmp_path):
        # Base-14 fonts encode U+00AD as "-"; a Unicode TrueType font keeps it.
        fonts = glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True) or \
            glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)
        if not fonts:
            pytest.skip("no TrueType font available to embed a soft hyphen")
        doc = fitz.open()
        page = doc.new_page()
        kw = {"fontsize": 11, "fontname": "F0", "fontfile": fonts[0]}
        page.insert_text((40, 60), "a participação parti\u00ad", **kw)
        page.insert_text((40, 74), "cipante da mesma revelação.", **kw)
        path = tmp_path / "soft.pdf"
        doc.save(str(path))
        blocks, _, _ = SimpleStrategy().extract(path, make_config())
        assert any("participante da mesma" in b.text for b in blocks)

    def test_insert_tables_ignores_mocks(self):
        class Fake:
            doc = None
        blocks = [object()]
        assert SimpleStrategy._insert_ruled_tables(Fake(), blocks) is blocks
