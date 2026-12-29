# ADAPTABLE: Paragraph merging heuristics can be tuned
"""Decides when consecutive text blocks belong to the same paragraph."""

from .models import TextBlock


def is_continuation(
    prev_block: TextBlock | None,
    curr_block: TextBlock | None,
    prev_text: str,
    curr_text: str
) -> bool:
    """Check if curr_text continues the paragraph that ends with prev_text."""
    if not prev_text or not curr_text:
        return False

    if prev_text.rstrip().endswith(("-", "\u00ad")):
        return True

    # Indentation seen in the PDF is stronger evidence than the text itself.
    paragraph_start = getattr(curr_block, "paragraph_start", None)
    if paragraph_start is True:
        return False
    if prev_block and curr_block and _is_block_quote_boundary(prev_block, curr_block):
        return False
    if paragraph_start is False and prev_block and curr_block.page != prev_block.page:
        return True

    prev_ends_sentence = prev_text.rstrip()[-1] in ".!?:;"
    if not prev_ends_sentence and curr_text[0].islower():
        return True

    if not prev_block or not curr_block:
        return False

    gap = max(0.0, curr_block.y0 - prev_block.y1)
    font_size = max(prev_block.font_size, curr_block.font_size, 1.0)
    line_height = font_size * 1.25
    indent_delta = curr_block.x0 - prev_block.x0
    indent_threshold = font_size * 1.2

    if gap > line_height * 1.5:
        return False
    if indent_delta > indent_threshold * 1.5 and gap >= line_height * 0.6:
        return False

    return gap <= line_height * 0.75 and abs(indent_delta) <= indent_threshold


def _is_block_quote_boundary(prev_block: TextBlock, curr_block: TextBlock) -> bool:
    """Block quotes are indented and set in a slightly different size."""
    return (
        prev_block.page == curr_block.page
        and abs(curr_block.x0 - prev_block.x0) > 2 * max(prev_block.font_size, 1.0)
        and abs(curr_block.font_size - prev_block.font_size) >= 0.4
    )
