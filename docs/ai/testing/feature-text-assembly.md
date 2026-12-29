---
phase: testing
title: Text Assembly, Notes and EPUB Validity
description: Test coverage for line joining, paragraph splitting, note links and package validity
---

# Text Assembly, Notes and EPUB Validity

## Unit Tests
- `tests/core/test_text_lines.py`: hyphenation, note markers, first-line and hanging indents, centered text
- `tests/conversion/test_footnote_hyperlinks.py`: links restricted to existing notes, back-links, unique ids

## Integration Tests
- `tests/integration/test_footnoted_article.py`: converts a generated article with running headers and
  page footnotes; checks that every internal link resolves, ids are unique, `content.opf`, `toc.ncx` and
  `nav.xhtml` agree, and the bundled example configurations load

## Manual Checks
- `epubcheck` reports no errors for the three PDF fixtures and a 25-page footnoted article

## Outstanding Gaps
- epubcheck is not part of the automated suite (it needs Java)
- No fixture with multi-column footnotes or footnotes that continue on the next page
