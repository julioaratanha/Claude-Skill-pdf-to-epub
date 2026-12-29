"""
End-to-end conversion of a journal article: running headers, hyphenation,
indented paragraphs, page footnotes and hanging-indent references.
"""

import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import fitz
import pytest

from conversion.converter import Converter

# Distinct wording per page: lines differing only in digits count as running headers.
TOPICS = {1: "history", 2: "geography", 3: "economics"}
ORDINALS = ("First", "Second")
BODY, NOTE, HEADING = 11, 8, 16
LEFT, INDENT, RIGHT = 80, 100, 400


def _put(page, x, y, text, size=BODY):
    page.insert_text((x, y), text, fontsize=size, fontname="helv")




def _article(path: Path, note_numbers) -> None:
    doc = fitz.open()
    for number, note in enumerate(note_numbers, start=1):
        page = doc.new_page(width=480, height=700)
        _put(page, LEFT, 60, "v.16", 9)
        _put(page, RIGHT - 10, 60, str(number), 9)
        y = 110
        _put(page, LEFT, y, f"On {TOPICS[number]}", HEADING)
        for line in range(2):
            y += 40 if line == 0 else 14
            _put(page, INDENT, y, f"{ORDINALS[line]} {TOPICS[number]} paragraph opens with an inde-")
            y += 14
            _put(page, LEFT, y, f"pendent claim on {TOPICS[number]} {ORDINALS[line].lower()}")
            x = LEFT + fitz.get_text_length(f"pendent claim on {TOPICS[number]} {ORDINALS[line].lower()}", "helv", BODY)
            if line == 0:
                _put(page, x, y - 4, str(note), 6)
                x += 4
            _put(page, x, y, ".")
        _put(page, LEFT, 600, str(note), NOTE)
        _put(page, LEFT + 14, 600, f"Source for {TOPICS[number]}, vol. 2, no. 1.", NOTE)
    doc.save(str(path))
    doc.close()


def _convert(tmp_path, note_numbers, language="pt-BR"):
    pdf, epub, config = tmp_path / "a.pdf", tmp_path / "a.epub", tmp_path / "c.json"
    _article(pdf, note_numbers)
    config.write_text(json.dumps({"metadata": {"title": "Article", "author": "A", "language": language}}))
    result = Converter().convert(pdf, epub, config_path=config)
    assert result.status == "success", result.log.errors
    with zipfile.ZipFile(epub) as z:
        return {name: z.read(name).decode("utf-8") for name in z.namelist()}


def _body(files):
    return "\n".join(html for name, html in sorted(files.items()) if "chapter" in name)


@pytest.mark.parametrize("note_numbers", [[1, 2, 3], [1, 1, 1]], ids=["continuous", "restarting"])
def test_notes_link_both_ways(tmp_path, note_numbers):
    files = _convert(tmp_path, note_numbers)
    body = _body(files)

    for number in (1, 2, 3):
        assert body.count(f'#note{number}"') == 1
        assert body.count(f'#ref{number}"') == 1
        assert re.search(rf'id="note{number}">.*?Source for {TOPICS[number]}', body)


def test_every_internal_link_resolves_and_ids_are_unique(tmp_path):
    files = _convert(tmp_path, [1, 1, 1])
    ids = {}
    for name, html in files.items():
        if name.endswith(".xhtml"):
            ElementTree.fromstring(html)
            found = re.findall(r'\bid="([^"]+)"', html)
            assert len(found) == len(set(found)), name
            ids[name.split("/")[-1]] = set(found)
    for html in files.values():
        for target, fragment in re.findall(r'href="([^"#:]+\.xhtml)(?:#([^"]+))?"', html):
            assert target in ids
            assert not fragment or fragment in ids[target]


def test_paragraphs_words_and_headers(tmp_path):
    body = _body(_convert(tmp_path, [1, 2, 3]))

    assert "opens with an independent claim" in body
    assert "v.16" not in body
    for number in TOPICS:
        for line in (0, 1):
            assert f"<p>{ORDINALS[line]} {TOPICS[number]} paragraph" in body


def test_package_metadata(tmp_path):
    files = _convert(tmp_path, [1, 2, 3])
    opf, ncx = files["OEBPS/content.opf"], files["OEBPS/toc.ncx"]

    book_id = re.search(r'id="book-id">([^<]+)<', opf).group(1)
    assert f'name="dtb:uid" content="{book_id}"' in ncx
    assert opf.count('properties="nav"') == 1
    assert files["OEBPS/nav.xhtml"].count("<li>") == opf.count("<itemref")
    assert "<dc:language>pt-BR</dc:language>" in opf
    assert 'lang="pt-BR"' in files["OEBPS/chapter1.xhtml"]


EXAMPLES = Path(__file__).parents[2] / "pdf_to_epub" / "examples"


@pytest.mark.parametrize("example", sorted(EXAMPLES.glob("*.json")), ids=lambda p: p.stem)
def test_bundled_example_configs_load(example):
    converter = Converter()
    converter._validate_config(converter._load_config(example))
