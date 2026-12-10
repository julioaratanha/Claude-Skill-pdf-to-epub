# ADAPTABLE: Table heuristics can be tuned per document family
# See ~/.claude/skills/pdf-to-epub/reference/code-adaptation.md
"""
Detect tables drawn only with horizontal rules (no cell grid).

Editorial layouts (InDesign) often set a table as loose text frames between a
top and a bottom rule, each rule drawn as one segment per column. PyMuPDF's
``find_tables`` needs a grid or aligned text it can't infer here, so this
detector uses the rules themselves:

- two horizontal rules made of the same chain of contiguous segments give the
  table's vertical extent and its column boundaries (segment end points);
- the first column's text groups define the rows;
- small text right above the top rule is the header, and larger text right
  above the header is the caption (the table's title).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

SOFT_HYPHEN = "\u00ad"


def span_join(spans: Sequence[dict]) -> str:
    """Join the spans of one line; insert a space only where the layout has a gap."""
    out = ""
    prev = None
    for span in spans:
        text = span.get("text", "")
        if not text:
            continue
        if prev is not None and out and not out[-1].isspace() and not text[0].isspace():
            gap = span["bbox"][0] - prev["bbox"][2]
            if gap > 0.15 * max(span.get("size", 1.0), 1.0):
                out += " "
        out += text
        prev = span
    return out


def join_lines(texts: Sequence[str]) -> str:
    """Join line texts with spaces, gluing words split by a soft hyphen."""
    out = ""
    for raw in texts:
        text = " ".join(raw.split())
        if not text:
            continue
        if out.endswith(SOFT_HYPHEN):
            out = out[:-1] + text
        elif out:
            out += " " + text
        else:
            out = text
    if out.endswith(SOFT_HYPHEN):
        # Word continues in the next block: leave a visible hyphen so the
        # paragraph-level dehyphenation can glue it.
        out = out[:-1] + "-"
    return out.replace(SOFT_HYPHEN, "")


@dataclass
class RuledTable:
    bbox: tuple[float, float, float, float]
    rows: list[list[str]]
    header: list[str] = field(default_factory=list)
    caption: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"caption": self.caption, "header": list(self.header), "rows": [list(r) for r in self.rows]}

    def plain_text(self) -> str:
        cells = [self.caption, *self.header, *(c for row in self.rows for c in row)]
        return " ".join(c for c in cells if c)


@dataclass
class _Fragment:
    col: int
    x0: float
    y0: float
    y1: float
    size: float
    text: str

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


class RuledTableDetector:
    def __init__(self, tol: float = 2.0, min_rows: int = 2):
        self.tol = tol
        self.min_rows = min_rows

    # ------------------------------------------------------------- public
    def detect(self, page) -> list[RuledTable]:
        chains = self._rule_chains(page)
        if len(chains) < 2:
            return []
        lines = self._text_lines(page)
        tables: list[RuledTable] = []
        used: set[int] = set()
        for i, (y_top, bounds) in enumerate(chains):
            if i in used:
                continue
            for j in range(i + 1, len(chains)):
                y_bottom, other = chains[j]
                if j in used or not self._same_bounds(bounds, other):
                    continue
                table = self._build(lines, bounds, y_top, y_bottom)
                if table:
                    tables.append(table)
                    used.update((i, j))
                break
        return tables

    # ------------------------------------------------------------- rules
    def _rule_chains(self, page) -> list[tuple[float, list[float]]]:
        """Horizontal rules made of >= 2 contiguous segments: (y, column bounds)."""
        segments: list[tuple[float, float, float]] = []
        for drawing in page.get_drawings():
            for item in drawing.get("items", []):
                if item[0] == "l":
                    p1, p2 = item[1], item[2]
                    if abs(p1.y - p2.y) <= 0.5 and abs(p2.x - p1.x) > 5:
                        segments.append((min(p1.x, p2.x), max(p1.x, p2.x), (p1.y + p2.y) / 2))
                elif item[0] == "re":
                    r = item[1]
                    if r.height <= 2 and r.width > 5:
                        segments.append((r.x0, r.x1, (r.y0 + r.y1) / 2))

        segments.sort(key=lambda s: (round(s[2]), s[0]))
        rows: list[list[tuple[float, float, float]]] = []
        for seg in sorted(segments, key=lambda s: s[2]):
            if rows and abs(rows[-1][0][2] - seg[2]) <= self.tol:
                rows[-1].append(seg)
            else:
                rows.append([seg])

        chains: list[tuple[float, list[float]]] = []
        for row in rows:
            row.sort()
            chain = [row[0]]
            for seg in row[1:]:
                if abs(seg[0] - chain[-1][1]) <= self.tol:
                    chain.append(seg)
                else:
                    if len(chain) >= 2:
                        chains.append((chain[0][2], [chain[0][0]] + [s[1] for s in chain]))
                    chain = [seg]
            if len(chain) >= 2:
                chains.append((chain[0][2], [chain[0][0]] + [s[1] for s in chain]))
        chains.sort(key=lambda c: c[0])
        return chains

    def _same_bounds(self, a: list[float], b: list[float]) -> bool:
        return len(a) == len(b) and all(abs(x - y) <= self.tol for x, y in zip(a, b))

    # ------------------------------------------------------------- text
    @staticmethod
    def _text_lines(page) -> list[dict]:
        lines = []
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                if spans:
                    lines.append({"bbox": line["bbox"], "spans": spans,
                                  "size": max(spans, key=lambda s: len(s["text"]))["size"]})
        return lines

    def _fragments(self, lines: list[dict], bounds: list[float]) -> list[_Fragment]:
        """Split lines into per-column pieces by span centre."""
        frags: list[_Fragment] = []
        for line in lines:
            by_col: dict[int, list[dict]] = {}
            for span in line["spans"]:
                cx = (span["bbox"][0] + span["bbox"][2]) / 2
                col = 0
                while col < len(bounds) - 2 and cx >= bounds[col + 1]:
                    col += 1
                by_col.setdefault(col, []).append(span)
            for col, spans in by_col.items():
                frags.append(_Fragment(
                    col=col,
                    x0=min(s["bbox"][0] for s in spans),
                    y0=min(s["bbox"][1] for s in spans),
                    y1=max(s["bbox"][3] for s in spans),
                    size=max(s["size"] for s in spans),
                    text=span_join(spans),
                ))
        return frags

    def _inside_x(self, line: dict, bounds: list[float]) -> bool:
        cx = (line["bbox"][0] + line["bbox"][2]) / 2
        return bounds[0] - self.tol <= cx <= bounds[-1] + self.tol

    def _build(self, lines: list[dict], bounds: list[float], top: float, bottom: float) -> RuledTable | None:
        ncols = len(bounds) - 1
        body = [ln for ln in lines if top < (ln["bbox"][1] + ln["bbox"][3]) / 2 < bottom and self._inside_x(ln, bounds)]
        frags = self._fragments(body, bounds)
        first = sorted((f for f in frags if f.col == 0), key=lambda f: f.y0)
        if not first:
            return None

        # Rows start where a new text group begins in the first column.
        starts = [first[0].y0]
        last_y1 = first[0].y1
        for frag in first[1:]:
            if frag.y0 - last_y1 > 0.5 * frag.size:
                starts.append(frag.y0)
            last_y1 = max(last_y1, frag.y1)
        if len(starts) < self.min_rows:
            return None

        cells: list[list[list[_Fragment]]] = [[[] for _ in range(ncols)] for _ in starts]
        for frag in frags:
            row = 0
            for r, start in enumerate(starts):
                if frag.cy >= start - 0.5 * frag.size:
                    row = r
            cells[row][frag.col].append(frag)
        rows = [[join_lines([f.text for f in sorted(cell, key=lambda f: (f.y0, f.x0))]) for cell in row] for row in cells]
        if sum(1 for row in rows for c in row if c) < len(rows) * 2:
            return None  # mostly empty: not a real table

        # Header: small lines stacked right above the top rule.
        above = sorted(
            (ln for ln in lines if ln["bbox"][3] <= top + self.tol and self._inside_x(ln, bounds)),
            key=lambda ln: -ln["bbox"][3],
        )
        header_lines: list[dict] = []
        for ln in above:
            ref = header_lines[-1] if header_lines else None
            if ref is None:
                if top - ln["bbox"][3] > 3 * ln["size"]:
                    break
            else:
                if ref["bbox"][1] - ln["bbox"][3] > ln["size"]:
                    break
                if max(ln["size"], ref["size"]) / max(min(ln["size"], ref["size"]), 0.1) > 1.5:
                    break
            header_lines.append(ln)
        header: list[str] = []
        region_top = top
        if header_lines:
            hcells: list[list[_Fragment]] = [[] for _ in range(ncols)]
            for frag in self._fragments(header_lines, bounds):
                hcells[frag.col].append(frag)
            header = [join_lines([f.text for f in sorted(c, key=lambda f: (f.y0, f.x0))]) for c in hcells]
            region_top = min(ln["bbox"][1] for ln in header_lines)

        # Caption: larger text directly above the header (or the top rule).
        ref_size = max((ln["size"] for ln in header_lines), default=min(f.size for f in frags))
        caption_lines: list[dict] = []
        for ln in above[len(header_lines):]:
            limit = caption_lines[-1]["bbox"][1] if caption_lines else region_top
            if limit - ln["bbox"][3] > 0.5 * ln["size"] or ln["size"] < 1.5 * ref_size:
                break
            if caption_lines and abs(ln["size"] - caption_lines[0]["size"]) > 0.5:
                break
            caption_lines.append(ln)
        caption = ""
        if caption_lines:
            caption = join_lines([span_join(ln["spans"]) for ln in reversed(caption_lines)])
            region_top = min(ln["bbox"][1] for ln in caption_lines)

        return RuledTable(bbox=(bounds[0], region_top, bounds[-1], bottom), rows=rows, header=header, caption=caption)
