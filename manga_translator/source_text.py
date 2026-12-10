"""How a text's original is shown over the page as text (the Study payload's `src` and
`srcFontSize`): how large, and in which lines, so that it stands where the lettering does and
within the text's own box, and in any case on the page.

A text read line by line has its lines' regions, and they say how large it is: a glyph is never
broader than the line found around it, nor a line's glyphs longer than it. A text read whole has
only its box, so it is broken into the lines that fill the box.
"""
from unicodedata import east_asian_width

import numpy as np

# How broad a glyph is against the thickness of the line the default detector finds around it:
# the middle of upstream's measure over the line's thickness on 534 texts of the benchmark
# galleries where the two agree (half of them within 0.73 to 0.81), at the default unclip ratio.
EM_OF_LINE = 0.77
# How far past its line or its box a text is reckoned to reach before it is made smaller: its
# glyphs' ems are a count, and punctuation and small kana take less than theirs.
ROOM = 1.1
# From one line to the next, in ems, as the reader sets an original; and with furigana over it,
# which the reader may show, the most a line takes.
PITCH = 1.2
RUBY_PITCH = 1.55


def _ems(text: str) -> float:
    """How long `text` is in ems: one for a full-width glyph, half for a narrow one (Latin
    letters, digits, half-width kana)."""
    return sum(1.0 if east_asian_width(glyph) in 'WFA' else 0.5 for glyph in text)


def _lined(quads, texts, measured: float) -> float:
    """The size of a text read in `texts`, a line each within `quads`. `measured` is the size
    its glyphs were measured at, where they were (the Koharu layout's own measure, which takes
    several lines for one where their edges meet); 0 otherwise."""
    quads = [np.asarray(quad, np.float32).reshape(4, 2) for quad in quads]
    sides = [sorted((float(np.linalg.norm(quad[1] - quad[0])), float(np.linalg.norm(quad[2] - quad[1]))))
             for quad in quads]
    thick = float(np.median([short for short, _ in sides]))
    size = measured if 0 < measured <= thick else EM_OF_LINE * thick
    # A line's glyphs are no longer than the line. The bubble's lines are taken together, so
    # that one line read with a glyph too many does not shrink them all.
    fits = [long / _ems(text) for (_, long), text in zip(sides, texts) if text]
    return min(size, ROOM * float(np.median(fits))) if fits else size


def _whole(text: str, box, vertical: bool, measured: float):
    """(size, lines) of a text read whole from `box`: at most `measured`, and the largest size
    at which the text, broken into lines no longer than the box, stands within it."""
    x0, y0, x1, y1 = box
    along, across = (y1 - y0, x1 - x0) if vertical else (x1 - x0, y1 - y0)
    size = float(measured or min(along, across))
    em = _ems(text) / len(text)                    # a glyph of this text, on average
    while True:
        per = max(1, int(ROOM * along / (size * em)))
        rows = -(-len(text) // per)
        if (rows - 1) * PITCH * size + size <= ROOM * across or size <= 1:
            break
        size *= 0.95
    per = -(-len(text) // rows)                    # even lines, as lettering is set
    return size, [text[start:start + per].strip() for start in range(0, len(text), per)]


def _on_page(size: float, lines, box, vertical: bool, width: int, height: int) -> float:
    """`size`, or the largest under it at which `lines` stay on a page `width` by `height`, set
    as the reader sets them at `box`: from its top and about its middle when written down the
    page, about its middle both ways otherwise."""
    x0, y0, x1, y1 = box
    beside = 2 * min((x0 + x1) / 2, width - (x0 + x1) / 2)
    if vertical:
        along, across = height - y0, beside
    else:
        along, across = beside, 2 * min((y0 + y1) / 2, height - (y0 + y1) / 2)
    longest = max(_ems(line) for line in lines)
    return max(1.0, min(size, along / longest, across / ((len(lines) - 1) * RUBY_PITCH + 1)))


def shown(region, width: int, height: int):
    """(size, lines) for a region's original on a page `width` by `height`: a merged region (its
    `lines` are its lines' quads and `texts` their readings) or a Koharu text (koharu_page.Text:
    the same where it was read by lines, and `measured`, the size upstream measured its glyphs
    at)."""
    measured = float(getattr(region, 'measured', 0) or 0)
    texts = [str(text) for text in getattr(region, 'texts', None) or []]
    quads = getattr(region, 'lines', None)
    text = (getattr(region, 'text', '') or '').strip()
    box = getattr(region, 'xyxy', None)
    vertical = getattr(region, 'source_direction', 'h') == 'v'
    boxed = box is not None and box[2] > box[0] and box[3] > box[1]
    if quads is not None and len(quads) and len(quads) == len(texts):
        size = _lined(quads, [''.join(line.split()) for line in texts], measured)
        lines = [line for line in texts if line.strip()]
    elif text and boxed:
        size, lines = _whole(text, box, vertical, measured)
    else:
        size, lines = measured or float(getattr(region, 'font_size', 0) or 0), [text] if text else []
    if lines and boxed and size > 0:
        size = _on_page(size, lines, box, vertical, width, height)
    return size, lines
