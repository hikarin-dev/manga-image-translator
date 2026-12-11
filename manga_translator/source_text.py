"""How a text's original is shown over the page as text (the Study payload's `src` and
`srcFontSize`): how large, and in which lines, so that it stands where the lettering does and
within the text's own box, and in any case on the page.

A text read line by line has its lines' regions, and they say how large it is: a glyph is never
broader than the line found around it, nor a line's glyphs longer than it. A text read whole has
only its box, so it is broken into the lines that fill the box.
"""
import re
from unicodedata import east_asian_width

import numpy as np

# A glyph's em against the thickness of the line the default detector finds around it, at the
# default unclip ratio. The em is the scan's own: a line of n plain glyphs set solid has ink
# n - 1 + 0.88 ems long (0.88: the share of its em a glyph's ink fills). The middle over 236
# texts of the benchmark galleries; nine in ten within 0.88 to 1.00.
EM_OF_LINE = 0.94
# Upstream's measure of a text's glyphs is of their ink: its share of the em, the middle over
# the same texts (nine in ten within 0.77 to 0.86). Shown at the measure itself, an original
# stood a fifth smaller than the lettering it stands for.
MEASURE_OF_EM = 0.82
# How far past its line or its box a text is reckoned to reach before it is made smaller: its
# glyphs' ems are a count, and a line's last glyph, punctuation and small kana take less than
# theirs.
ROOM = 1.2
# From one line to the next, in ems, as the reader sets an original; and with furigana over it,
# which the reader may show, the most a line takes.
PITCH = 1.2
RUBY_PITCH = 1.55


# Runs the reader sets together in a line written down the page (reader-study.js, _buildStudySrc):
# dots a third of an em each, and ! and ? in one em however many.
_DOTS = re.compile('[.．・･·…‥⋯⋮︙:：]+')
_MARKS = re.compile('[!！?？‼⁇⁈⁉]+')
_SET = re.compile(f'{_DOTS.pattern}|{_MARKS.pattern}|.', re.S)


def _ems(text: str, vertical: bool) -> float:
    """How long `text` is set, in ems: one for a full-width glyph, half for a narrow one (Latin
    letters, digits, half-width kana), and down the page its runs of dots and of marks as the
    reader sets them."""
    total = 0.0
    for run in _SET.findall(text):
        if vertical and _MARKS.fullmatch(run):
            total += 1.0
        elif vertical and _DOTS.fullmatch(run) and (len(run) > 1 or run in '…‥⋯⋮︙') and re.search('[^:：]', run) is not None:
            total += sum(3 if dot in '…⋯⋮︙' else 2 if dot in '‥:：' else 1 for dot in run) / 3
        else:
            total += sum(1.0 if east_asian_width(glyph) in 'WFA' else 0.5 for glyph in run)
    return total


def _lined(quads, texts, vertical: bool) -> float:
    """The size of a text read in `texts`, a line each within `quads`: its lines' thickness
    says it, whichever detector found the text."""
    quads = [np.asarray(quad, np.float32).reshape(4, 2) for quad in quads]
    sides = [sorted((float(np.linalg.norm(quad[1] - quad[0])), float(np.linalg.norm(quad[2] - quad[1]))))
             for quad in quads]
    thick = float(np.median([short for short, _ in sides]))
    size = EM_OF_LINE * thick
    # A line's glyphs are no longer than the line. The bubble's lines are taken together, so
    # that one line read with a glyph too many does not shrink them all.
    fits = [long / _ems(text, vertical) for (_, long), text in zip(sides, texts) if text]
    return min(size, ROOM * float(np.median(fits))) if fits else size


def _whole(text: str, box, vertical: bool, measured: float):
    """(size, lines) of a text read whole from `box`: at most `measured`, its glyphs' em where
    upstream measured them, and the largest size at which the text, broken into lines no longer
    than the box, stands within it."""
    x0, y0, x1, y1 = box
    along, across = (y1 - y0, x1 - x0) if vertical else (x1 - x0, y1 - y0)
    size = float(measured or min(along, across))
    em = _ems(text, vertical) / len(text)          # a glyph of this text, on average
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
    longest = max(_ems(line, vertical) for line in lines)
    return max(1.0, min(size, along / longest, across / ((len(lines) - 1) * RUBY_PITCH + 1)))


def shown(region, width: int, height: int):
    """(size, lines) for a region's original on a page `width` by `height`: a merged region (its
    `lines` are its lines' quads and `texts` their readings) or a Koharu text (koharu_page.Text:
    the same where it was read by lines, and `measured`, upstream's measure of its glyphs: the
    whole box's where it took several lines for one)."""
    measured = float(getattr(region, 'measured', 0) or 0) / MEASURE_OF_EM
    texts = [str(text) for text in getattr(region, 'texts', None) or []]
    quads = getattr(region, 'lines', None)
    text = (getattr(region, 'text', '') or '').strip()
    box = getattr(region, 'xyxy', None)
    vertical = getattr(region, 'source_direction', 'h') == 'v'
    boxed = box is not None and box[2] > box[0] and box[3] > box[1]
    if quads is not None and len(quads) and len(quads) == len(texts):
        size = _lined(quads, [''.join(line.split()) for line in texts], vertical)
        lines = [line for line in texts if line.strip()]
    elif text and boxed:
        size, lines = _whole(text, box, vertical, measured)
    else:
        size, lines = measured or float(getattr(region, 'font_size', 0) or 0), [text] if text else []
    if lines and boxed and size > 0:
        size = _on_page(size, lines, box, vertical, width, height)
    return size, lines
