"""A text's original as text over the page: its size from its lines' regions, a text read whole
broken to fill its box, and nothing set past the page."""
from types import SimpleNamespace

import pytest

from manga_translator.source_text import EM_OF_LINE, MEASURE_OF_EM, PITCH, ROOM, RUBY_PITCH, shown

PAGE = (1280, 1800)


def _column(x, top, thick, length):
    """A line written down the page, as the detector gives one: its four corners."""
    return [[x, top], [x + thick, top], [x + thick, top + length], [x, top + length]]


def _lined(texts, thick=30, length=300, measured=0.0, x=600):
    """A text of columns `thick` wide read line by line, right to left."""
    quads = [_column(x - index * (thick + 6), 100, thick, length) for index in range(len(texts))]
    left, right = x - (len(texts) - 1) * (thick + 6), x + thick
    return SimpleNamespace(lines=quads, texts=texts, text=''.join(texts), measured=measured,
                           xyxy=[left, 100, right, 100 + length], source_direction='v')


def _whole(text, box, measured, vertical=True):
    return SimpleNamespace(text=text, xyxy=box, measured=measured, source_direction='v' if vertical else 'h')


@pytest.mark.parametrize('measured', [0.0, 23.0, 96.0])
def test_a_text_read_by_lines_is_sized_by_them(measured):
    """Whatever upstream measured its glyphs at (their ink; several lines taken for one where
    their edges meet: three columns 30 wide measured as one 96 across), the lines' thickness
    says the size, so that a text stands as large on either detector."""
    size, lines = shown(_lined(['あいうえお', 'かきくけこ', 'さしすせそ'], measured=measured), *PAGE)
    assert size == pytest.approx(EM_OF_LINE * 30) and lines == ['あいうえお', 'かきくけこ', 'さしすせそ']


def test_an_original_stands_as_large_as_its_lettering():
    """The owner, 2026-12-11: originals stood at 80 to 90% of the scan's lettering. Five glyphs
    set solid at 30 have ink about 146 long; the detector's line around them is about 32 thick
    and a little longer than the ink."""
    size, _ = shown(_lined(['あいうえお', 'かきくけこ'], thick=32, length=152), *PAGE)
    assert 0.95 * 30 <= size <= 1.05 * 30


def test_lines_without_a_measure_give_the_size():
    """A merged region of the default detector: its lines' middle thickness, not its thinnest
    line's, and a glyph's share of it."""
    region = _lined(['あいうえお', 'かきくけこ', 'さしすせそ'])
    region.lines[0] = _column(600, 100, 90, 300)             # one line found far too thick
    del region.measured
    size, _ = shown(region, *PAGE)
    assert size == pytest.approx(EM_OF_LINE * 30)


def test_a_lines_glyphs_are_no_longer_than_the_line():
    size, _ = shown(_lined(['あ' * 20], thick=30, length=300, measured=29.0), *PAGE)
    assert size == pytest.approx(ROOM * 300 / 20)            # 20 glyphs in 300, not 580


def test_one_line_read_too_long_does_not_shrink_the_rest():
    texts = ['あいうえおかきくけ'] * 4 + ['あ' * 40]
    size, _ = shown(_lined(texts), *PAGE)
    assert size == pytest.approx(EM_OF_LINE * 30)


def test_dots_and_marks_are_counted_as_the_reader_sets_them():
    """Down the page the reader sets a run of dots a third of an em each and a run of ! and ?
    in one em: nine glyphs read from a column 130 long are five ems of it, and the text keeps
    its lettering's size. Across the page they are set a glyph each, and it is made to fit."""
    region = _lined(['やば．．．い．．．'], thick=32, length=130)
    assert shown(region, *PAGE)[0] == pytest.approx(EM_OF_LINE * 32)
    marks = _lined(['バレた！！！', 'なに！？'], thick=32, length=128)
    assert shown(marks, *PAGE)[0] == pytest.approx(EM_OF_LINE * 32)
    region.source_direction = 'h'
    region.lines = [[[100, 100], [230, 100], [230, 132], [100, 132]]]
    assert shown(region, *PAGE)[0] == pytest.approx(ROOM * 130 / 9)


def test_a_text_read_whole_that_fits_its_box_is_left_alone():
    """Upstream's measure is of the glyphs' ink: the size is their em."""
    size, lines = shown(_whole('あいうえお', [600, 100, 630, 240], 26.0), *PAGE)
    assert size == pytest.approx(26.0 / MEASURE_OF_EM) and lines == ['あいうえお']


def test_a_text_read_whole_is_broken_to_fill_its_box():
    """Thirty glyphs measured at 28 from a box three columns wide: one line of them would run
    840 down the page from a box 300 tall."""
    box = [600, 100, 700, 400]
    size, lines = shown(_whole('あ' * 30, box, 28.0), *PAGE)
    assert len(lines) == 3 and [len(line) for line in lines] == [10, 10, 10]
    assert size <= 28.0 / MEASURE_OF_EM
    assert max(len(line) for line in lines) * size <= ROOM * 300
    assert (len(lines) - 1) * PITCH * size + size <= ROOM * 100


def test_a_size_measured_across_the_whole_box_comes_down_to_what_fits():
    """Three columns measured as one glyph 96 across: twelve glyphs can't stand in a box
    100 by 300 at that size."""
    size, lines = shown(_whole('あ' * 12, [600, 100, 700, 400], 96.0), *PAGE)
    assert size < 60 and max(len(line) for line in lines) * size <= ROOM * 300
    assert (len(lines) - 1) * PITCH * size + size <= ROOM * 100


@pytest.mark.parametrize('vertical', [True, False])
def test_nothing_is_set_past_the_page(vertical):
    """A box at the page's far corner, its text read with more glyphs than the box holds: set
    from the box's top (down the page) or about its middle, it still ends on the page, with
    furigana over its lines."""
    width, height = PAGE
    box = [width - 60, height - 120, width - 4, height - 6]
    region = _lined(['あ' * 12, 'あ' * 12], thick=26, length=110, measured=25.0, x=width - 32)
    region.xyxy, region.source_direction = box, 'v' if vertical else 'h'
    size, lines = shown(region, width, height)
    longest, across = 12 * size, (len(lines) - 1) * RUBY_PITCH * size + size
    middle_x, middle_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    if vertical:
        assert box[1] + longest <= height and middle_x + across / 2 <= width
    else:
        assert middle_x + longest / 2 <= width and middle_y + across / 2 <= height
    assert size >= 1


def test_narrow_glyphs_count_for_half():
    """Eight Latin letters in a line 100 long are about 25 each way, not 12."""
    region = SimpleNamespace(lines=[[[100, 100], [200, 100], [200, 130], [100, 130]]], texts=['ABCD EFGH'],
                             text='ABCD EFGH', xyxy=[100, 100, 200, 130], source_direction='h')
    size, lines = shown(region, *PAGE)
    assert size == pytest.approx(EM_OF_LINE * 30) and lines == ['ABCD EFGH']
    size, lines = shown(_whole('ABCDEFGH', [100, 100, 200, 130], 24.0, vertical=False), *PAGE)
    assert size == pytest.approx(24.0 / MEASURE_OF_EM) and lines == ['ABCDEFGH']


def test_a_blank_text_shows_nothing():
    assert shown(SimpleNamespace(text='', xyxy=[0, 0, 10, 10], font_size=20), *PAGE) == (20.0, [])

