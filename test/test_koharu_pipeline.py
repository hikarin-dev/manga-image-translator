"""The Koharu path through the gallery pipeline (koharu_page), end to end: the page model, its
clean-up and its renderer are the real ones (shiori_koharu), and the networks are counted fakes,
so no weights are needed. Each run returns every page's data, and a later run is sent it back the
way the app would (test_pipeline_reuse's mirror of its rule)."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip('shiori_koharu')

import manga_translator.manga_translator as pipeline
from manga_translator import koharu_lines, koharu_page, page_data, stages
from manga_translator.config import Detector, Ocr, Translator
from manga_translator.ocr import ocr_cache
from manga_translator.utils.executors import run_cpu
from manga_translator.utils.generic import Quadrilateral
from test_koharu_page import drawn_page
from test_pipeline_reuse import Harness, config_for, record
from test_stage_coverage import _covered, _declared

PACKAGE = Path(stages.__file__).resolve().parent


def png(pixels):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, 'PNG')
    return buf.getvalue()


PIXELS, DETECTIONS = drawn_page()
RAWS = [png(PIXELS), png(PIXELS[:, ::-1].copy())]           # the second page is the first, mirrored
BLANK = png(np.full_like(PIXELS, 255))


def koharu(**changes):
    return config_for(**{'detector.detector': Detector.koharu, 'ocr.ocr': Ocr.hayai, **changes})


def lined(**changes):
    return koharu(**{'detector.detector': Detector.koharu_lines, **changes})


def bars(image):
    """The default detector's lines on a drawn page: each bar of its lettering, left to right."""
    dark = np.flatnonzero(image[150, :, 0] < 128)
    runs = np.split(dark, np.flatnonzero(np.diff(dark) > 1) + 1) if dark.size else []
    return [Quadrilateral(np.array([[run[0], 100], [run[-1] + 1, 100], [run[-1] + 1, 201], [run[0], 201]]), '', 0.9)
            for run in runs if len(run) >= 10]              # the balloon's ring is thinner


def mirrored(detection):
    mask = detection['mask']
    x0, y0, x1, y1 = detection['bbox']
    pixels = np.frombuffer(mask['pixels'], np.uint8).reshape(mask['height'], mask['width'])[:, ::-1]
    return {**detection, 'bbox': [400 - x1, y0, 400 - x0, y1],
            'mask': {**mask, 'x': 400 - mask['x'] - mask['width'], 'pixels': pixels.tobytes()}}


class KoharuHarness(Harness):
    """The gallery harness with the Koharu path's networks stood in for: the layout model finds
    the drawn page's balloon and lettering, the font model reads one style, OCR one text a crop,
    and LaMa hands a window back as it came."""

    def __init__(self, monkeypatch):
        super().__init__(monkeypatch)
        translate, mask, _ = self._fakes
        self._fakes = (translate, mask, None)          # the pipeline's own inpaint stage
        harness = self
        self.block_text = lambda image: '原文' + str(image.shape[0])

        self.layout = lambda image: DETECTIONS if (image == PIXELS).all() else [mirrored(d) for d in DETECTIONS]

        class Layout:
            async def infer(self, image, onomatopoeia):
                harness.calls['detect'] += 1
                if image.min() > 200:
                    return []
                return harness.layout(image)

        async def lines(key, image, *args):
            harness.calls['lines'] += 1
            return bars(image), None, None

        class Fonts:
            async def infer(self, crops):
                harness.calls['fonts'] += 1
                return [{'gothic': 0.75, 'mincho': 0.25}] * len(crops)

        class Reader:
            async def load(self, device):
                pass

            async def _texts(self, images):
                harness.calls['ocr'] += 1
                return [harness.block_text(image) for image in images]

            async def recognize(self, image, lines, config, verbose):
                harness.calls['ocr lines'] += 1
                for line in lines:
                    line.text, line.prob, line.assigned_direction = f'行{int(line.pts[:, 0].min())}', 0.9, 'v'
                return list(lines)

        class Lama:
            async def infer(self, page, only):
                harness.calls['inpaint'] += 1
                return await run_cpu(page.inpaint, lambda width, height, image, mask: image, only)

        async def model(instance, device):
            return instance
        layout, fonts, lama = Layout(), Fonts(), Lama()
        monkeypatch.setattr(koharu_page, 'layout_model', lambda device: model(layout, device))
        monkeypatch.setattr(koharu_page, 'fonts_model', lambda device: model(fonts, device))
        monkeypatch.setattr(koharu_page, 'lama_model', lambda device: model(lama, device))
        monkeypatch.setattr(koharu_page, 'dispatch_detection', lines)
        monkeypatch.setitem(ocr_cache, Ocr.hayai, Reader())


@pytest.fixture
def harness(monkeypatch):
    return KoharuHarness(monkeypatch)


def test_a_fresh_run_letters_every_page_and_returns_its_data(harness):
    fresh = harness.run(koharu(), RAWS)
    assert fresh.calls == {'detect': 2, 'fonts': 2, 'ocr': 2, 'translate': 2, 'inpaint': 2}
    assert set(fresh.reuse) == {'prepare', 'detect', 'ocr', 'translate', 'inpaint', 'render'}
    data, blobs = record(fresh)
    assert set(data) == {'found', 'styles', 'regions'} and not blobs
    assert [item['label'] for item in data['found']] == ['text', 'bubble']
    assert data['styles'] == [{'gothic': 0.75, 'mincho': 0.25}]
    assert data['regions'] == [{'text': '原文101', 'tr': 'sugoi reads 原文101.'}]
    for index, raw in enumerate(RAWS):
        original = np.array(Image.open(io.BytesIO(raw)))
        changed = (fresh.outputs[index] != original).any(axis=-1)
        assert changed.any(), 'the page was lettered'
        ys, xs = np.nonzero(changed)
        assert 60 <= xs.min() and xs.max() <= 340 and 40 <= ys.min() and ys.max() <= 260, 'inside its balloon only'


def test_sound_effects_and_font_styles_are_detection_s(harness):
    plain = koharu(**{'detector.font_styles': False})
    fresh = harness.run(plain, RAWS)
    assert 'fonts' not in fresh.calls and 'styles' not in record(fresh)[0]
    old, new = (stages.resolve(config, stages.runtime_values({})) for config in (plain, koharu(**{'detector.sound_effects': True})))
    assert [stage for stage in new['builds'] if stage != 'prepare' and any(
        old['config']['detector'][field.split('.')[1]] != new['config']['detector'][field.split('.')[1]]
        for field in new['fields'][stage] if field.startswith('detector.'))] == ['detect']


def test_a_rerun_from_the_render_restores_everything_before_it(harness):
    fresh = harness.run(koharu(), RAWS)
    resumed, pages = harness.rerun(fresh, koharu(), koharu(), RAWS, force='render')
    assert [page_data.unpack(page)[0]['from'] for page in pages] == ['render', 'render']
    assert resumed.calls == {'inpaint': 2}, 'no network but the clean-up, which always runs'
    assert resumed.reuse['detect'] == resumed.reuse['ocr'] == resumed.reuse['translate'] == {'reused': 2, 'ran': 0}
    for index in range(2):
        np.testing.assert_array_equal(resumed.outputs[index], fresh.outputs[index])
        assert record(resumed, index)[0] == record(fresh, index)[0], 'restored data passes through unchanged'


def test_a_translator_change_keeps_detection_and_ocr(harness):
    fresh = harness.run(koharu(), RAWS)
    changed = koharu(**{'translator.translator': Translator.jparacrawl})
    resumed, pages = harness.rerun(fresh, koharu(), changed, RAWS)
    assert page_data.unpack(pages[0])[0]['from'] == 'translate'
    assert resumed.calls == {'translate': 2, 'inpaint': 2}
    reference = harness.run(changed, RAWS)
    for index in range(2):
        np.testing.assert_array_equal(resumed.outputs[index], reference.outputs[index])
    assert record(resumed)[0]['regions'][0]['tr'].startswith('jparacrawl reads ')


def test_an_ocr_change_with_the_same_text_keeps_the_translation(harness):
    fresh = harness.run(koharu(), RAWS)
    resumed, pages = harness.rerun(fresh, koharu(), koharu(), RAWS, force='ocr')
    assert resumed.calls == {'ocr': 2, 'translate': 2, 'inpaint': 2}, 'a forced stage runs everything from it'
    old, new = koharu(), koharu(**{'ocr.prob': 0.5})
    resumed, pages = harness.rerun(fresh, old, new, RAWS)
    assert page_data.unpack(pages[0])[0]['from'] == 'ocr' and 'translate' in page_data.unpack(pages[0])[0]['keep']
    assert resumed.calls == {'ocr': 2, 'inpaint': 2} and resumed.reuse['translate'] == {'reused': 2, 'ran': 0}


def test_a_page_without_lettering_comes_back_as_it_is(harness):
    fresh = harness.run(koharu(), [BLANK, RAWS[0]])
    assert record(fresh)[0] == {'end': 'detect', 'found': []}
    np.testing.assert_array_equal(fresh.outputs[0], np.array(Image.open(io.BytesIO(BLANK))))
    assert 'tr' in record(fresh, 1)[0]['regions'][0]


def test_data_of_the_other_path_is_not_restored(harness):
    old = harness.run(config_for(), RAWS)                 # lines and regions, from the other detector
    mixed = [page_data.pack({**page_data.unpack(old.data[i])[0], 'from': 'render', 'keep': []},
                            page_data.unpack(old.data[i])[1]) for i in range(2)]
    resumed = harness.run(koharu(), RAWS, mixed)
    assert resumed.calls == {'detect': 2, 'fonts': 2, 'ocr': 2, 'translate': 2, 'inpaint': 2}


def test_the_study_layers_rebuild_the_page(harness):
    study = koharu(study_mode_generation='text_and_image')
    fresh = harness.run(study, RAWS)
    assert fresh.layered == {0, 1}, 'each page comes back as its study layers alone'
    plain = harness.run(koharu(), RAWS)
    for index in range(2):
        # The layers over their bg, which travels as WebP q95, are the page the plain run drew.
        difference = np.abs(fresh.outputs[index].astype(int) - plain.outputs[index].astype(int))
        assert difference.mean() < 0.5 and difference.max() < 48
        [bubble] = fresh.study[index]['bubbles']
        assert bubble['tr'] and bubble['style']['fontSize'] > 0 and 'shape' in bubble


def test_every_function_the_path_runs_is_in_a_build(monkeypatch, harness):
    async def inline_cpu(fn, *args, **kwargs):
        return fn(*args, **kwargs)
    for module in (pipeline, koharu_page, sys.modules[__name__]):
        monkeypatch.setattr(module, 'run_cpu', inline_cpu)
    monkeypatch.setattr(pipeline, 'submit_gpu', lambda coro, lane=0: coro)
    seen = set()

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code.co_filename.startswith(str(PACKAGE)):
            seen.add((str(Path(frame.f_code.co_filename).resolve()), frame.f_code.co_qualname))
    configs = [koharu(study_mode_generation='text_and_image'), koharu(study_mode_generation='text_only'),
               lined(study_mode_generation='text_only')]
    sys.setprofile(profile)
    try:
        for config in configs:
            harness.run(config, RAWS)
    finally:
        sys.setprofile(None)
    files, callables = _declared(configs)
    missing = sorted(f'{Path(p).relative_to(PACKAGE.parent).as_posix()}:{q}' for p, q in seen
                     if not _covered((p, q), files, callables))
    assert not missing, 'ran on the Koharu path but in no stage build:\n  ' + '\n  '.join(missing)


# ── What the server tells clients, and what it fits itself ─────────────────────────────────────
def test_the_pre_dictionary_is_ocr_s_on_this_path():
    def builds(config, pre_dict):
        return stages.stage_builds(config, {**stages.runtime_values({}), 'pre_dict': pre_dict})
    changed = {stage for stage, build in builds(koharu(), 'a').items() if build != builds(koharu(), 'b')[stage]}
    assert changed == {'ocr'}
    assert set(builds(koharu(), 'a')) == {'prepare', 'detect', 'ocr', 'translate', 'inpaint', 'render'}


def test_the_other_path_s_builds_do_not_read_the_koharu_parts():
    specs = [stages.build_spec(stage, config_for()) for stage in stages.STAGES]
    assert not any('koharu' in name for spec in specs for name in spec['modules'] + spec['callables'] + list(spec['models']))
    assert all('koharu' not in spec['files'] for spec in specs)


def test_a_line_ocr_gives_way_to_one_that_reads_whole_texts():
    assert stages.fitted(koharu(**{'ocr.ocr': Ocr.ocr48px})).ocr.ocr == Ocr.hayai
    assert stages.fitted(koharu(**{'ocr.ocr': Ocr.mocr_fast})).ocr.ocr == Ocr.mocr_fast
    assert stages.fitted(config_for(**{'ocr.ocr': Ocr.ocr48px})).ocr.ocr == Ocr.ocr48px
    assert stages.fitted(lined(**{'ocr.ocr': Ocr.ocr48px})).ocr.ocr == Ocr.hayai, 'a text without lines is read whole'


def test_the_capabilities_say_what_goes_with_the_detector():
    from server import capabilities
    by_id = {stage['id']: stage for stage in capabilities.document()['stages']}
    detector = next(item for item in by_id['detect']['implementations'] if item['id'] == 'koharu')
    assert detector['available'] and set(detector['provides']) == {'inpaint', 'render'}
    offered = {item['id'] for item in by_id['ocr']['implementations'] if 'requires' not in item}
    assert offered == {'hayai', 'mocr_fast', 'mocr_tflite'}, 'the models that read a whole text from one crop'
    applies = {param['key']: param.get('applies', {}).get('detector.detector')
               for stage in by_id.values() for param in stage['params']}
    assert applies['detector.sound_effects'] == applies['detector.font_styles'] == ['koharu', 'koharu_lines']
    assert 'koharu' not in applies['detector.detection_size'] and 'koharu' not in applies['inpainter.inpainting_size']
    with_lines = next(item for item in by_id['detect']['implementations'] if item['id'] == 'koharu_lines')
    assert with_lines['available'] and with_lines['provides'] == detector['provides']
    assert 'koharu_lines' in applies['detector.detection_size'], 'the default detector reads its own options there'
    assert 'koharu_lines' not in applies['inpainter.inpainting_size']
    assert all('koharu_lines' not in item['requires']['detector.detector']
               for item in by_id['ocr']['implementations'] if 'requires' in item)
    assert applies['translator.target_lang'] is None and applies['render.uppercase'] is None


# ── With the default detector's lines (Detector.koharu_lines) ──────────────────────────────────
class Line:
    def __init__(self, x0, y0, x1, y1):
        self.xyxy = (x0, y0, x1, y1)
        self.pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def found(label, x0, y0, x1, y1):
    return {'label': label, 'score': 0.9, 'bbox': [x0, y0, x1, y1], 'mask': None}


def test_a_line_is_read_where_the_layout_has_a_text_for_it_or_nothing():
    image = np.full((200, 300, 3), 255, np.uint8)
    image[150:170, 200:260] = 0
    image[154:166, 204:256] = 255                        # a line of light paper in a dark frame: less ink than paper
    inside, effect, loose = Line(10, 10, 30, 90), Line(110, 10, 130, 90), Line(200, 150, 260, 170)
    detections = [found('text', 5, 5, 60, 95), found('onomatopoeia', 100, 5, 140, 95), found('bubble', 0, 0, 70, 100)]
    kept, read = koharu_lines.join(detections, [inside, effect, loose], image, sound_effects=False)
    assert read == [inside, loose], "a sound effect's line is not read when sound effects are not"
    assert [item['label'] for item in kept] == ['text', 'bubble', 'text'], 'and the sound effect leaves the page'
    made = kept[-1]
    assert made['bbox'] == [200.0, 150.0, 261.0, 171.0] and made['score'] < 0.05
    mask = np.frombuffer(made['mask']['pixels'], np.uint8).reshape(made['mask']['height'], made['mask']['width'])
    assert mask[0, 0] == 255 and mask[10, 30] == 0, 'its mask is the ink of its lines'
    kept, read = koharu_lines.join(detections, [inside, effect, loose], image, sound_effects=True)
    assert read == [inside, effect, loose] and len(kept) == 4


def test_lines_that_touch_make_one_text_and_far_ones_their_own():
    image = np.full((200, 300, 3), 255, np.uint8)
    image[20:80:2, 20:60] = 0
    lines = [Line(20, 20, 60, 40), Line(20, 44, 60, 64), Line(200, 150, 260, 170)]
    kept, read = koharu_lines.join([], lines, image, sound_effects=False)
    assert [item['bbox'] for item in kept] == [[20.0, 20.0, 61.0, 65.0], [200.0, 150.0, 261.0, 171.0]]


def test_each_line_goes_to_the_block_that_holds_it_in_reading_order():
    blocks = [{'block': 'down', 'box': [100, 0, 200, 300], 'vertical': True},
              {'block': 'across', 'box': [300, 0, 500, 100], 'vertical': False},
              {'block': 'unread', 'box': None, 'vertical': False}]
    left, right = Line(110, 10, 130, 290), Line(170, 10, 190, 290)
    top, bottom, nowhere = Line(310, 10, 490, 30), Line(310, 60, 490, 80), Line(600, 0, 620, 20)
    assert koharu_lines.assign(blocks, [left, bottom, top, right, nowhere]) == {
        'down': [right, left], 'across': [top, bottom]}


def test_a_text_is_read_by_its_lines_and_keeps_them(harness):
    fresh = harness.run(lined(study_mode_generation='text_only'), RAWS)
    assert fresh.calls == {'detect': 2, 'lines': 2, 'fonts': 2, 'ocr lines': 2, 'translate': 2, 'inpaint': 2}
    data, blobs = record(fresh)
    assert set(data) == {'found', 'styles', 'lines', 'read', 'regions'} and not blobs
    assert [line['text'] for line in data['lines']] == ['行160', '行190', '行220'] and sorted(data['read']) == [0, 1, 2]
    [region] = data['regions']
    assert sorted(region['lines']) == [0, 1, 2]
    assert region['text'] == ''.join(data['lines'][index]['text'] for index in region['lines'])
    assert region['tr'] == f"sugoi reads {region['text']}."
    [bubble] = fresh.study[0]['bubbles']
    assert bubble['src'] == '\n'.join(data['lines'][index]['text'] for index in region['lines'])
    assert bubble['line_ids'] == region['lines']


def test_a_text_with_no_line_is_read_whole(harness, monkeypatch):
    async def none(key, image, *args):
        return [], None, None
    monkeypatch.setattr(koharu_page, 'dispatch_detection', none)
    fresh = harness.run(lined(), RAWS)
    assert fresh.calls['ocr'] == 2 and 'ocr lines' not in fresh.calls
    data = record(fresh)[0]
    assert data['lines'] == [] and data['regions'] == [{'text': '原文101', 'tr': 'sugoi reads 原文101.'}]


def test_lines_the_layout_has_no_text_for_become_a_text(harness):
    extra = PIXELS.copy()
    extra[100:201, 20:35] = 0                         # a bar of lettering left of the balloon
    harness.layout = lambda image: DETECTIONS
    fresh = harness.run(lined(), [png(extra)])
    data = record(fresh)[0]
    assert [item['label'] for item in data['found']] == ['text', 'bubble', 'text']
    assert len(data['lines']) == 4 and len(data['regions']) == 2
    alone = next(region for region in data['regions'] if len(region['lines']) == 1)
    assert alone['text'] == '行20' and alone['tr'] == 'sugoi reads 行20.'
    assert (fresh.outputs[0][100:201, 20:35] != 0).any(), 'it was cleaned and lettered like any other'


def test_a_rerun_restores_the_lines_with_the_rest(harness):
    study = lined(study_mode_generation='text_only')
    fresh = harness.run(study, RAWS)
    resumed, pages = harness.rerun(fresh, study, study, RAWS, force='render')
    assert resumed.calls == {'inpaint': 2}
    for index in range(2):
        np.testing.assert_array_equal(resumed.outputs[index], fresh.outputs[index])
        assert record(resumed, index)[0] == record(fresh, index)[0]
        assert resumed.study[index]['bubbles'] == fresh.study[index]['bubbles'], 'its lines too'
    resumed, pages = harness.rerun(fresh, lined(), lined(), RAWS, force='ocr')
    assert resumed.calls == {'ocr lines': 2, 'translate': 2, 'inpaint': 2}, 'the lines are detection\'s, restored'
    assert record(resumed)[0] == record(fresh)[0]


def test_the_two_koharu_detectors_differ_in_detection_and_ocr_only():
    runtime = stages.runtime_values({})
    alone, with_lines = stages.stage_builds(koharu(), runtime), stages.stage_builds(lined(), runtime)
    assert set(alone) == set(with_lines)
    assert {stage for stage in alone if alone[stage] != with_lines[stage]} == {'detect', 'ocr'}
    spec = stages.build_spec('detect', lined())
    assert {'detector:koharu_lines', 'detector:default'} <= set(spec['models'])


def test_data_without_lines_is_not_restored_for_the_lines_option(harness):
    alone = harness.run(koharu(), RAWS)
    sent = [page_data.pack({**page_data.unpack(alone.data[i])[0], 'from': 'render', 'keep': []}) for i in range(2)]
    resumed = harness.run(lined(), RAWS, sent)
    assert resumed.calls['detect'] == 2 and resumed.calls['lines'] == 2
