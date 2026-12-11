"""A page on the Koharu path: read, cleaned and lettered by Koharu's parts.

The path is chosen with the detector (config.Detector.koharu, stages.pipeline_path). Its layout
model finds a page's texts, sound effects, balloons and panels, which only Koharu's own clean-up
and lettering can use, so the three come as one: the inpainter and renderer settings are not read
on it, and it has no merge, mask or bubbles stage (stages.applies).

With Detector.koharu_lines the default detector runs beside the layout model, for its lines
(koharu_lines): a text is then read line by line and keeps its lines, and lines the layout model
has no text for become a text.

A page is a shiori_koharu.Page of its job's Book, upstream's scene in memory. The networks run
here, in torch (the layout model, the font model, the OCR model, LaMa on a clean-up's windows);
everything on the page's pixels and geometry is upstream's Rust (shiori-koharu/, see its
UPSTREAM.md). A job's pages share one Book because upstream letters a page by its book: the
dialogue's face and weight are pooled over the pages detected so far.

The stages, as the gallery pipeline calls them: `read` (detect and ocr, or their restore from the
page's saved data), then translation, which is the server's own and sees each text as a `Text`,
then `clean` (inpaint) and `letter` (render).
"""
import asyncio
import time

import numpy as np

from . import koharu_lines
from .config import Detector
from .detection import detector_cache, dispatch as dispatch_detection, get_detector
from .inpainting import inpainter_cache
from .ocr import get_ocr
from .rendering import koharu_files
from .stages import lined
from .utils import ModelWrapper
from .utils.executors import run_cpu
from .utils.textblock import TextBlock

# What the page's scene names as having made each part.
LAYOUT = 'Koharu Layout HighRes'
LAMA = 'LaMa'
# The font model's and the clean-up's keys in the detectors' and the inpainters' caches, which
# idle models are unloaded from by key.
FONTS_KEY = 'koharu_fonts'
LAMA_KEY = 'koharu_lama'

_installed = False


def new_book():
    """An empty book. The first one has the renderer fetch its fonts through koharu_files."""
    global _installed
    import shiori_koharu
    if not _installed:
        koharu_files.install()
        _installed = True
    return shiori_koharu.Book()


def ppm(image: np.ndarray) -> bytes:
    """An RGB uint8 page as a binary PPM, which costs nothing to make or to read."""
    return b'P6\n%d %d\n255\n' % (image.shape[1], image.shape[0]) + np.ascontiguousarray(image).tobytes()


class Text:
    """One text of a page, as translation, the page's saved data and the Study payload read it:
    the attributes of a merged region they use, and no more. `block` is its id on the page;
    `lines`, the lines it was read from, in reading order (none for a text read whole).
    `measured` is the size upstream measured its glyphs at, which source_text weighs against the
    lines' regions (`lines`, as a merged region has them) for the size its original is shown at."""

    def __init__(self, index: int, block: str, text: str, source: dict = None, lines=()):
        source = source or {}
        self.block = block
        self.text = text
        self.sfx = bool(source.get('sfx'))
        box = source.get('box')
        self.xyxy = [int(round(v)) for v in box] if box else None
        self.measured = float(source.get('size') or 0)
        self.font_size = int(round(self.measured))
        self.source_direction = 'v' if source.get('vertical') else 'h'
        self.translation = ''
        self.target_lang = None
        self._region_id = index
        ids = [getattr(line, '_line_id', None) for line in lines]
        self._line_ids = [] if None in ids else ids
        if lines:
            self.texts = [line.text for line in lines]
            self.lines = [line.pts for line in lines]


def models(config):
    """(tool, key) of each network a page's reading uses, as idle models are unloaded by."""
    used = [('detection', Detector.koharu), ('detection', FONTS_KEY), ('ocr', config.ocr.ocr)]
    if lined(config):
        used.append(('detection', Detector.default))
    return used


async def _loaded(model: ModelWrapper, device: str) -> ModelWrapper:
    await model.load(device)
    return model


async def layout_model(device: str):
    return await _loaded(get_detector(Detector.koharu), device)


async def fonts_model(device: str):
    if FONTS_KEY not in detector_cache:
        from .detection.koharu_fonts import KoharuFonts
        detector_cache[FONTS_KEY] = KoharuFonts()
    return await _loaded(detector_cache[FONTS_KEY], device)


async def lama_model(device: str):
    if LAMA_KEY not in inpainter_cache:
        from .inpainting.koharu_lama import KoharuLama
        inpainter_cache[LAMA_KEY] = KoharuLama()
    return await _loaded(inpainter_cache[LAMA_KEY], device)


async def _lines(image, config, device):
    """The default detector's lines on the page."""
    detector = config.detector
    lines, _, _ = await dispatch_detection(
        Detector.default, image, detector.detection_size, detector.text_threshold, detector.box_threshold,
        detector.unclip_ratio, detector.det_invert, detector.det_gamma_correct, detector.det_rotate,
        detector.det_auto_rotate, device, False)
    return lines


async def _detect(page, image, config, run, device):
    """Detection: the layout network, upstream's layout of what it found on the scan, and each
    lettering's font reading; or the same from the page's saved data, laid out again (the layout
    is upstream's CPU work on the scan, and saved data holds only what the networks gave).
    Returns the lines to read, with koharu_lines; None without."""
    lines = None
    if run is not None and run.restores('detect'):
        detections, kernels = await run_cpu(run.restore_found)
        if lined(config):
            lines = run.restore_lines()
        found = await run_cpu(page.found, detections, False)
        if kernels is None:
            kernels = [None] * found.letterings()
    else:
        layout = await layout_model(device)
        if lined(config):
            # Every sound effect is asked for: a line in one is a sound effect's, wanted or not.
            detections, lines = await asyncio.gather(layout.infer(image, True), _lines(image, config, device))
            detections, lines = await run_cpu(koharu_lines.join, detections, lines, image,
                                              config.detector.sound_effects)
        else:
            detections = await layout.infer(image, config.detector.sound_effects)
        found = await run_cpu(page.found, detections, config.detector.font_styles)
        crops = found.crops()
        kernels = found.read(await (await fonts_model(device)).infer(crops) if crops else [])
        if run is not None:
            await run_cpu(run.found, detections, kernels, lines)
    await run_cpu(page.detected, found, kernels, LAYOUT)
    return lines


async def _recognize(page, image, crops, lines, config, run, device, amend):
    """OCR: each block's reading in the crops' order, (text, lines), from the page's saved data or
    from the OCR model: a block that holds lines is read line by line and its text is theirs
    joined; another is read whole from its crop, and has no lines. `amend` is the pre-dictionary,
    applied to a text as it was read."""
    readings = run.restore_blocks(len(crops)) if run is not None and run.restores('ocr') else None
    if readings is None:
        ocr = get_ocr(config.ocr.ocr)
        if not hasattr(ocr, '_texts'):          # stages.reads_blocks: the server fits the choice before a job
            raise ValueError(f'the {config.ocr.ocr.value} OCR model reads single lines; '
                             f'the Koharu detector needs one that reads a whole text')
        await ocr.load(device)
        members = {}
        if lines:
            # Lines as the detector found them: no grouping of the OCR's own.
            single = config.ocr.model_copy(update={'bubble_ocr': False, 'use_mocr_merge': False})
            read = await ocr.recognize(image, lines, single, False)
            if run is not None:
                run.ocr_done(read)
            members = koharu_lines.assign(await run_cpu(page.blocks), read)
        whole = [index for index, (block, _) in enumerate(crops) if block not in members]
        images = [np.frombuffer(pixels, np.uint8).reshape(height, width, 3)
                  for _, (width, height, pixels) in (crops[index] for index in whole)]
        texts = dict(zip(whole, await ocr._texts(images) if images else []))
        readings = []
        for index, (block, _) in enumerate(crops):
            found = members.get(block, [])
            text = _joined([line.text for line in found]) if found else texts[index]
            readings.append((amend(text), found))
    await run_cpu(page.recognized, [(block, text) for (block, _), (text, _) in zip(crops, readings)], 'und',
                  config.ocr.ocr.value)
    return readings


def _joined(texts):
    """Lines' texts as one, joined as a merged region joins its lines."""
    return TextBlock(np.zeros((len(texts), 4, 2), np.int32), list(texts)).text


async def read(book, image: np.ndarray, config, run, device: str, amend, clock):
    """The page's first half, `image` an RGB uint8 page: detection and OCR. Returns the page and
    its texts, one a block in reading order, a blank one included (it is kept so a later run can
    restore the page's OCR, and is not translated); `(page, None)` for a page without lettering.
    `run` is the page's PageRun, or None; `clock(stage, seconds)` takes each stage's time."""
    page = await run_cpu(book.add, ppm(image))
    started = time.perf_counter()
    lines = await _detect(page, image, config, run, device)
    crops = await run_cpu(page.crops)
    clock('detection', time.perf_counter() - started)
    if not crops:
        return page, None
    started = time.perf_counter()
    readings = await _recognize(page, image, crops, lines, config, run, device, amend)
    blocks = {block['block']: block for block in await run_cpu(page.blocks)}
    texts = [Text(index, block, blocks[block]['text'] if block in blocks else '', blocks.get(block), found)
             for index, ((block, _), (_, found)) in enumerate(zip(crops, readings))]
    clock('ocr', time.perf_counter() - started)
    if run is not None:
        run.blocks_read(texts)
    return page, texts


async def clean(page, texts, device: str) -> dict:
    """Inpainting: the clean-up of `texts`, the ones translation kept. A text it dropped keeps its
    lettering, as on the other path."""
    lama = await lama_model(device)
    return await lama.infer(page, [text.block for text in texts])


def _drawn(text: Text, drawn: dict):
    """What the Study payload reads of a text as it was drawn."""
    x0, y0, x1, y1 = drawn['box']
    text._drawn_rect = (int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1)), int(np.ceil(y1)))
    text.enlarged_xyxy = text._drawn_rect     # where the text was laid, which may be outside its source's box
    if len(drawn['room']) >= 3:
        text._drawn_shape = drawn['room']
    if 'size' in drawn:
        text._drawn_font_size = max(1, int(round(drawn['size'])))
        text._drawn_fg = drawn['fill']
        # Without a stroke the width says so; the colour is then never drawn.
        text._drawn_bg = drawn['stroke'] or (255, 255, 255)
        text._drawn_stroke_width = float(drawn['stroke_width'])
    if drawn.get('font'):
        text._drawn_face = koharu_files.face(drawn['font'])
        text._drawn_faux = (bool(drawn.get('bold')), bool(drawn.get('italic')))
    text._drawn_line_height = float(drawn['line_height'])
    text.alignment = {'start': 'left', 'end': 'right'}.get(drawn['align'], drawn['align'])


async def letter(page, texts, config, cleaned: bool):
    """Rendering: each of `texts` placed and written as upstream's translate stage does once its
    model answered, then the page drawn. Returns the page, RGB, and, when `cleaned`, the same page
    without its lettering, which is what the Study payload shows under each text."""
    target = _tag(texts[0].target_lang or config.translator.target_lang)
    await run_cpu(page.translated, [(text.block, text.translation) for text in texts], target,
                  '+'.join(_translators(config)))
    width, height, pixels, bare, drawn = await run_cpu(page.render, cleaned)
    by_block = {item['block']: item for item in drawn}
    for text in texts:
        if text.block in by_block:
            _drawn(text, by_block[text.block])

    def rgb(data):
        return np.ascontiguousarray(np.frombuffer(data, np.uint8).reshape(height, width, 4)[..., :3])
    return rgb(pixels), rgb(bare) if bare is not None else None


def _translators(config):
    from .stages import translator_keys
    return translator_keys(config)


# The server's language codes whose BCP 47 tag is not the code in lower case.
_TAGS = {'CHS': 'zh-Hans', 'CHT': 'zh-Hant', 'CSY': 'cs', 'NLD': 'nl', 'ENG': 'en', 'FRA': 'fr', 'DEU': 'de',
         'HUN': 'hu', 'ITA': 'it', 'JPN': 'ja', 'KOR': 'ko', 'POL': 'pl', 'PTB': 'pt-BR', 'ROM': 'ro', 'RUS': 'ru',
         'ESP': 'es', 'TRK': 'tr', 'UKR': 'uk', 'VIN': 'vi', 'ARA': 'ar', 'CNR': 'cnr', 'SRP': 'sr', 'HRV': 'hr',
         'THA': 'th', 'IND': 'id', 'FIL': 'fil'}


def _tag(code: str) -> str:
    return _TAGS.get(code, code.lower())
