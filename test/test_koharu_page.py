"""The page model the Koharu parts work on (shiori_koharu.Book/Page): a page's stages on a
drawn page, with the networks stood in for, so no weights are needed."""
import asyncio
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

import shiori_koharu


def ppm(image: np.ndarray) -> bytes:
    return b'P6\n%d %d\n255\n' % (image.shape[1], image.shape[0]) + image.tobytes()


def drawn_page():
    '''A white page with a black-ringed balloon holding three bars of "lettering", and the
    detections a layout network would give for it.'''
    page = Image.new('RGB', (400, 300), 'white')
    draw = ImageDraw.Draw(page)
    draw.ellipse((60, 40, 340, 260), fill='white', outline='black', width=3)
    for x in (160, 190, 220):
        draw.rectangle((x, 100, x + 14, 200), fill='black')
    pixels = np.asarray(page)
    ink = (pixels[100:201, 160:235].sum(-1) < 128).astype(np.uint8) * 255
    balloon = Image.new('L', (400, 300), 0)
    ImageDraw.Draw(balloon).ellipse((60, 40, 340, 260), fill=255)
    inside = np.asarray(balloon)[40:261, 60:341]
    detections = [
        {'label': 'text', 'score': 0.9, 'bbox': [160.0, 100.0, 235.0, 201.0],
         'mask': {'x': 160, 'y': 100, 'width': 75, 'height': 101, 'pixels': ink.tobytes()}},
        {'label': 'bubble', 'score': 0.9, 'bbox': [60.0, 40.0, 341.0, 261.0],
         'mask': {'x': 60, 'y': 40, 'width': 281, 'height': 221, 'pixels': inside.tobytes()}},
    ]
    return pixels, detections


def blocks(layers, parent=None):
    for layer in layers:
        if layer['kind'] == 'block':
            yield layer, parent
        yield from blocks(layer.get('children', []), layer['kind'])


def detected_page():
    pixels, detections = drawn_page()
    page = shiori_koharu.Book().add(ppm(pixels))
    found = page.found(detections, True)
    return pixels, page, found


def test_a_page_takes_its_scan_and_its_size():
    pixels, _ = drawn_page()
    page = shiori_koharu.Book().add(ppm(pixels))
    assert page.size() == (400, 300)
    assert json.loads(page.scene())['layers'] == []


def test_detection_writes_a_block_in_its_balloon_with_its_font_reading():
    _, page, found = detected_page()
    crops = found.crops()
    # Five margins a lettering, each an RGB crop of the scan.
    assert len(crops) == 5
    assert all(len(data) == width * height * 3 for width, height, data in crops)
    # Each lettering's reading is its crops' readings averaged, and is what a later run restores.
    kernels = found.read([{'gothic': 0.9, 'mincho': 0.1}] * len(crops))
    assert found.letterings() == 1 and kernels == [{'gothic': pytest.approx(0.9), 'mincho': pytest.approx(0.1)}]
    page.detected(found, kernels, 'a detector')
    [(block, parent)] = list(blocks(json.loads(page.scene())['layers']))
    assert parent == 'balloon'
    assert block['role'] == 'text'
    assert block['source']['direction'] == 'vertical'
    assert block['attributes']['koharu']['detection']['kernels'] == {'gothic': pytest.approx(0.9), 'mincho': pytest.approx(0.1)}
    with pytest.raises(ValueError):
        page.detected(found, kernels, 'a detector')   # written once


def test_ocr_crops_follow_the_blocks_and_texts_reach_the_translator():
    _, page, found = detected_page()
    page.detected(found, [None], 'a detector')
    [(block, (width, height, data))] = page.crops()
    assert (width, height) == (75, 101) and len(data) == width * height * 3
    assert page.sources() == []   # nothing read yet
    page.recognized([(block, 'こんにちは')], 'ja', 'an ocr')
    [source] = page.sources()
    assert source == {'block': block, 'text': 'こんにちは', 'language': 'ja', 'sfx': False,
                      'box': [160.0, 100.0, 235.0, 201.0], 'size': pytest.approx(15, abs=3), 'vertical': True}


def test_lettering_on_flat_paper_is_cleaned_without_the_network():
    pixels, page, found = detected_page()
    page.detected(found, [None], 'a detector')

    def network(width, height, image, mask):
        raise AssertionError('flat paper needs no network')

    cleaned = page.inpaint(network)
    assert cleaned == {'blocks': 1, 'color': 1, 'smooth': 0, 'model': 0}


def test_the_network_redraws_what_the_fill_tiers_leave():
    '''Lettering over a busy ground goes to the network, a window at a time, each window RGB
    with a mask of its size; what comes back is kept under the block's mask only.'''
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    pixels[100:201, 160:235] = 0
    ink = np.full((101, 75), 255, np.uint8)
    detections = [{'label': 'onomatopoeia', 'score': 0.9, 'bbox': [160.0, 100.0, 235.0, 201.0],
                   'mask': {'x': 160, 'y': 100, 'width': 75, 'height': 101, 'pixels': ink.tobytes()}}]
    page = shiori_koharu.Book().add(ppm(pixels))
    page.detected(page.found(detections, False), [None], 'a detector')
    seen = []

    def network(width, height, image, mask):
        assert len(image) == width * height * 3 and len(mask) == width * height
        seen.append((width, height))
        hole = np.frombuffer(mask, np.uint8).reshape(height, width)
        drawn = np.frombuffer(image, np.uint8).reshape(height, width, 3).copy()
        drawn[hole > 0] = (10, 200, 30)
        return drawn.tobytes()

    [(block, _)] = list(blocks(json.loads(page.scene())['layers']))
    assert block['role'] == 'sfx'
    # A clean-up of other blocks only leaves this one's lettering as drawn.
    assert page.inpaint(network, [])['blocks'] == 0 and not seen
    cleaned = page.inpaint(network, [block['id']])
    assert cleaned['blocks'] == 1 and cleaned['model'] == 1 and len(seen) >= 1


def test_a_translation_is_drawn_in_its_balloon_and_reported():
    pixels, page, found = detected_page()
    page.detected(found, [None], 'a detector')
    [(block, _)] = page.crops()
    page.recognized([(block, 'こんにちは')], 'ja', 'an ocr')
    page.inpaint(lambda width, height, image, mask: image)
    page.translated([(block, 'Hello there!')], 'en', 'a translator')
    width, height, drawn, bare, texts = page.render(True)
    assert (width, height) == (400, 300)
    drawn, bare = (np.frombuffer(data, np.uint8).reshape(300, 400, 4)[..., :3] for data in (drawn, bare))
    [text] = texts
    assert text['block'] == block and text['size'] > 0 and text['fill'] == (0, 0, 0)
    x0, y0, x1, y1 = text['box']
    assert 60 <= x0 < x1 <= 341 and 40 <= y0 < y1 <= 261, 'set inside the balloon'
    assert len(text['room']) >= 3
    # The page without its lettering differs from the page only where the text was drawn, and
    # holds none of the original's ink there.
    ys, xs = np.nonzero((drawn != bare).any(axis=-1))
    assert xs.size and x0 - 1 <= xs.min() and xs.max() <= x1 + 1 and y0 - 1 <= ys.min() and ys.max() <= y1 + 1
    assert bare[100:201, 160:235].min() > 200


def test_lama_window_pads_blends_and_keeps_the_size():
    '''KoharuLama._window: padded to 8, the generator's output kept under the mask, the
    rest of the window untouched, at the window's own size.'''
    torch = pytest.importorskip('torch')
    from manga_translator.inpainting.koharu_lama import KoharuLama

    class Half(torch.nn.Module):
        def forward(self, image, mask):
            assert image.shape[-2] % 8 == 0 and image.shape[-1] % 8 == 0
            return torch.full_like(image, 0.5)

    lama = KoharuLama.__new__(KoharuLama)
    lama.device, lama.generator = torch.device('cpu'), Half()
    image = np.random.default_rng(1).integers(0, 255, (37, 53, 3), dtype=np.uint8)
    mask = np.zeros((37, 53), np.uint8)
    mask[10:20, 10:30] = 255
    out = np.frombuffer(lama._window(53, 37, image.tobytes(), mask.tobytes()), np.uint8).reshape(37, 53, 3)
    assert (out[mask == 0] == image[mask == 0]).all()
    assert (out[mask > 0] == 127).all()   # 0.5 * 255, truncated as upstream's tensors are
