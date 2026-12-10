"""The default detector's lines on the Koharu path (config.Detector.koharu_lines).

Koharu's layout model finds a page's texts as whole blocks, and a block is read as one string.
The default detector finds single lines. With both, a text keeps the lines it is written in (it
is read line by line, and the Study payload and feedback go by line, as on the other path), and
lines the layout model has no text for become a text of their own, so nothing the default
detector finds is left out.

`join` runs between the two networks and upstream's layout of what they found: it says which
lines are read, and adds a text detection for each group of lines in no detection. `assign` runs
once the page has its blocks: each line read goes to the block it lies in.
"""
import cv2
import numpy as np

# A line with at least this share of its box inside a detection's box lies in that detection.
INSIDE = 0.5
# The score of a text made from lines: below any the layout model keeps, so that where upstream
# weighs two overlapping texts (koharu_layout_highres/suppress.rs) the model's own is the one kept.
MADE_SCORE = 0.01


def _box(line):
    return tuple(float(value) for value in line.xyxy)


def _share(box, other):
    """The share of `box` that lies inside `other`, both x0, y0, x1, y1."""
    x0, y0, x1, y1 = box
    a0, b0, a1, b1 = other
    width, height = min(x1, a1) - max(x0, a0), min(y1, b1) - max(y0, b0)
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / max(1e-6, (x1 - x0) * (y1 - y0))


def _groups(lines):
    """Lines that touch once each is grown by half its thickness, gathered: one text each."""
    grown = []
    for line in lines:
        x0, y0, x1, y1 = _box(line)
        reach = 0.5 * min(x1 - x0, y1 - y0)
        grown.append((x0 - reach, y0 - reach, x1 + reach, y1 + reach))
    parent = list(range(len(lines)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, a in enumerate(grown):
        for j, b in enumerate(grown[:i]):
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                parent[root(i)] = root(j)
    groups = {}
    for index, line in enumerate(lines):
        groups.setdefault(root(index), []).append(line)
    return list(groups.values())


def _made(group, image):
    """A text detection as the layout network gives one (koharu_layout_model.postprocess), for
    lines it found no text at: their box, and as its mask their ink, the lesser part of what the
    lines cover. Upstream fits a lettering's mask to its glyphs from there, as it does the
    network's. None for lines too small to hold any."""
    height, width = image.shape[:2]
    points = np.concatenate([np.asarray(line.pts, np.int32).reshape(-1, 2) for line in group])
    x0, y0 = (int(v) for v in np.clip(points.min(axis=0), 0, [width - 1, height - 1]))
    x1, y1 = (int(v) for v in np.clip(points.max(axis=0) + 1, 0, [width, height]))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    inside = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(inside, [np.asarray(line.pts, np.int32).reshape(-1, 2) - [x0, y0] for line in group], 255)
    inside = inside > 0
    grey = cv2.cvtColor(np.ascontiguousarray(image[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
    if not inside.any():
        return None
    level, _ = cv2.threshold(grey[inside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark, light = inside & (grey <= level), inside & (grey > level)
    ink = dark if dark.sum() <= light.sum() else light
    return {'label': 'text', 'score': MADE_SCORE, 'bbox': [float(x0), float(y0), float(x1), float(y1)],
            'mask': {'x': x0, 'y': y0, 'width': x1 - x0, 'height': y1 - y0,
                     'pixels': (ink.astype(np.uint8) * 255).tobytes()}}


def join(detections, lines, image, sound_effects: bool):
    """(detections, lines) for the page's layout and its OCR, from what the layout network found
    with its sound effects and the default detector's lines on `image`.

    A line in a text is read. A line in a sound effect is read only with `sound_effects`, and
    without them the sound effects leave the detections, as when the network is not asked for
    them. A line in neither is read too, and each group of such lines is added as a text."""
    texts = [item['bbox'] for item in detections if item['label'] == 'text']
    effects = [item['bbox'] for item in detections if item['label'] == 'onomatopoeia']
    if not sound_effects:
        detections = [item for item in detections if item['label'] != 'onomatopoeia']
    read, loose = [], []
    for line in lines:
        box = _box(line)
        if any(_share(box, other) >= INSIDE for other in texts):
            read.append(line)
        elif any(_share(box, other) >= INSIDE for other in effects):
            if sound_effects:
                read.append(line)
        else:
            read.append(line)
            loose.append(line)
    made = [_made(group, image) for group in _groups(loose)]
    return detections + [item for item in made if item is not None], read


def assign(blocks, lines):
    """Each block's lines in reading order, by block id; `blocks` as Page.blocks gives them. A
    line goes to the block that holds the most of it, and one no block reaches to none. A block
    written down the page is read from its right column to its left; another from its top line."""
    members = {}
    for line in lines:
        box = _box(line)
        best, most = None, 0.0
        for block in blocks:
            share = _share(box, block['box']) if block['box'] else 0.0
            if share > most:
                best, most = block, share
        if best is not None:
            members.setdefault(best['block'], []).append(line)
    vertical = {block['block']: block['vertical'] for block in blocks}
    for block, found in members.items():
        def place(line):
            x0, y0, x1, y1 = _box(line)
            return (-(x0 + x1), y0 + y1) if vertical[block] else (y0 + y1, x0 + x1)
        found.sort(key=place)
    return members
