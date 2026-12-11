'''
The files Koharu's renderer fetches while it draws: the fonts it letters each
style in, from the mayocream/fonts dataset at the commit upstream pins (its
index first, then a face the first time a text is set in it). Upstream keeps
its own download store; here they go under models/koharu/, fetched once.
'''

import json
import os
import threading
from urllib.parse import quote

from ..utils import BASE_PATH
from ..utils.generic import download_url_with_progressbar

_lock = threading.Lock()
# Where each fetched file comes from, by its path here: a face drawn is named to the reader by it.
_sources: dict[str, str] = {}
# Each font index read, by its path: a face's PostScript name -> its file and style.
_faces: dict[str, dict[str, dict]] = {}


def _url(kind: str, repository: str, commit: str, file: str) -> str:
    prefix = 'datasets/' if kind == 'dataset' else ''
    return f'https://huggingface.co/{prefix}{repository}/resolve/{commit}/{quote(file)}'


def resolve(kind: str, repository: str, commit: str, file: str) -> str:
    '''The path of `file` of a Hugging Face repository at `commit`, downloaded if it isn't
    there. Called by the renderer on one of its threads; a second caller waits for the first.'''
    folder = os.path.join(BASE_PATH, 'models', 'koharu', f'{repository.split("/")[-1]}@{commit[:8]}')
    path = os.path.join(folder, *file.split('/'))
    _sources[path] = _url(kind, repository, commit, file)
    if os.path.isfile(path):
        return path
    with _lock:
        if not os.path.isfile(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            url = _url(kind, repository, commit, file)
            # Under another name until it's whole: a file at `path` is taken as fetched.
            partial = path + '.part'
            download_url_with_progressbar(url, partial)
            os.replace(partial, path)
    return path


def _index(path: str) -> dict[str, dict]:
    faces = _faces.get(path)
    if faces is None:
        with open(path, encoding='utf-8') as f:
            families = json.load(f).get('families') or []
        faces = {}
        for family in families:
            for weight in family.get('weights') or []:
                for font in weight.get('fonts') or []:
                    if font.get('postscript_name') and font.get('file_name'):
                        faces.setdefault(font['postscript_name'], {
                            'file': font['file_name'],
                            'weight': weight.get('weight') or 400,
                            'style': font.get('style') or 'normal',
                        })
        _faces[path] = faces
    return faces


def face(postscript: str) -> dict | None:
    '''Where the face the renderer letters in under `postscript` comes from, for a reader that
    sets the same text itself: `{name, url, weight, style}`, or None for a face that isn't one of
    the font sets the renderer has fetched (a face installed on this machine).'''
    for path in list(_sources):      # a copy: the renderer's threads add to it
        if os.path.basename(path) != 'index.json' or not os.path.isfile(path):
            continue
        found = _index(path).get(postscript)
        if found:
            file = os.path.join(os.path.dirname(path), *found['file'].split('/'))
            source = _sources.get(file) or _sources[path].rsplit('/', 1)[0] + '/' + quote(found['file'])
            return {'name': postscript, 'url': source, 'weight': found['weight'], 'style': found['style']}
    return None


def install():
    '''Has the renderer fetch its files through `resolve`; once for the process.'''
    import shiori_koharu
    shiori_koharu.set_resolver(resolve)
