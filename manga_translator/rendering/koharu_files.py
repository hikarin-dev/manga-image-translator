'''
The files Koharu's renderer fetches while it draws: the fonts it letters each
style in, from the mayocream/fonts dataset at the commit upstream pins (its
index first, then a face the first time a text is set in it). Upstream keeps
its own download store; here they go under models/koharu/, fetched once.
'''

import os
import threading
from urllib.parse import quote

from ..utils import BASE_PATH
from ..utils.generic import download_url_with_progressbar

_lock = threading.Lock()


def resolve(kind: str, repository: str, commit: str, file: str) -> str:
    '''The path of `file` of a Hugging Face repository at `commit`, downloaded if it isn't
    there. Called by the renderer on one of its threads; a second caller waits for the first.'''
    folder = os.path.join(BASE_PATH, 'models', 'koharu', f'{repository.split("/")[-1]}@{commit[:8]}')
    path = os.path.join(folder, *file.split('/'))
    if os.path.isfile(path):
        return path
    with _lock:
        if not os.path.isfile(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            prefix = 'datasets/' if kind == 'dataset' else ''
            url = f'https://huggingface.co/{prefix}{repository}/resolve/{commit}/{quote(file)}'
            # Under another name until it's whole: a file at `path` is taken as fetched.
            partial = path + '.part'
            download_url_with_progressbar(url, partial)
            os.replace(partial, path)
    return path


def install():
    '''Has the renderer fetch its files through `resolve`; once for the process.'''
    import shiori_koharu
    shiori_koharu.set_resolver(resolve)
