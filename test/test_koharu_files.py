"""Which file a face the Koharu renderer letters in comes from (no downloads)."""
import json
import os

import pytest

from manga_translator.rendering import koharu_files


@pytest.fixture
def fetched(tmp_path, monkeypatch):
    '''A font set the renderer has fetched: its index and one of its faces, as resolve leaves them.'''
    folder = tmp_path / 'models' / 'koharu' / 'fonts@0123abcd'
    folder.mkdir(parents=True)
    index = {'families': [{'family_name': 'Ashcan BB', 'weights': [
        {'weight': 400, 'fonts': [{'file_name': 'Ashcan BB.otf', 'postscript_name': 'AshcanBB', 'style': 'normal'}]},
        {'weight': 700, 'fonts': [{'file_name': 'Ashcan BB Bold.otf', 'postscript_name': 'AshcanBB-Bold', 'style': 'normal'}]},
    ]}, {'family_name': 'Anime Ace 3 BB', 'weights': [
        {'weight': 400, 'fonts': [{'file_name': 'Anime Ace 3 BB Italic.otf', 'postscript_name': 'AnimeAce3BB-Italic', 'style': 'italic'}]},
    ]}]}
    (folder / 'index.json').write_text(json.dumps(index), encoding='utf-8')
    monkeypatch.setattr(koharu_files, 'BASE_PATH', str(tmp_path))
    monkeypatch.setattr(koharu_files, '_sources', {})
    monkeypatch.setattr(koharu_files, '_faces', {})
    for file in ('index.json', 'Ashcan BB Bold.otf'):
        (folder / file).touch(exist_ok=True)
        koharu_files.resolve('dataset', 'someone/fonts', '0123abcdef', file)
    return folder


def test_a_face_is_named_with_the_address_it_was_fetched_from(fetched):
    assert koharu_files.face('AshcanBB-Bold') == {
        'name': 'AshcanBB-Bold', 'weight': 700, 'style': 'normal',
        'url': 'https://huggingface.co/datasets/someone/fonts/resolve/0123abcdef/Ashcan%20BB%20Bold.otf'}


def test_a_face_of_the_set_not_fetched_yet_is_named_from_the_set(fetched):
    assert koharu_files.face('AnimeAce3BB-Italic') == {
        'name': 'AnimeAce3BB-Italic', 'weight': 400, 'style': 'italic',
        'url': 'https://huggingface.co/datasets/someone/fonts/resolve/0123abcdef/Anime%20Ace%203%20BB%20Italic.otf'}


def test_a_face_of_no_fetched_set_is_none(fetched):
    assert koharu_files.face('ArialMT') is None


def test_no_face_before_any_set_is_fetched(monkeypatch):
    monkeypatch.setattr(koharu_files, '_sources', {})
    assert koharu_files.face('AshcanBB') is None
