"""A gallery uploaded in parts starts on its first part: the job runs the pages it has while the
rest arrive, and its chunks are the ones a whole upload would have been cut into."""
import io
import types

import pytest
from PIL import Image

import server.gallery_jobs as gj
import server.main as main


def _page(size=8):
    buf = io.BytesIO()
    Image.new('RGB', (size, size)).save(buf, 'PNG')
    return buf.getvalue()


class _Job:
    def __init__(self, token):
        self.token, self.status, self.last_poll, self.queue = token, 'running', 0.0, 0


def _sched(monkeypatch, total, arrived, cap=10, translator='deepseek'):
    """A scheduled job of `total` pages of which the first `arrived` are in."""
    monkeypatch.setattr(gj, '_sched', {})
    monkeypatch.setattr(gj, '_sched_order', [])
    config = types.SimpleNamespace(translator=types.SimpleNamespace(translator=translator))
    req = types.SimpleNamespace(state=types.SimpleNamespace(client_ip='127.0.0.1', key='local'))
    images = [_page() for _ in range(arrived)] + [None] * (total - arrived)
    sj = gj._SchedJob(_Job('t'), req, images, config, cap, None)
    gj._sched['t'] = sj
    return sj


def _chunks(sj, solo=True, split=1):
    out = []
    while sj.has_work:
        out.append(sj.take_range(solo, split))
    return out


def test_a_whole_upload_is_cut_as_before(monkeypatch):
    sj = _sched(monkeypatch, 40, 40)
    assert not sj.uploading
    assert _chunks(sj) == [(0, 10), (10, 20), (20, 40)]              # the last 24 or fewer go out together
    assert sj.complete


def test_a_chunk_goes_out_once_its_pages_are_in(monkeypatch):
    sj = _sched(monkeypatch, 40, 8)
    assert sj.uploading and not sj.has_work and not sj.complete      # 8 of the first chunk's 10
    assert gj.add_pages('t', 8, [_page() for _ in range(8)])
    assert sj.arrived == 16 and _chunks(sj) == [(0, 10)]             # the second chunk still lacks 4
    assert not sj.complete
    gj.add_pages('t', 16, [_page() for _ in range(24)])
    assert not sj.uploading and _chunks(sj) == [(10, 20), (20, 40)]
    assert sj.complete


def test_a_small_job_stays_one_chunk(monkeypatch):
    """Up to SMALL_JOB_PAGES a job alone is not split, so it waits for all of its pages."""
    sj = _sched(monkeypatch, 20, 16)
    assert not sj.has_work
    gj.add_pages('t', 16, [_page() for _ in range(4)])
    assert _chunks(sj) == [(0, 20)]


def test_a_translator_that_is_never_split_waits_for_every_page(monkeypatch):
    sj = _sched(monkeypatch, 40, 32, translator='chatgpt')
    assert not sj.has_work
    gj.add_pages('t', 32, [_page() for _ in range(8)])
    assert _chunks(sj) == [(0, 40)]


def test_pages_count_from_the_start_without_a_gap(monkeypatch):
    sj = _sched(monkeypatch, 40, 8)
    gj.add_pages('t', 16, [_page() for _ in range(8)])               # the third part before the second
    assert sj.arrived == 8 and not sj.has_work
    gj.add_pages('t', 8, [_page() for _ in range(8)])
    assert sj.arrived == 24 and _chunks(sj) == [(0, 10), (10, 20)]


def test_a_part_sent_twice_changes_nothing(monkeypatch):
    sj = _sched(monkeypatch, 40, 8)
    first = sj.images[0]
    assert gj.add_pages('t', 0, [_page(16) for _ in range(8)])
    assert sj.images[0] is first and sj.arrived == 8
    assert len(sj.page_sizes) == 8


def test_page_data_and_sizes_follow_the_pages(monkeypatch):
    sj = _sched(monkeypatch, 24, 8)
    assert sj.pages is None and sj.page_mp == {'median': 0.0, 'max': 0.0}
    gj.add_pages('t', 8, [_page(1000), _page(2000)], [None, b'data'])
    assert sj.pages[9] == b'data' and sj.pages[8] is None and len(sj.pages) == 24
    assert sj.page_mp['max'] == 4.0 and len(sj.page_sizes) == 10


def test_a_part_keeps_the_job_alive_and_wakes_the_scheduler(monkeypatch):
    sj = _sched(monkeypatch, 40, 8)
    gj._sched_event.clear()
    sj.last_part = sj.job.last_poll = 0.0
    gj.add_pages('t', 8, [_page()])
    assert sj.last_part > 0 and sj.job.last_poll == sj.last_part and gj._sched_event.is_set()


def test_a_poll_says_how_many_pages_are_in(monkeypatch):
    import json
    sj = _sched(monkeypatch, 40, 8)
    job = gj.GalleryJob('t')
    job.total, job.task = 40, sj

    def arrived():
        body = job.poll(0)
        return json.loads(body[5:5 + int.from_bytes(body[1:5], 'big')])['arrived']

    assert arrived() == 8
    sj.job = job
    gj.add_pages('t', 8, [_page() for _ in range(8)])
    assert arrived() == 16
    job.task = None                                                  # a job with no scheduler entry has them all
    assert arrived() == 40


def test_pages_outside_the_job_and_jobs_that_ended(monkeypatch):
    sj = _sched(monkeypatch, 16, 8)
    with pytest.raises(ValueError):
        gj.add_pages('t', 12, [_page() for _ in range(8)])
    assert not gj.add_pages('gone', 8, [_page()])
    sj.cancelled = True
    assert not gj.add_pages('t', 8, [_page()])


# ── the start endpoint ───────────────────────────────────────────────────────────────────

@pytest.fixture
def start(monkeypatch):
    from fastapi.testclient import TestClient
    calls = {'started': [], 'added': [], 'jobs': set()}

    async def start_job(req, transform, conf, images, *args, pages=None, **kwargs):
        calls['started'].append((images, pages))
        calls['jobs'].add('x')
        return {'token': 'x', 'started': True}

    def add_pages(token, first, images, pages=None):
        calls['added'].append((token, first, len(images), pages))
        return True
    monkeypatch.setattr(main, 'start_gallery_job', start_job)
    monkeypatch.setattr(main.gallery_jobs, 'add_pages', add_pages)
    monkeypatch.setattr(main.gallery_jobs, 'get', lambda token: object() if token in calls['jobs'] else None)
    monkeypatch.setattr(main.gallery_jobs, '_uploads', {})
    monkeypatch.setattr(main, '_local_worker', {'recycle': True})
    client = TestClient(main.app, client=('127.0.0.1', 5555))

    def post(part, n, token='x', stage=None, **data):
        files = [('image', ('p.png', _page(), 'image/png')) for _ in range(n)]
        files += [('stage', ('s.bin', s, 'application/octet-stream')) for s in (stage or [])]
        return client.post('/translate/gallery/start', files=files,
                           data={'job_token': token, 'part': part, 'parts': 3, **data})
    return post, calls


def test_the_first_part_starts_the_job_with_room_for_the_rest(start):
    post, calls = start
    r = post(0, 8, first=0, total=20, stage=[b'd'] + [b''] * 7)
    assert r.status_code == 200 and r.json() == {'token': 'x', 'started': True}
    images, pages = calls['started'][0]
    assert len(images) == 20 and all(images[:8]) and images[8:] == [None] * 12
    assert pages == [b'd'] + [None] * 19


def test_later_parts_are_handed_to_the_running_job(start):
    post, calls = start
    post(0, 8, first=0, total=20)
    r = post(1, 8, first=8, total=20)
    assert r.json() == {'token': 'x', 'started': True, 'existing': True}
    assert calls['added'] == [('x', 8, 8, None)] and len(calls['started']) == 1
    assert post(0, 8, first=0, total=20).json()['existing']          # the first part again: no second job
    assert len(calls['started']) == 1


def test_a_later_part_of_a_job_that_is_gone_is_refused(start):
    post, calls = start
    r = post(1, 8, token='lost', first=8, total=20)
    assert r.status_code == 409 and not calls['started'] and not calls['added']


def test_a_part_past_the_job_is_refused(start):
    post, calls = start
    assert post(2, 8, first=16, total=20).status_code == 400


def test_parts_that_do_not_say_where_they_sit_wait_for_the_last(start):
    post, calls = start
    assert post(0, 8).json() == {'token': 'x', 'part': 0, 'received': True}
    assert post(1, 8).json()['received'] and not calls['started']
    assert post(2, 4).json() == {'token': 'x', 'started': True}
    assert len(calls['started'][0][0]) == 20 and all(calls['started'][0][0])
