"""Live translation sessions (server/live_sessions.py, server/live_routes.py).

Everything runs against a fake executor through the real scheduler (server.gallery_jobs), as
test_aux_pool does: no GPU, no models, no sockets.

Covered:
  * pages come back numbered in the session, under the session's id, never a sub-job's.
  * pages added while a sub-job runs wait, and go out together as the next one.
  * a failed page, and the pages of a sub-job that gave up, are reported as status-8 frames, and
    the session carries on.
  * keys: a retried add translates nothing twice; a failed page's key adds it again.
  * the page cap and the waiting cap (external only), the cursor freeing collected frames.
  * close and the idle limit cancel the running sub-job.
  * over HTTP: one start per session, another key's session does not exist, upload checks.
"""
import asyncio
import json
import pickle
import time
import types

import pytest

import server.edge as edge
import server.gallery_jobs as gj
import server.live_sessions as ls
from server.instance import executor_instances

CONF = types.SimpleNamespace(translator=types.SimpleNamespace(translator='none'))
PNG = b'\x89PNG\r\n\x1a\n'


class FakeExecutor:
    """Emits every page it is given (its bytes as the payload), except pages starting with b'bad',
    which it reports failed in the summary. `die` makes every chunk fail; `gate` holds chunks."""

    gallery_only = False
    priority = 100

    def __init__(self):
        self.busy = False
        self.gate = None
        self.die = False
        self.chunks = []

    @property
    def label(self):
        return 'fake'

    def free_executor(self):
        self.busy = False

    async def sent_gallery_stream(self, images, config, sender, batch_size=0, job_token='', **_):
        self.chunks.append(list(images))
        if self.gate is not None:
            await self.gate.wait()
        if self.die:
            raise RuntimeError('fake executor exploded')
        t = job_token.encode()
        failed = []
        for i, img in enumerate(images):
            if img.startswith(b'bad'):
                failed.append(i)
                continue
            sender(9, bytes([len(t)]) + t + i.to_bytes(4, 'big') + b'DATA')
            sender(5, bytes([len(t)]) + t + i.to_bytes(4, 'big') + img)
            await asyncio.sleep(0)
        sender(0, pickle.dumps({'count': len(images), 'failed': failed, 'telemetry': {'wall': 0.1}}))

    async def cancel_gallery(self, job_token=''):
        pass


@pytest.fixture
def ex(monkeypatch):
    """A fresh scheduler, queue, executor registry and session registry, with one fake executor.
    (Module-level asyncio primitives bind to the first loop that uses them: rebuild them.)"""
    from server import stats
    from server.myqueue import task_queue, running_galleries
    monkeypatch.setattr(stats, 'record_job', lambda *a, **k: None)   # keep logs/jobs.jsonl clean
    gj._sched.clear()
    gj._sched_order.clear()
    gj._last_served.clear()
    gj._jobs.clear()
    gj._inflight_chunks = 0
    gj._sched_started = False
    gj._reaper_started = True
    gj._sched_event = asyncio.Event()
    task_queue.queue.clear()
    task_queue.queue_event = asyncio.Event()
    running_galleries.clear()
    executor_instances.list.clear()
    executor_instances.lock = asyncio.Lock()
    executor_instances.event = asyncio.Event()
    ls._sessions.clear()
    monkeypatch.setattr(ls, '_reaper_started', True)
    monkeypatch.setattr(edge, '_starts', {})
    fake = FakeExecutor()
    executor_instances.register(fake)
    yield fake
    executor_instances.list.clear()
    gj._sched.clear()
    gj._sched_order.clear()
    ls._sessions.clear()


def _open(**kw):
    base = dict(owner='key:a', client_ip='', key='a', config=CONF)
    base.update(kw)
    return ls.open_session(**base)


async def _until(cond, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not cond() and loop.time() < deadline:
        await asyncio.sleep(0.01)
    assert cond(), 'timed out'


def _frames(body: bytes):
    """(meta, [(status, token, index, payload)]) from a poll body."""
    meta, out, off = None, [], 0
    while off < len(body):
        st, size = body[off], int.from_bytes(body[off + 1:off + 5], 'big')
        data = body[off + 5:off + 5 + size]
        off += 5 + size
        if st == 7:
            meta = json.loads(data)
            continue
        tlen = data[0]
        out.append((st, data[1:1 + tlen].decode(), int.from_bytes(data[1 + tlen:5 + tlen], 'big'),
                    data[5 + tlen:]))
    return meta, out


# ── sessions ─────────────────────────────────────────────────────────────────────────────

def test_pages_come_back_numbered_in_the_session(ex):
    async def scenario():
        s = _open()
        assert s.add([b'p0', b'p1', b'p2']) == [0, 1, 2]
        await _until(lambda: s.done == 3)
        return s

    s = asyncio.run(scenario())
    meta, frames = _frames(s.poll(0))
    assert meta == {'cursor': 6, 'status': 'open', 'pages': 3, 'sent': 3, 'done': 3, 'failed': 0, 'queue': 0}
    assert {f[1] for f in frames} == {s.id}, 'frames carry the session id, never a sub-job token'
    assert [(st, i, p) for st, _, i, p in frames if st == 5] == [(5, 0, b'p0'), (5, 1, b'p1'), (5, 2, b'p2')]
    assert sorted(i for st, _, i, _ in frames if st == 9) == [0, 1, 2]
    assert gj._jobs == {}, 'a sub-job is not a job anyone can poll or cancel'


def test_pages_added_while_a_sub_job_runs_go_out_together_next(ex):
    async def scenario():
        ex.gate = asyncio.Event()
        s = _open()
        s.add([b'a0', b'a1'])
        await _until(lambda: len(ex.chunks) == 1)
        assert s.add([b'b0', b'b1', b'b2']) == [2, 3, 4]
        assert s.add([b'c0']) == [5]
        await asyncio.sleep(0.05)
        assert len(ex.chunks) == 1, 'one sub-job at a time'
        assert _frames(s.poll(0))[0]['sent'] == 2
        ex.gate.set()
        await _until(lambda: s.done == 6)
        return s

    s = asyncio.run(scenario())
    assert ex.chunks == [[b'a0', b'a1'], [b'b0', b'b1', b'b2', b'c0']]
    pages = {i: p for st, _, i, p in _frames(s.poll(0))[1] if st == 5}
    assert pages == {0: b'a0', 1: b'a1', 2: b'b0', 3: b'b1', 4: b'b2', 5: b'c0'}


def test_a_failed_page_is_reported_and_the_session_goes_on(ex):
    async def scenario():
        s = _open()
        s.add([b'ok0', b'bad1', b'ok2'])
        await _until(lambda: s.done == 2 and s.sub is None)
        s.add([b'ok3'])
        await _until(lambda: s.done == 3)
        return s

    s = asyncio.run(scenario())
    meta, frames = _frames(s.poll(0))
    assert meta['failed'] == 1
    assert [(i, p) for st, _, i, p in frames if st == ls.FAILED] == [(1, b'')]
    assert [i for st, _, i, _ in frames if st == 5] == [0, 2, 3]


def test_a_sub_job_that_gives_up_fails_its_pages_and_the_session_goes_on(ex):
    async def scenario():
        ex.die = True
        s = _open()
        s.add([b'x0', b'x1'])
        await _until(lambda: len(s.failed) == 2)
        ex.die = False
        assert s.add([b'y2']) == [2]
        await _until(lambda: s.done == 1)
        return s

    s = asyncio.run(scenario())
    _, frames = _frames(s.poll(0))
    failed = [(i, p.decode()) for st, _, i, p in frames if st == ls.FAILED]
    assert [i for i, _ in failed] == [0, 1]
    assert all('Translation failed' in why for _, why in failed)
    assert [i for st, _, i, _ in frames if st == 5] == [2]


def test_keys_make_an_add_safe_to_retry_and_a_failed_page_retryable(ex):
    async def scenario():
        s = _open()
        assert s.add([b'p0', b'bad1'], ['u0', 'u1']) == [0, 1]
        assert s.add([b'p0'], ['u0']) == [0], 'a key already added adds nothing'
        await _until(lambda: s.sub is None and s.done == 1)
        assert s.add([b'p1'], ['u1']) == [2], 'a failed page comes back under a new index'
        await _until(lambda: s.done == 2)
        return s

    s = asyncio.run(scenario())
    assert s.pages == 3
    assert [i for st, _, i, _ in _frames(s.poll(0))[1] if st == 5] == [0, 2]


def test_poll_frees_what_the_client_has_collected(ex):
    async def scenario():
        s = _open()
        s.add([b'p0', b'p1'])
        await _until(lambda: s.done == 2)
        return s

    s = asyncio.run(scenario())
    meta, frames = _frames(s.poll(0))
    assert len(frames) == 4 and meta['cursor'] == 4
    meta, frames = _frames(s.poll(4))
    assert frames == [] and meta['cursor'] == 4 and s.durable == []
    assert _frames(s.poll(0))[0]['cursor'] == 4, 'an old cursor cannot bring freed frames back'


def test_limits_hold_external_sessions_only(ex, monkeypatch):
    monkeypatch.setattr(ls, 'MAX_PAGES', 4)
    monkeypatch.setattr(ls, 'MAX_WAITING', 2)

    async def scenario():
        ex.gate = asyncio.Event()
        s = _open(external=True)
        s.add([b'p0'])
        await _until(lambda: len(ex.chunks) == 1)
        s.add([b'p1', b'p2'])
        with pytest.raises(ls.Refused) as waiting:
            s.add([b'p3'])
        ex.gate.set()
        await _until(lambda: s.done == 3)
        with pytest.raises(ls.Refused) as cap:
            s.add([b'p3', b'p4'])
        local = _open()
        local.add([b'q'] * 5)
        await _until(lambda: local.done == 5)
        return waiting.value, cap.value

    waiting, cap = asyncio.run(scenario())
    assert waiting.status == 429 and cap.status == 413


def test_close_cancels_the_running_sub_job(ex):
    async def scenario():
        ex.gate = asyncio.Event()
        s = _open()
        s.add([b'p0', b'p1'])
        await _until(lambda: len(ex.chunks) == 1)
        sj = gj._sched[s.sub.token]
        s.add([b'p2'])
        ls.close(s)
        assert sj.cancelled, 'the running sub-job is cancelled'
        ex.gate.set()
        await asyncio.sleep(0.1)
        return s

    s = asyncio.run(scenario())
    assert ls.find(s.id, 'key:a') is None
    assert len(ex.chunks) == 1, 'the waiting pages never go out'
    assert s.durable == []


def test_an_idle_session_is_closed(ex):
    async def scenario():
        ex.gate = asyncio.Event()
        idle, busy = _open(), _open()
        idle.add([b'p0'])
        await _until(lambda: len(ex.chunks) == 1)
        sj = gj._sched[idle.sub.token]
        idle.last_seen = time.monotonic() - ls.IDLE_S - 1
        assert ls.reap_idle() == 1
        ex.gate.set()
        return idle, busy, sj

    idle, busy, sj = asyncio.run(scenario())
    assert sj.cancelled
    assert ls.find(idle.id, 'key:a') is None and ls.find(busy.id, 'key:a') is busy


def test_a_session_is_one_job_toward_its_address(ex):
    ip = '203.0.113.5'

    async def scenario():
        ex.gate = asyncio.Event()
        s = _open(client_ip=ip)
        seen = [(ls.idle_count(ip), gj.live_jobs_for_ip(ip))]
        s.add([b'p0'])
        await _until(lambda: len(ex.chunks) == 1)
        seen.append((ls.idle_count(ip), gj.live_jobs_for_ip(ip)))
        ex.gate.set()
        await _until(lambda: s.sub is None and not gj._sched)
        seen.append((ls.idle_count(ip), gj.live_jobs_for_ip(ip)))
        return seen

    assert asyncio.run(scenario()) == [(1, 0), (0, 1), (1, 0)]
    assert ls.idle_count('198.51.100.1') == 0


def test_only_the_owner_finds_a_session(ex):
    async def scenario():
        return _open(owner='key:a')

    s = asyncio.run(scenario())
    assert ls.find(s.id, 'key:a') is s
    assert ls.find(s.id, 'key:b') is None
    assert ls.find('nope', 'key:a') is None


# ── over HTTP ────────────────────────────────────────────────────────────────────────────

def _app():
    """The routes behind a stand-in for the edge: x-ip makes a request external from that
    address, x-key is the key it authenticated with."""
    from fastapi import FastAPI
    from server.live_routes import make_router

    app = FastAPI()
    app.include_router(make_router(lambda raw: CONF))

    async def identity(scope, receive, send):
        if scope['type'] == 'http':
            h = {k.decode().lower(): v.decode() for k, v in scope['headers']}
            scope.setdefault('state', {}).update(
                external='x-ip' in h, client_ip=h.get('x-ip', '127.0.0.1'), key=h.get('x-key', 'local'))
        await app(scope, receive, send)
    return identity


def _poll_until(c, headers, session, cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while True:
        r = c.post('/translate/live/poll', data={'session': session, 'since': 0}, headers=headers)
        assert r.status_code == 200
        meta, frames = _frames(r.content)
        if cond(meta) or time.monotonic() > deadline:
            return meta, frames
        time.sleep(0.02)


def test_http_session_round_trip(ex):
    from fastapi.testclient import TestClient
    h = {'x-ip': '203.0.113.9', 'x-key': 'alice'}
    with TestClient(_app()) as c:
        r = c.post('/translate/live/open', data={'config': '{}', 'capture': 'false'}, headers=h)
        assert r.status_code == 200
        body = r.json()
        sid = body['session']
        assert body['limits'] == {'pages': ls.MAX_PAGES, 'waiting': ls.MAX_WAITING,
                                  'max_page_bytes': edge.MAX_PAGE_BYTES, 'idle_s': ls.IDLE_S}
        files = [('image', ('a.png', PNG + b'0', 'image/png')), ('image', ('b.png', PNG + b'1', 'image/png'))]
        r = c.post('/translate/live/add', data={'session': sid, 'key': ['k0', 'k1']}, files=files, headers=h)
        assert r.json() == {'indexes': [0, 1], 'pages': 2}
        r = c.post('/translate/live/add', data={'session': sid},
                   files=[('image', ('c.png', PNG + b'2', 'image/png'))], headers=h)
        assert r.json() == {'indexes': [2], 'pages': 3}
        meta, frames = _poll_until(c, h, sid, lambda m: m['done'] == 3)
        assert {(i, p) for st, t, i, p in frames if st == 5} == {(0, PNG + b'0'), (1, PNG + b'1'), (2, PNG + b'2')}
        assert len(edge._starts['203.0.113.9']) == 1, 'a session is one start, however many adds'
        assert c.post('/translate/live/close', data={'session': sid}, headers=h).json() == {'closed': True}
        assert c.post('/translate/live/poll', data={'session': sid}, headers=h).status_code == 404


def test_http_another_key_finds_no_session(ex):
    from fastapi.testclient import TestClient
    alice = {'x-ip': '203.0.113.9', 'x-key': 'alice'}
    bob = {'x-ip': '203.0.113.9', 'x-key': 'bob'}
    with TestClient(_app()) as c:
        sid = c.post('/translate/live/open', data={}, headers=alice).json()['session']
        files = [('image', ('a.png', PNG, 'image/png'))]
        assert c.post('/translate/live/add', data={'session': sid}, files=files, headers=bob).status_code == 404
        assert c.post('/translate/live/poll', data={'session': sid}, headers=bob).status_code == 404
        assert c.post('/translate/live/close', data={'session': sid}, headers=bob).status_code == 404
        assert c.post('/translate/live/poll', data={'session': sid}, headers=alice).status_code == 200


def test_http_uploads_are_checked_for_external_callers(ex):
    from fastapi.testclient import TestClient
    h = {'x-ip': '203.0.113.9', 'x-key': 'alice'}
    with TestClient(_app()) as c:
        sid = c.post('/translate/live/open', data={}, headers=h).json()['session']
        r = c.post('/translate/live/add', data={'session': sid},
                   files=[('image', ('a.txt', b'not an image', 'text/plain'))], headers=h)
        assert r.status_code == 413 and 'not a supported image' in r.json()['detail']
        r = c.post('/translate/live/add', data={'session': sid, 'key': ['k0', 'k1']},
                   files=[('image', ('a.png', PNG, 'image/png'))], headers=h)
        assert r.status_code == 400


def test_http_open_is_refused_past_the_hourly_start_limit(ex, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(edge, 'MAX_STARTS_PER_HOUR', 2)
    monkeypatch.setattr(edge, 'MAX_JOBS_PER_IP', 10)
    h = {'x-ip': '203.0.113.9', 'x-key': 'alice'}
    with TestClient(_app()) as c:
        codes = [c.post('/translate/live/open', data={}, headers=h).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


# ── hooked into the server (main.py, edge.py) ────────────────────────────────────────────

def _server(monkeypatch, ip='203.0.113.20'):
    """The real app, called through the tunnel from `ip` with key alice."""
    from fastapi.testclient import TestClient
    from server.main import app
    monkeypatch.setattr(edge, 'ACCESS_KEYS', {'sekrit': 'alice'})
    c = TestClient(app, client=('127.0.0.1', 5555))
    c.headers.update({'cf-connecting-ip': ip, 'x-access-token': 'sekrit'})
    return c


def test_server_serves_live_sessions_through_the_edge(ex, monkeypatch):
    with _server(monkeypatch) as c:
        sid = c.post('/translate/live/open', data={'config': '{}'}).json()['session']
        r = c.post('/translate/live/add', data={'session': sid},
                   files=[('image', ('a.png', PNG + b'0', 'image/png'))])
        assert r.json() == {'indexes': [0], 'pages': 1}
        meta, frames = _poll_until(c, {}, sid, lambda m: m['done'] == 1)
        assert [(i, p) for st, _, i, p in frames if st == 5] == [(0, PNG + b'0')]
        assert ls.find(sid, 'key:alice') is not None, 'the session is the key\'s'
        c.headers['x-access-token'] = 'wrong'
        assert c.post('/translate/live/poll', data={'session': sid}).status_code == 401


def test_an_open_session_counts_toward_the_job_caps(ex, monkeypatch):
    monkeypatch.setattr(edge, 'MAX_JOBS_PER_IP', 1)
    with _server(monkeypatch) as c:
        assert c.post('/translate/live/open', data={}).status_code == 200
        r = c.post('/translate/live/open', data={})
        assert r.status_code == 429 and 'already have a translation running' in r.json()['detail']
    assert edge.check_admission('203.0.113.20', 1) is not None, 'nor may a gallery start'
    monkeypatch.setattr(edge, 'MAX_LIVE_JOBS', 1)
    assert edge.check_admission('198.51.100.7', 1)[0] == 503, 'it holds a place on the server'


def test_a_session_with_a_batch_running_is_still_one_job(ex, monkeypatch):
    monkeypatch.setattr(edge, 'MAX_JOBS_PER_IP', 2)
    ex.gate = asyncio.Event()
    with _server(monkeypatch) as c:
        sid = c.post('/translate/live/open', data={}).json()['session']
        c.post('/translate/live/add', data={'session': sid}, files=[('image', ('a.png', PNG, 'image/png'))])
        _poll_until(c, {}, sid, lambda m: m['sent'] == 1 and ex.chunks)
        assert gj.live_jobs_for_ip('203.0.113.20') == 1 and ls.idle_count('203.0.113.20') == 0
        assert c.post('/translate/live/open', data={}).status_code == 200, 'room for one more'
        assert c.post('/translate/live/open', data={}).status_code == 429
        c.portal.call(ex.gate.set)
