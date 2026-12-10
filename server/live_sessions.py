"""Live translation sessions: one start, pages added as the reader scrolls.

A reader translating a page as they read it hands its pictures over a few at a time, for as long
as they read. As gallery jobs, each handful would be a job start, and the per-address start limit
(server.edge) would run out within minutes. A session is opened once, through admission like any
job start, and then takes pages for as long as it is used, up to a page cap.

A session is a wrapper over ordinary gallery jobs (server.gallery_jobs), so the scheduler, the
worker and the aux pool see nothing new. The pages added are numbered in the session's own order
(0, 1, 2, … across every add). Pages waiting go out together as ONE gallery job (a sub-job) when
none of the session's is running: at most one runs at a time, and pages added meanwhile wait and
form the next. A sub-job's frames are rewritten to the session's numbering and its id as they
arrive and are buffered on the session, which the client collects past a cursor, as for a gallery
job. A sub-job is never registered as a job of its own: it can't be polled, cancelled or reaped
from outside; the session's idle limit is its liveness instead.

A session belongs to the key that opened it (its address when there is no key). It is closed by
its client, or after IDLE_S without an add or a poll; closing cancels the running sub-job.

Config (environment):
  MT_LIVE_IDLE_S          seconds without an add or a poll before a session closes (default 120)
  MT_MAX_LIVE_PAGES       pages per session, external clients only            (default 300)
  MT_MAX_LIVE_WAITING     pages waiting for a sub-job, external clients only   (default 60)
"""
import asyncio
import json
import logging
import os
import secrets
import time
import types

from server import gallery_jobs

logger = logging.getLogger('live-sessions')
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter('%(levelname)s: [live-sessions] %(message)s'))
    logger.addHandler(_h)
    logger.propagate = False

IDLE_S = float(os.getenv('MT_LIVE_IDLE_S', '120'))
MAX_PAGES = int(os.getenv('MT_MAX_LIVE_PAGES', '300'))
MAX_WAITING = int(os.getenv('MT_MAX_LIVE_WAITING', '60'))
_REAP_EVERY_S = 5.0

# Frame statuses, as gallery jobs use them (status(1) + size(4 BE) + data), plus one of its own:
# 8 = a page that could not be translated: tokenLen(1) + token + idx(4 BE) + utf-8 reason (may be
# empty). A gallery job reports its failed pages in its final summary; a session has no end, so
# each is reported as it happens.
PAGE_FRAMES = (5, 6, 9)
FAILED = 8


class Refused(Exception):
    """An add the session can't take: (HTTP status, detail)."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _frame(code: int, data: bytes) -> bytes:
    return bytes([code]) + len(data).to_bytes(4, 'big') + data


def _summary(summary) -> bytes:
    """A sub-job's final summary ({count, failed}), as JSON: what the session reads back."""
    return json.dumps(summary if isinstance(summary, dict) else {}).encode('utf-8')


class _SubJob(gallery_jobs.GalleryJob):
    """One batch of a session's pages, run as a gallery job. Page frames go straight to the
    session (renumbered) rather than into this job's own buffer; the job's end tells the session
    which pages failed and lets the next batch go."""

    def __init__(self, session: 'LiveSession', first: int, count: int):
        super().__init__(secrets.token_hex(16))
        self.session = session
        self.first = first            # session index of this job's page 0
        self.total = count
        self.delivered: set[int] = set()

    def put_nowait(self, frame: bytes) -> None:
        code = frame[0] if frame else 1
        if code in PAGE_FRAMES:
            data = frame[5:]
            b = 1 + data[0]
            idx = int.from_bytes(data[b:b + 4], 'big')
            if code == 5:
                self.emitted += 1
                self.delivered.add(idx)
            self.session._page_frame(code, self.first + idx, data[b + 4:])
            return
        super().put_nowait(frame)
        if code in (0, 2):
            self.session._sub_ended(self, frame)


class LiveSession:
    def __init__(self, *, owner: str, client_ip: str, key: str, config, batch_size: int = 0,
                 capture: bool = True, source_url: str = '', external: bool = False):
        self.id = secrets.token_urlsafe(18)
        self._id = self.id.encode('ascii')
        self.owner = owner
        self.client_ip = client_ip
        self.external = external
        self.config = config
        self.batch_size = int(batch_size or 0)
        self.capture = capture
        self.source_url = str(source_url or '')[:2048]
        # What the scheduler reads from a job's request: who it is shared out as (gallery_jobs).
        self.req = types.SimpleNamespace(state=types.SimpleNamespace(client_ip=client_ip, key=key))
        self.last_seen = time.monotonic()
        self.closed = False
        self.pages = 0                # pages added so far; the next one gets this index
        self.sent = 0                 # pages handed to sub-jobs: indexes below it, in order
        self.waiting: list[bytes] = []  # pages sent..pages-1, waiting for the next sub-job
        self.keys: dict[str, int] = {}  # caller key → the page's index
        self.done = 0                 # pages delivered
        self.failed: set[int] = set()
        self.sub: _SubJob | None = None
        self.durable: list[bytes] = []  # page and failure frames, collected by cursor
        self.base = 0                 # cursor of durable[0]

    # ── client → session ──────────────────────────────────────────────────────────────────
    def add(self, images: list, keys: list | None = None) -> list[int]:
        """Take pages; returns each one's index. A key already in the session (and not failed)
        returns that page's index and adds nothing, so a retried add translates nothing twice;
        a failed page's key adds it again under a new index. Limits apply to external clients."""
        self.last_seen = time.monotonic()
        keys = list(keys) if keys else [None] * len(images)
        fresh = [i for i, k in enumerate(keys) if not self._known(k)]
        if self.external:
            if self.pages + len(fresh) > MAX_PAGES:
                raise Refused(413, f'too many pages (max {MAX_PAGES} per live session)')
            if len(self.waiting) + len(fresh) > MAX_WAITING:
                raise Refused(429, f'too many pages waiting (max {MAX_WAITING}) — add more once some are done')
        indexes = []
        for img, k in zip(images, keys):
            if self._known(k):
                indexes.append(self.keys[k])
                continue
            idx = self.pages
            self.pages += 1
            self.waiting.append(img)
            if k is not None:
                self.keys[k] = idx
            indexes.append(idx)
        self._launch()
        return indexes

    def _known(self, k) -> bool:
        return k is not None and k in self.keys and self.keys[k] not in self.failed

    def poll(self, since: int) -> bytes:
        """A status-7 metadata frame (JSON) followed by the frames past the client's cursor.
        Asking from `since` acknowledges, and frees, every frame before it."""
        self.last_seen = time.monotonic()
        since = max(self.base, min(int(since), self.base + len(self.durable)))
        del self.durable[:since - self.base]
        self.base = since
        sub = self.sub
        meta = json.dumps({
            'cursor': self.base + len(self.durable), 'status': 'open',
            'pages': self.pages, 'sent': self.sent, 'done': self.done, 'failed': len(self.failed),
            'queue': sub.queue if sub is not None else 0,
        }, separators=(',', ':')).encode('utf-8')
        return _frame(7, meta) + b''.join(self.durable)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        _sessions.pop(self.id, None)
        self.waiting = []
        self.durable = []
        if self.sub is not None:
            # The scheduler stops it (and the queue forwards the cancel to a running chunk).
            gallery_jobs.cancel(self.sub.token)
            self.sub = None

    # ── sub-jobs → session ────────────────────────────────────────────────────────────────
    def _launch(self) -> None:
        if self.closed or self.sub is not None or not self.waiting:
            return
        sub = self.sub = _SubJob(self, self.sent, len(self.waiting))
        images, self.waiting = self.waiting, []
        self.sent += len(images)
        gallery_jobs.submit(sub, self.req, images, self.config, self.batch_size, _summary,
                            self.source_url, capture=self.capture)

    def _page_frame(self, code: int, idx: int, payload: bytes) -> None:
        if self.closed:
            return
        if code == 5:
            self.done += 1
        self.durable.append(_frame(code, bytes([len(self._id)]) + self._id + idx.to_bytes(4, 'big') + payload))

    def _fail_page(self, idx: int, reason: str) -> None:
        self.failed.add(idx)
        self.durable.append(_frame(FAILED, bytes([len(self._id)]) + self._id + idx.to_bytes(4, 'big')
                                   + reason.encode('utf-8')))

    def _sub_ended(self, sub: _SubJob, frame: bytes) -> None:
        if self.closed or sub is not self.sub:
            return
        if frame[0] == 0:
            try:
                failed = json.loads(frame[5:].decode('utf-8')).get('failed') or []
            except ValueError:
                failed = []
            for i in sorted(set(int(i) for i in failed)):
                self._fail_page(sub.first + i, '')
        else:
            # The job gave up (gallery_jobs._fail): every page it did not deliver is lost.
            reason = frame[5:].decode('utf-8', 'ignore')
            for i in range(sub.total):
                if i not in sub.delivered:
                    self._fail_page(sub.first + i, reason)
        self.sub = None
        self._launch()


# ── registry + idle reaper ───────────────────────────────────────────────────────────────
_sessions: dict[str, LiveSession] = {}
_reaper_started = False


def open_session(**kw) -> LiveSession:
    s = LiveSession(**kw)
    _sessions[s.id] = s
    _ensure_reaper()
    logger.info(f'Live session {s.id[:8]}… opened ({len(_sessions)} open)')
    return s


def find(session_id: str, owner: str) -> LiveSession | None:
    """The session, if it is open and `owner`'s; None otherwise (the two are not told apart)."""
    s = _sessions.get(session_id) if session_id else None
    return s if s is not None and s.owner == owner else None


def close(s: LiveSession, why: str = 'closed by its client') -> None:
    s.close()
    logger.info(f'Live session {s.id[:8]}… {why} ({s.done}/{s.pages} pages done, {len(s.failed)} failed)')


def idle_count(ip: str | None = None) -> int:
    """Open sessions with no sub-job in the scheduler (of one address, or all). The scheduler's
    counts hold a running sub-job, so adding these counts each session as one job, always."""
    return sum(1 for s in _sessions.values() if s.sub is None and (ip is None or s.client_ip == ip))


def reap_idle(now: float | None = None) -> int:
    now = time.monotonic() if now is None else now
    stale = [s for s in _sessions.values() if now - s.last_seen > IDLE_S]
    for s in stale:
        close(s, f'closed: no add or poll for {now - s.last_seen:.0f}s')
    return len(stale)


def _ensure_reaper() -> None:
    global _reaper_started
    if not _reaper_started:
        _reaper_started = True
        asyncio.create_task(_reap_loop())


async def _reap_loop() -> None:
    while True:
        await asyncio.sleep(_REAP_EVERY_S)
        reap_idle()
