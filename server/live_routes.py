"""HTTP surface of live translation sessions (server.live_sessions): open, add, poll, close.

Form-encoded like /translate/gallery/start. A session belongs to the key that opened it, or to the
address when the caller has no key; to anyone else it does not exist (404, as for a session that
was closed or timed out). Opening goes through the same admission as a gallery start (one start,
and one job for as long as the session is open); adding pages does not.
"""
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from server import edge, gallery_jobs, live_sessions


def _owner(req: Request) -> str:
    key = str(getattr(req.state, 'key', '') or '')
    return ('key:' + key) if key else ('ip:' + str(getattr(req.state, 'client_ip', '') or ''))


def _session(req: Request, session: str) -> live_sessions.LiveSession:
    s = live_sessions.find(session, _owner(req))
    if s is None:
        raise HTTPException(404, detail='no such live session')
    return s


def make_router(parse_config) -> APIRouter:
    """The routes. `parse_config` turns a client's config JSON into a Config, or raises a 400:
    the server's own, so a session reads a config exactly as a gallery start does."""
    router = APIRouter(tags=['api', 'live'])

    @router.post('/translate/live/open', response_description='Open a live session: `config`, `batch_size`, `capture` and `source_url` as for /translate/gallery/start. Counts as one job start. Returns {session, limits}.')
    async def open_live(req: Request, config: str = Form('{}'), batch_size: int = Form(0),
                        capture: bool = Form(True), source_url: str = Form('')) -> dict:
        conf = parse_config(config)
        if gallery_jobs.benchmark_conflict(False):
            raise HTTPException(409, detail='benchmark isolation requires an idle translation server')
        external = bool(getattr(req.state, 'external', False))
        client_ip = str(getattr(req.state, 'client_ip', '') or '')
        if external:
            plan = str(getattr(req.state, 'plan', '') or '')
            # An account's plan, once the edge resolves one (until then there is none to pass).
            rejected = edge.check_admission(client_ip, 0, plan) if plan else edge.check_admission(client_ip, 0)
            if rejected:
                raise HTTPException(rejected[0], detail=rejected[1])
        s = live_sessions.open_session(
            owner=_owner(req), client_ip=client_ip, key=str(getattr(req.state, 'key', '') or ''),
            config=conf, batch_size=batch_size, capture=capture, source_url=source_url, external=external)
        return {'session': s.id, 'limits': {
            'pages': live_sessions.MAX_PAGES if external else None,
            'waiting': live_sessions.MAX_WAITING if external else None,
            'max_page_bytes': edge.MAX_PAGE_BYTES if external else None,
            'idle_s': live_sessions.IDLE_S}}

    @router.post('/translate/live/add', response_description='Add pages (`image` files, optional `key` per image) to a session. Returns {indexes, pages}: each image\'s index in the session, in the order sent.')
    async def add_live(req: Request, session: str = Form(...), image: list[UploadFile] = File(...),
                       key: list[str] = Form(None)) -> dict:
        s = _session(req, session)
        if key is not None and len(key) != len(image):
            raise HTTPException(400, detail='keys must match the images one to one')
        images = [await f.read() for f in image]
        if s.external:
            err = edge.validate_pages(images)
            if err:
                raise HTTPException(413, detail=err)
        try:
            indexes = s.add(images, key)
        except live_sessions.Refused as e:
            raise HTTPException(e.status, detail=e.detail)
        return {'indexes': indexes, 'pages': s.pages}

    @router.post('/translate/live/poll', response_class=Response, response_description='Short poll: a status-7 metadata frame, then the page frames (9/5/6) and page-failed frames (8) past `since`, numbered in the session.')
    async def poll_live(req: Request, session: str = Form(...), since: int = Form(0)) -> Response:
        return Response(content=_session(req, session).poll(since), media_type='application/octet-stream')

    @router.post('/translate/live/close')
    async def close_live(req: Request, session: str = Form(...)) -> dict:
        live_sessions.close(_session(req, session))
        return {'closed': True}

    return router
