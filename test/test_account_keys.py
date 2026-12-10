"""Account keys at the gate, against a stand-in account service."""
import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from server import account_keys, edge, gallery_jobs
from server.account_keys import Account, AccountKeys, Suspended, Unavailable

URL, SECRET = 'https://translate.example/account/api', 'the-two-servers-secret'
JANE = {'account': 'jane-id', 'state': 'active', 'plan': 'tier1', 'limits': {}}
AS_JANE = Account('acct:jane-id', 'tier1')


class Service:
    """What the account service would say: an answer per key, or down."""
    def __init__(self, **answers):
        self.answers, self.down, self.asked, self.gate = answers, False, [], None

    async def __call__(self, key):
        self.asked.append(key)
        if self.gate:
            await self.gate.wait()
        if self.down:
            raise Unavailable()
        return self.answers.get(key)


class Clock:
    now = 1000.0
    def __call__(self):
        return self.now


def keys(service, clock=None):
    return AccountKeys(URL, SECRET, ask=service, clock=clock or Clock())


def test_a_known_key_is_named_by_its_account_and_asked_about_once_in_five_minutes():
    service, clock = Service(shiori_jane=JANE), Clock()
    k = keys(service, clock)
    async def run():
        assert await k.resolve('shiori_jane') == AS_JANE
        clock.now += 299
        assert await k.resolve('shiori_jane') == AS_JANE
        assert service.asked == ['shiori_jane']
        clock.now += 1
        assert await k.resolve('shiori_jane') == AS_JANE
        assert service.asked == ['shiori_jane', 'shiori_jane']
    asyncio.run(run())


def test_an_unknown_key_is_refused_and_not_asked_about_again_for_a_minute():
    service, clock = Service(), Clock()
    k = keys(service, clock)
    async def run():
        assert await k.resolve('shiori_nobody') is None
        clock.now += 59
        assert await k.resolve('shiori_nobody') is None
        assert len(service.asked) == 1
        # Made since: found within the minute after.
        service.answers['shiori_nobody'] = JANE
        clock.now += 1
        assert await k.resolve('shiori_nobody') == AS_JANE
    asyncio.run(run())


def test_what_is_no_account_key_is_never_sent_anywhere():
    service = Service()
    async def run():
        for presented in ['', 'the-old-shared-token', 'Shiori_wrong-case', 'shiori_' + 'x' * 200]:
            assert await keys(service).resolve(presented) is None
        # Nor anything at all while account keys are off.
        for url, secret in [('', SECRET), (URL, ''), ('', '')]:
            off = AccountKeys(url, secret, ask=service)
            assert not off.enabled and await off.resolve('shiori_jane') is None
    asyncio.run(run())
    assert service.asked == []


def test_a_removed_key_stops_working_once_the_held_answer_is_five_minutes_old():
    service, clock = Service(shiori_jane=JANE), Clock()
    k = keys(service, clock)
    async def run():
        assert await k.resolve('shiori_jane') == AS_JANE
        del service.answers['shiori_jane']
        clock.now += 300
        assert await k.resolve('shiori_jane') is None
    asyncio.run(run())


def test_a_suspended_account_is_told_so():
    service, clock = Service(shiori_jane={**JANE, 'state': 'banned'}), Clock()
    k = keys(service, clock)
    async def run():
        with pytest.raises(Suspended):
            await k.resolve('shiori_jane')
        with pytest.raises(Suspended):      # from the held answer too
            await k.resolve('shiori_jane')
        assert len(service.asked) == 1
    asyncio.run(run())


def test_account_service_down_a_held_answer_stands_in_for_six_hours_and_a_new_key_waits():
    service, clock = Service(shiori_jane=JANE), Clock()
    k = keys(service, clock)
    async def run():
        assert await k.resolve('shiori_jane') == AS_JANE
        service.down = True
        clock.now += 6 * 3600 - 1
        assert await k.resolve('shiori_jane') == AS_JANE
        with pytest.raises(Unavailable):
            await k.resolve('shiori_new')
        clock.now += 1
        with pytest.raises(Unavailable):
            await k.resolve('shiori_jane')
        # Back up: asked again, and answered.
        service.down = False
        assert await k.resolve('shiori_jane') == AS_JANE
        assert await k.resolve('shiori_new') is None
    asyncio.run(run())


def test_requests_arriving_together_ask_once():
    service = Service(shiori_jane=JANE)
    k = keys(service)
    async def run():
        service.gate = asyncio.Event()
        waiting = [asyncio.ensure_future(k.resolve('shiori_jane')) for _ in range(5)]
        await asyncio.sleep(0)
        service.gate.set()
        assert await asyncio.gather(*waiting) == [AS_JANE] * 5
    asyncio.run(run())
    assert service.asked == ['shiori_jane']


def test_the_question_as_the_account_service_gets_it_and_each_of_its_answers():
    seen = []
    def service(request: httpx.Request):
        asked = json.loads(request.content)
        seen.append((request.method, str(request.url), request.headers['authorization'], asked))
        key = asked['key']
        return {
            'shiori_jane': httpx.Response(200, json=JANE),
            'shiori_nobody': httpx.Response(404, json={'error': 'key'}),
            'shiori_wrong-address': httpx.Response(404, json={'detail': 'Not found'}),
            'shiori_wrong-secret': httpx.Response(401, json={'error': 'secret'}),
            'shiori_broken': httpx.Response(500, text='oops'),
            'shiori_odd': httpx.Response(200, json={'ok': True}),
        }[key]
    k = AccountKeys(URL + '/', SECRET, transport=httpx.MockTransport(service))
    async def run():
        assert await k.resolve('shiori_jane') == AS_JANE
        assert await k.resolve('shiori_nobody') is None
        for key in ['shiori_wrong-address', 'shiori_wrong-secret', 'shiori_broken', 'shiori_odd']:
            with pytest.raises(Unavailable):
                await k.resolve(key)
    asyncio.run(run())
    assert seen[0] == ('POST', URL + '/server/verify', 'Bearer ' + SECRET, {'key': 'shiori_jane'})


def gate(monkeypatch, service, named=None):
    monkeypatch.setattr(edge, 'ACCESS_KEYS', named or {})
    monkeypatch.setattr(account_keys, 'KEYS', keys(service))
    app = FastAPI()
    @app.get('/stats')
    def stats(request: Request):
        return {'key': request.state.key, 'plan': request.state.plan}
    app.add_middleware(edge.EdgeGate)
    return TestClient(app)


def test_at_the_gate_a_job_is_recorded_under_the_account_and_named_keys_are_as_before(monkeypatch):
    service = Service(shiori_jane=JANE, shiori_banned={**JANE, 'state': 'banned'})
    client = gate(monkeypatch, service, {'alices-secret': 'alice'})
    get = lambda token=None: client.get('/stats', headers={'X-Access-Token': token} if token is not None else {})
    assert (get('shiori_jane').status_code, get('shiori_jane').json()) == (200, {'key': 'acct:jane-id', 'plan': 'tier1'})
    # A named key is answered here: the account service hears nothing of it, and it has no plan.
    asked = list(service.asked)
    assert (get('alices-secret').status_code, get('alices-secret').json()) == (200, {'key': 'alice', 'plan': ''})
    assert [get().status_code, get('a-guess').status_code] == [401, 401]
    assert service.asked == asked
    assert (get('shiori_nobody').status_code, get('shiori_nobody').json()) == (401, {'detail': 'access token missing or wrong'})
    assert (get('shiori_banned').status_code, get('shiori_banned').json()) == (403, {'detail': 'account suspended'})
    service.down = True
    assert get('shiori_jane').status_code == 200, 'the held answer stands in'
    assert (get('shiori_new').status_code, get('shiori_new').json()) == (503, {'detail': 'account service unavailable, try again shortly'})


def test_at_the_gate_account_keys_alone_still_ask_for_a_key(monkeypatch):
    client = gate(monkeypatch, Service(shiori_jane=JANE))
    assert client.get('/stats').status_code == 401
    assert client.get('/stats', headers={'X-Access-Token': 'shiori_jane'}).json() == {'key': 'acct:jane-id', 'plan': 'tier1'}


def test_with_account_keys_off_the_gate_is_as_it_was(monkeypatch):
    service = Service(shiori_jane=JANE)
    monkeypatch.setattr(edge, 'ACCESS_KEYS', {'alices-secret': 'alice'})
    monkeypatch.setattr(account_keys, 'KEYS', AccountKeys('', '', ask=service))
    app = FastAPI()
    @app.get('/stats')
    def stats(request: Request):
        return {'key': request.state.key}
    app.add_middleware(edge.EdgeGate)
    client = TestClient(app)
    assert client.get('/stats', headers={'X-Access-Token': 'shiori_jane'}).status_code == 401
    assert client.get('/stats', headers={'X-Access-Token': 'alices-secret'}).json() == {'key': 'alice'}
    assert service.asked == []


def test_a_tier_1_account_may_queue_past_the_per_address_cap_but_not_past_the_server(monkeypatch):
    ip = '203.0.113.7'
    monkeypatch.setattr(edge, '_starts', {})
    monkeypatch.setattr(gallery_jobs, 'live_jobs_for_ip', lambda _: edge.MAX_JOBS_PER_IP)
    monkeypatch.setattr(gallery_jobs, 'live_job_count', lambda: edge.MAX_LIVE_JOBS - 1)
    assert edge.check_admission(ip, 1, 'tier1') is None
    # Every other plan, and a key that is no account's, is held to it as before.
    for plan in ['', 'tier2', 'tier3']:
        assert edge.check_admission(ip, 1, plan) == (429, 'you already have a translation running — wait for it to finish')
    # The server's own cap and the hourly starts still hold a tier 1 account.
    monkeypatch.setattr(gallery_jobs, 'live_job_count', lambda: edge.MAX_LIVE_JOBS)
    assert edge.check_admission(ip, 1, 'tier1')[0] == 503
    monkeypatch.setattr(gallery_jobs, 'live_job_count', lambda: 0)
    for _ in range(edge.MAX_STARTS_PER_HOUR - 1):
        assert edge.check_admission(ip, 1, 'tier1') is None
    assert edge.check_admission(ip, 1, 'tier1') == (429, 'hourly translation limit reached — try again later')
