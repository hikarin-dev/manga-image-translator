"""Account keys: a key the gate does not know by name may be one an account's device holds.

The account service (a project of its own) is asked whose key it is, with a secret only the
two servers hold. An answer is kept for a few minutes, so a device that is translating costs
one question now and then and not one per request. While the account service cannot be
reached, an answer already held stands in for some hours, and a key not seen before is told
to come back shortly. The job is recorded under ``acct:<id>``, never the key.

  MT_ACCOUNT_URL      the account service's API, e.g. https://translate.example.org/account/api
                      (empty = off: no key is ever sent anywhere)
  MT_ACCOUNT_SECRET   the secret shared with it (the value of its SERVER_SECRET)
"""
import asyncio
import hashlib
import logging
import os
import time
from typing import NamedTuple

import httpx
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger('edge')

# What every account key begins with: nothing else is ever sent to be asked about.
KEY_PREFIX = 'shiori_'
FRESH_S = 5 * 60          # an answer is trusted this long without asking again
UNKNOWN_S = 60            # "no such key", likewise (a wrong key retried must not become a flood)
STALE_S = 6 * 3600        # how old an answer may be while the account service is unreachable
TIMEOUT_S = 5
MOST_HELD = 5000


class Unavailable(Exception):
    """The account service gave no usable answer, and none is held for this key."""


class Suspended(Exception):
    """The key is an account's, and that account may not translate."""


class Account(NamedTuple):
    """Whose a key is: the name its jobs are recorded under, and the id of the account's plan."""
    name: str
    plan: str


class AccountKeys:
    def __init__(self, url: str, secret: str, ask=None, clock=time.monotonic, transport=None):
        self.url = (url or '').strip().rstrip('/')
        self.secret = (secret or '').strip()
        self._ask = ask or self._ask_service
        self._clock = clock
        self._transport = transport
        self._held = {}       # sha256 of a key -> (answer or None, when)
        self._asking = {}     # sha256 of a key -> the question in flight

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.secret)

    async def resolve(self, presented: str) -> Account | None:
        """The account this key is, or None if it is no account's key.
        Raises Suspended, or Unavailable when nobody could say."""
        if not self.enabled or not presented.startswith(KEY_PREFIX) or len(presented) > 200:
            return None
        digest = hashlib.sha256(presented.encode('utf-8')).hexdigest()
        held, now = self._held.get(digest), self._clock()
        if held and now - held[1] < (FRESH_S if held[0] else UNKNOWN_S):
            return self._account(held[0])
        # One question per key at a time, however many requests are waiting on it.
        asking = self._asking.get(digest)
        if asking is None:
            asking = self._asking[digest] = asyncio.ensure_future(self._ask(presented))
            asking.add_done_callback(lambda _: self._asking.pop(digest, None))
        try:
            answer = await asyncio.shield(asking)
        except Unavailable:
            if held and held[0] and now - held[1] < STALE_S:
                return self._account(held[0])
            raise
        if len(self._held) >= MOST_HELD:
            for old in sorted(self._held, key=lambda d: self._held[d][1])[:MOST_HELD // 10]:
                del self._held[old]
        self._held[digest] = (answer, self._clock())
        return self._account(answer)

    @staticmethod
    def _account(answer) -> Account | None:
        if answer is None:
            return None
        if answer.get('state') != 'active':
            raise Suspended()
        return Account(f'acct:{answer["account"]}', str(answer.get('plan') or ''))

    async def _ask_service(self, key: str):
        """The account service's answer for a key ({account, state, plan, limits}), None for a key
        it does not know. Anything else it says, or silence, is Unavailable."""
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S, transport=self._transport) as client:
                reply = await client.post(f'{self.url}/server/verify', json={'key': key},
                                          headers={'authorization': f'Bearer {self.secret}'})
        except Exception as e:
            logger.warning(f'account service unreachable: {type(e).__name__}')
            raise Unavailable() from None
        try:
            said = reply.json()
        except ValueError:
            said = None
        if reply.status_code == 200 and isinstance(said, dict) and isinstance(said.get('account'), str):
            return said
        # Only its own "no such key" means that: a 404 of another kind is an address set wrong.
        if reply.status_code == 404 and isinstance(said, dict) and said.get('error') == 'key':
            return None
        logger.warning(f'account service answered {reply.status_code}'
                       + (' - MT_ACCOUNT_SECRET is not its SERVER_SECRET' if reply.status_code == 401 else ''))
        raise Unavailable()


KEYS = AccountKeys(os.getenv('MT_ACCOUNT_URL', ''), os.getenv('MT_ACCOUNT_SECRET', ''))
