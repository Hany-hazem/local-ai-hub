"""Run from Strata's terminal/ folder (needs its `serve` package): .venv/bin/python <this file>"""
import os
import sys
from types import SimpleNamespace

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import strata_split
from serve.replicas import ReplicaEngine
from serve.server import CTX_SLACK


class Fake:
    def __init__(self, ctx, batch):
        self.max_context = self.known_ctx = ctx
        self.batch, self.up, self.last, self.got, self.unloaded, self.restarted = batch, True, {}, [], True, 0

    def alive(self):
        return self.up

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.got.append((len(ids), min(max_new, max_new)))
        yield 1


strata_split.install(ReplicaEngine, CTX_SLACK)
strata_split.clamp(Fake, CTX_SLACK)
big, small = Fake(512_000, 3), Fake(192_000, 2)
r = ReplicaEngine([big, small])
assert (r.max_context, r.known_ctx, r.batch) == (512_000, 512_000, 5)

long, short = list(range(300_000)), list(range(5_000))
r.inflight[0] = 3                                        # the big card is full, yet a long chat must wait for it
assert r.route(long) == 0 and r.inflight == [4, 0]
assert r.route(short) == 1 and r.inflight == [4, 1]      # a short one takes the free small card
assert r.route(list(range(170_000))) == 1
r.tl.max_new = 400_000                                   # answers get 16K of room: 170K no longer fits, 5K still does
assert r.route(list(range(176_000))) == 0

r.inflight[:] = [3, 0]
assert list(r.generate(short, 500_000, {}, None)) == [1]  # an unlimited answer is cut to the small card's own room
assert small.got == [(5_000, 192_000 - CTX_SLACK - 5_000)] and r.inflight == [3, 0]

chat = list(range(1_000_000, 1_100_000))                  # a 100K chat the big card holds waits for it, though the small card is free
r.router.note(0, chat)
r.inflight[:] = [3, 0]
assert r.route(chat + [1, 2, 3]) == 0
assert r.route(list(range(2_000_000, 2_100_000))) == 1   # a new chat of that size still takes the free card
big.up = False
assert r.route(chat) == 1                                # and the chat moves when its card is down
big.up = True

r.load_tokens = 30_000                                    # the hub's setting: a busy big card sends what is quick to read to the small one
fresh = lambda n, at: list(range(at, at + n))
r.inflight[:] = [0, 0]
assert r.route(fresh(6_000, 3_000_000)) == 0             # both free: the fast card
assert r.route(fresh(6_000, 4_000_000)) == 1             # the fast card is busy
r.inflight[:] = [1, 0]
assert r.route(fresh(20_000, 5_000_000)) == 0            # too slow to read on the small card
r.inflight[:] = [0, 0]
small.up = False
assert r.route(short) == 0 and r.max_context == 512_000
small.up, big.up = True, False
assert r.route(long) == -1                               # never the small card, even with the big one down
assert r.inflight[1] == 0
print("ok")
