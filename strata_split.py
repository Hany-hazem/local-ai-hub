#!/usr/bin/env python3
"""Runs Strata's server with one engine per GPU whose context sizes differ (e.g. 400K on the big card, 256K on the small one).

Strata's own replica router assumes equal contexts: it limits every request to the smallest one. Here a request only goes to an
engine it fits, so a long chat always lands on the big card. Same arguments as `python -m serve.server`; run it from Strata's
terminal/ folder. Kept outside Strata's checkout so that updating Strata does not undo it."""
import os
import sys
import types

STICKY = 32768  # a card that holds this many more tokens of the chat than the others keeps it, even with no slot free: waiting beats re-reading
ANSWER_ROOM = 16384  # shortcut: tokens kept free for an answer when choosing a card; a longer answer on the small card stops at its limit
READ_SPEED = (3700, 950)  # shortcut: tokens/s this PC's RTX 4070 Ti SUPER and RTX 3060 read, used until each has read a prompt since the start


class Masked:
    """An engine the router must skip for this request."""
    batch = 1

    def alive(self):
        return False


def install(R, slack: int) -> None:
    plain_route, plain_generate = R.route, R.generate

    def route(self, ids):
        need = len(ids) + slack + min(getattr(self.tl, "max_new", 0), ANSWER_ROOM)
        big = max(e.known_ctx for e in self.engines)
        fit = [e if e.known_ctx >= need or e.known_ctx == big else Masked() for e in self.engines]
        held = [h if e.alive() else 0 for h, e in zip(self.router.matched(ids), fit)]
        home = held.index(max(held))
        if held[home] - max(h for k, h in enumerate(held) if k != home) >= STICKY:
            fit = [e if k == home else Masked() for k, e in enumerate(fit)]
        view = types.SimpleNamespace(**{**self.__dict__, "engines": fit, "heal": lambda: None,  # lists and lock are shared
                                        "prefill_ewma": [v or s for v, s in zip(self.prefill_ewma, READ_SPEED)]})
        k = plain_route(view, ids)
        if any(not e.alive() for e in self.engines):
            self.heal()
        return k

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.tl.max_new = int(max_new)
        yield from plain_generate(self, ids, max_new, sampling, cancel, embeddings)

    R.route, R.generate = route, generate
    R.max_context = property(lambda self: max((e.max_context for e in self.engines if e.alive()), default=0))
    R.known_ctx = property(lambda self: max(getattr(e, "known_ctx", 0) for e in self.engines))


def clamp(Engine, slack: int) -> None:
    """The server sizes an answer for the biggest context; each engine gets no more than its own has room for."""
    plain = Engine.generate

    def generate(self, ids, max_new, *a, **k):
        ctx = getattr(self, "max_context", 0)
        yield from plain(self, ids, min(int(max_new), ctx - slack - len(ids)) if ctx else max_new, *a, **k)
    Engine.generate = generate


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    from serve import replicas, server
    install(replicas.ReplicaEngine, server.CTX_SLACK)
    clamp(server.StrataEngine, server.CTX_SLACK)
    sys.exit(server.main())
