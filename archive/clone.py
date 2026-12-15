"""FightClone: "clone a fight state" for search (v12), built on option 2 of docs/CLONING.md.

A mid-combat save does not reload into the fight (loads land on the map before the room), so a clone is
the room-start load plus replay of the action prefix. Reload is deterministic (400/400 on the the training PC) and
costs ~6 ms, a step ~2-5 ms warm, so a clone is ~16-19 ms of runner CPU.

    fc = FightClone(runner, {"cmd": "load_save", "json": text})      # or {"path": ...} / {"mem": ...}
    root = fc.root                                                   # digest of the start state
    child, state = fc.expand(root, request)                          # digest after the request
    fc.state(child)                                                  # stored response of a node

Nodes are keyed by a digest of the *response state*, so different action orders that reach the same
state share one node (transposition table), and `(digest, request)` results are memoised: repeating
a transition costs nothing. The runner is positioned lazily, only when a miss has to be played, by
the cheapest route (continue forward when the target extends the current line, else reload + replay).
"""
import hashlib
import json

VOLATILE = {"size", "time", "timestamp", "save_time", "run_time", "date"}


def canon(request):
    return json.dumps(request, sort_keys=True, separators=(",", ":"))


def default_digest(state):
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if k not in VOLATILE}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x
    return hashlib.sha1(canon(clean(state)).encode("utf-8")).hexdigest()[:20]


class FightClone:
    def __init__(self, runner, load_request, digest=default_digest, max_nodes=200_000, batch=False):
        """`load_request`: the load_save request, or a list [load_save, *setup requests] that always
        runs first (e.g. walking from the room start to the first combat turn). `batch=True` sends
        reload + replay in one `batch` command (fast runner only): one round trip instead of N."""
        self.runner, self.digest, self.batch = runner, digest, batch
        self.load_requests = [dict(r) for r in (load_request if isinstance(load_request, list) else [load_request])]
        self.max_nodes = max_nodes
        self.stats = {"reloads": 0, "replayed": 0, "played": 0, "hits": 0, "misses": 0, "transpositions": 0}
        self._nodes = {}      # digest -> [prefix (list of request dicts), state]
        self._trans = {}      # (digest, canon(request)) -> digest of the result
        self._line = None     # prefix the runner is currently at (list of canon strings), None = unknown
        self._line_reqs = []
        state = self._reload()
        self.root = self.digest(state)
        self._nodes[self.root] = [[], state]

    # ----- runner positioning -----
    def _reload(self):
        self.stats["reloads"] += 1
        state = self._send_many(self.load_requests)
        self._line, self._line_reqs = [], []
        return state

    def _send_many(self, requests):
        if self.batch and len(requests) > 1:
            return self.runner.send({"cmd": "batch", "requests": requests})
        state = None
        for request in requests:
            state = self.runner.send(request)
        return state

    def _goto(self, prefix):
        want = [canon(r) for r in prefix]
        if self._line is not None and self._line == want:
            return
        if self._line is not None and len(want) >= len(self._line) and want[:len(self._line)] == self._line:
            todo = prefix[len(self._line):]
            if todo:
                self._send_many(todo)
        else:
            self.stats["reloads"] += 1
            self._send_many(self.load_requests + list(prefix))
            todo = prefix
        self.stats["replayed"] += len(todo)
        self._line, self._line_reqs = want, list(prefix)

    # ----- API -----
    def state(self, digest):
        return self._nodes[digest][1]

    def prefix(self, digest):
        return list(self._nodes[digest][0])

    def expand(self, digest, request):
        """Apply `request` at node `digest`. Returns (digest of the result, response state)."""
        key = (digest, canon(request))
        hit = self._trans.get(key)
        if hit is not None:
            self.stats["hits"] += 1
            return hit, self._nodes[hit][1]
        self.stats["misses"] += 1
        prefix = self._nodes[digest][0]
        self._goto(prefix)
        state = self.runner.send(request)
        self.stats["played"] += 1
        self._line = self._line + [canon(request)]
        self._line_reqs = self._line_reqs + [request]
        child = self.digest(state)
        if child in self._nodes:
            self.stats["transpositions"] += 1
        elif len(self._nodes) < self.max_nodes:
            self._nodes[child] = [prefix + [request], state]
        else:  # table full: the result is still returned, just not stored for reuse
            return child, state
        self._trans[key] = child
        return child, state

    def rollout(self, digest, decide, rng=None, max_steps=400, terminal=("game_over",)):
        """Play `decide(state, rng) -> request` from a node to the end; every step goes through the cache."""
        state = self._nodes[digest][1]
        for _ in range(max_steps):
            if state.get("type") == "error" or state.get("decision") in terminal:
                break
            digest, state = self.expand(digest, decide(state, rng))
        return digest, state
