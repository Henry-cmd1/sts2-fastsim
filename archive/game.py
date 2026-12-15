"""High-level API for search code (Go-Explore / Summit, per-seed deck search, gym rollouts).

    game = open_game(archive, runner, seed, prefix, checkpoints="every")   # resumes from the cache
    state = game.state                                                   # state after `prefix`
    state = game.step(request)                                           # one more request (recorded)
    game.play(decide, rng)                                               # play on with a policy
    game.finish(score=..., outcome=...)                                  # store the trace + tree stats

`prefix` is the list of state-changing requests (after start_run) that leads to the node of interest.
Everything played, including the prefix, is recorded, so the tree knows the whole path. When the
checkpoint cache holds a prefix of `prefix`, only the remaining requests are replayed.
"""
from .session import RecordingRunner, resume

TERMINAL = {"game_over"}


class Game:
    def __init__(self, rec, state, resumed_depth, replayed):
        self.rec, self.state = rec, state
        self.resumed_depth, self.replayed = resumed_depth, replayed
        self.done = False
        self.via_reload = False

    @property
    def requests(self):
        return self.rec.requests

    @property
    def node(self):
        return self.rec.archive.path(self.rec.seed, self.rec.requests, self.rec.character, self.rec.ascension)[-1]

    def step(self, request):
        self.state = self.rec.send(request)
        if self.state.get("type") == "error" or self.state.get("decision") in TERMINAL:
            self.done = True
        return self.state

    def play(self, decide, rng=None, max_steps=3000):
        """Play with `decide(state, rng) -> request` until the game ends or max_steps."""
        steps = 0
        while not self.done and steps < max_steps:
            self.step(decide(self.state, rng))
            steps += 1
        return self.state

    def checkpoint(self):
        """Store a checkpoint at the current node (only valid at a map_select decision)."""
        if self.state.get("decision") != "map_select":
            return False
        return self.rec.checkpoint()

    def finish(self, score=None, outcome=None, **kw):
        return self.rec.finish(score=score, outcome=outcome, **kw)


def open_game(archive, runner, seed, prefix=(), character="Ironclad", ascension=0, source="self", policy_id=None,
              checkpoints="none", **kw):
    """Bring `runner` to the state after `prefix` (using cached checkpoints) and return a recording Game."""
    prefix = list(prefix)
    hit = archive.best_checkpoint(seed, prefix, character, ascension)
    if hit is None:
        state = runner.send({"cmd": "start_run", "character": character, "ascension": ascension, "seed": seed})
        depth, head = 0, []
    else:
        depth, _, save, sha = hit
        state = runner.send({"cmd": "load_save", "json": save})
        head = prefix[:depth]
        if not archive.resume_exact:
            # A game continued after a reload is not known to equal live play on this build (the summit
            # sprint treats them as different): record the reload as an edge, so the subtree is honest.
            head = head + [{"cmd": "load_save", "ckpt": sha}]
    rec = RecordingRunner(runner, archive, seed, character, ascension, source, policy_id, checkpoints,
                          prefix_requests=head, **kw)
    for request in prefix[depth:]:
        state = rec.send(request)
    game = Game(rec, state, depth, len(prefix) - depth)
    game.via_reload = hit is not None and not archive.resume_exact
    if state.get("type") == "error" or state.get("decision") in TERMINAL:
        game.done = True
    return game
