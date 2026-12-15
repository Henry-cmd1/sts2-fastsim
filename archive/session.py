"""Recording wrapper around a runner client, and resume-from-checkpoint helpers.

A runner client is anything with `send(request) -> response dict` (tools/verify.py's Runner, the main
project's engine.Engine, the fake runner used in tests).
"""
import json
import os
import pathlib
import tempfile

from .store import STATE_CHANGING, canon


class RecordingRunner:
    """Pass-through client that logs every state-changing request into a trace.

    checkpoint policy: "none" | "every" | "stride:N" (a checkpoint at every N-th map_select).
    Checkpoints are taken only at map_select decisions: a save there is lossless (no room to roll
    back), unlike a save inside a fight, which the runner rolls back to before the room.
    """

    def __init__(self, runner, archive, seed, character="Ironclad", ascension=0, source="self",
                 policy_id=None, checkpoints="none", scratch=None, parent_trace=None, parent_step=None,
                 prefix_requests=()):
        self.runner, self.archive = runner, archive
        self.seed, self.character, self.ascension = seed, character, ascension
        self.source, self.policy_id = source, policy_id
        self.parent_trace, self.parent_step = parent_trace, parent_step
        self.requests = list(prefix_requests)   # state-changing requests so far (after start_run)
        self.decisions = [None] * len(self.requests)
        self.policy = checkpoints
        self.maps_seen = 0
        self.scratch = pathlib.Path(scratch or tempfile.gettempdir())
        self.node = None
        self.last_state = None

    def send(self, request):
        state = self.runner.send(request)
        cmd = request.get("cmd")
        if cmd in STATE_CHANGING and cmd not in ("start_run", "load_save"):
            self.requests.append(request)
            self.decisions.append(state.get("decision") if isinstance(state, dict) else None)
        self.last_state = state
        if isinstance(state, dict) and state.get("decision") == "map_select" and self._want_checkpoint():
            self.checkpoint()
        return state

    def _want_checkpoint(self):
        if self.policy == "every":
            return True
        if self.policy.startswith("stride:"):
            self.maps_seen += 1
            return self.maps_seen % int(self.policy.split(":")[1]) == 0
        return False

    def checkpoint(self):
        """Save the game here (must be a map_select) and store it under the current node."""
        path = self.scratch / f"fastsim_ck_{os.getpid()}.json"
        saved = self.runner.send({"cmd": "write_continue_save", "path": str(path)})
        if not saved.get("success"):
            return False
        try:
            text = path.read_text(encoding="utf-8")
        finally:
            path.unlink(missing_ok=True)
        ids = self.archive.path(self.seed, self.requests, self.character, self.ascension)
        self.archive.put_checkpoint(ids[-1], text, kind="map")
        return True

    def finish(self, score=None, outcome=None, tags=(), **kw):
        return self.archive.record_trace(
            self.seed, self.requests, score=score, outcome=outcome, source=self.source, policy_id=self.policy_id,
            character=self.character, ascension=self.ascension, parent_trace=self.parent_trace,
            parent_step=self.parent_step, tags=tags, decisions=self.decisions, **kw)


def resume(archive, runner, seed, requests, character="Ironclad", ascension=0):
    """Bring `runner` to the state after `requests`, as far as the cache allows.

    Returns (state, depth): depth requests are already applied; the caller sends requests[depth:].
    With no stored checkpoint it starts the run from scratch (depth 0).
    """
    hit = archive.best_checkpoint(seed, requests, character, ascension)
    if hit is None:
        state = runner.send({"cmd": "start_run", "character": character, "ascension": ascension, "seed": seed})
        return state, 0
    depth, _, save, _ = hit
    state = runner.send({"cmd": "load_save", "json": save})
    return state, depth


def replay(archive, runner, seed, requests, character="Ironclad", ascension=0):
    """Replay a recorded request list from the start; reload markers ({"cmd": "load_save", "ckpt": sha})
    load the stored blob. Returns the last state."""
    state = runner.send({"cmd": "start_run", "character": character, "ascension": ascension, "seed": seed})
    for request in requests:
        if request.get("cmd") == "load_save" and "ckpt" in request:
            blob = archive.get_blob(request["ckpt"])
            if blob is None:
                raise RuntimeError(f"checkpoint {request['ckpt']} is gone; the trace cannot be replayed")
            state = runner.send({"cmd": "load_save", "json": blob})
        else:
            state = runner.send(request)
    return state


def play_actions(runner, requests, start=0):
    """Send requests[start:] and return the last state."""
    state = None
    for request in requests[start:]:
        state = runner.send(request)
    return state
