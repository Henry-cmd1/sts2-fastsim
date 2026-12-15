"""Smoke test for tools/rollout_search.py with a stub runner/agent (no game needed): the paths that crashed on the
the training PC (rollout_job, horizon plumbing, graded death loss, fast replay) must run end to end."""
import os
import pathlib
import random
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import rollout_search as rs  # noqa: E402


class StubRunner:
    """Fight: player 30 hp, enemy 40 hp. play_card: enemy -8. end_turn: player -5 (-10 after the 3rd turn)."""
    def __init__(self):
        self.s = None
        self.turns = 0

    def view(self):
        s = self.s
        if s["e"] <= 0:
            return {"type": "state", "decision": "map_select"}
        if s["hp"] <= 0:
            return {"type": "state", "decision": "game_over", "victory": False}
        return {"type": "state", "decision": "combat_play", "player": {"hp": s["hp"]},
                "enemies": [{"hp": s["e"]}], "hand": [{"index": 0, "id": "STRIKE"}]}

    def send(self, req):
        c = req["cmd"]
        if c == "batch":
            st = None
            for r in req["requests"]:
                st = self.send(r)
            return st
        if c in ("start_run", "enter_room", "set_player"):
            self.s = {"hp": 30, "e": 40, "turns": 0, "plays": 0}
            return self.view()
        if c in ("set_draw_order", "get_state"):
            return self.view()
        if c == "action":
            if req["action"] == "play_card":
                self.s["e"] -= 8
            else:
                self.s["turns"] += 1
                self.s["hp"] -= 5 if self.s["turns"] < 3 else 10
            return self.view()
        return {"type": "error", "message": "?"}


class StubAgent:
    def __init__(self):
        self.n = 0
        self._pt = None

    def decide(self, state, rng):
        self.n += 1
        if self.n % 2:
            return {"cmd": "action", "action": "play_card", "args": {"card_index": 0, "target_index": 0}}
        return {"cmd": "action", "action": "end_turn", "args": {}}

    def _observe_piles(self, state):
        return [0.0]


class RolloutSmoke(unittest.TestCase):
    def setUp(self):
        rs._w.update(AFTER={"map_select", "game_over"}, shuffled=lambda st, rng: [0], template=None,
                     runner=StubRunner(), pl=type("PL", (), {"make_agent": staticmethod(lambda o: StubAgent())}))
        self.spec = {"seed": "S", "encounter": "E"}

    def test_rollout_job_plain_and_horizon(self):
        first = {"cmd": "action", "action": "end_turn", "args": {}}
        job = (self.spec, 1, [], first, 5, {}, 1, None, False, None)
        out = rs.rollout_job(job)
        self.assertIsNotNone(out["loss"])
        job_h = (self.spec, 1, [], first, 5, {}, 1, None, False, (2, False))
        out_h = rs.rollout_job(job_h)
        self.assertEqual(out_h["loss"], out["loss"])               # check mode plays on: same full loss
        self.assertIn("loss", out_h["x"])                          # and records the estimate
        job_s = (self.spec, 1, [], first, 5, {}, 1, None, False, (2, True))
        out_s = rs.rollout_job(job_s)
        self.assertEqual(out_s["loss"], out_s["x"]["loss"])        # stop mode returns the estimate

    def test_fast_replay_matches_slow(self):
        play_req = {"cmd": "action", "action": "play_card", "args": {"card_index": 0, "target_index": 0}}
        first = {"cmd": "action", "action": "end_turn", "args": {}}
        snap = (None, [0.0])
        job = (self.spec, 1, [play_req], first, 5, {}, 1, snap, True, None)
        out = rs.rollout_job(job)
        self.assertEqual(out["loss"], out["slow"])

    def test_graded_death(self):
        os.environ["ROLLOUT_GRADED"] = "60"
        try:
            self.assertEqual(rs.death_extra(10, 40), 15.0)
        finally:
            os.environ["ROLLOUT_GRADED"] = "0"
        self.assertEqual(rs.death_extra(10, 40), rs.DEATH_EXTRA)


class FakePool:
    def map(self, fn, jobs):
        return [fn(j) for j in jobs]


class SearcherSmoke(unittest.TestCase):
    def setUp(self):
        rs._w.update(AFTER={"map_select", "game_over"}, shuffled=lambda st, rng: [0], template=None,
                     runner=StubRunner(), pl=type("PL", (), {"make_agent": staticmethod(lambda o: StubAgent())}))

    def test_choose_logs_decision(self):
        stats = {"decisions": 0, "searched": 0, "overrides": 0, "rollouts": 0}
        s = rs.Searcher(FakePool(), {"seed": "S", "encounter": "E"}, 1, {}, 5.0, 2, 2, stats)
        s.fast_replay, s.dedupe = True, True
        opts = [{"cmd": "action", "action": "end_turn", "args": {}},
                {"cmd": "action", "action": "play_card", "args": {"card_index": 0, "target_index": 0}},
                {"cmd": "action", "action": "play_card", "args": {"card_index": 1, "target_index": 0}}]
        agent = StubAgent()
        agent.trace = [{"options": opts, "scores": [-0.3, 0.0, -0.1], "s": 0}]
        state = {"decision": "combat_play", "hand": [{"index": 0, "id": "STRIKE"}, {"index": 1, "id": "STRIKE"}],
                 "player": {"hp": 30}, "enemies": [{"hp": 40}]}
        s.choose(state, agent, 0, [])
        self.assertEqual(stats["searched"], 1)
        rec = stats["dlog"][0]
        self.assertAlmostEqual(rec["gap"], 0.1)
        self.assertEqual(rec["n_cands"], 2)      # the two Strikes are one candidate
        self.assertGreater(stats["dedup_skipped"], 0)


if __name__ == "__main__":
    unittest.main()
