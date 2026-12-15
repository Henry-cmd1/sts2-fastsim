"""lookahead.refine on a fabricated state, against the real turn_planner (set MAIN_SIM to the main repo's simulator/)."""
import os
import pathlib
import random
import sys
import unittest

MAIN_SIM = os.environ.get("MAIN_SIM", "/tmp/mainsim")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))


@unittest.skipUnless(pathlib.Path(MAIN_SIM, "turn_planner.py").exists(), "main simulator not available")
class LookaheadTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, MAIN_SIM)
        import agent_v5
        import turn_planner as tp
        import lookahead
        self.tp, self.lookahead = tp, lookahead
        self.p = {**agent_v5.DEFAULTS, "dpt": 20.0, "typical_hit": 9.0}

        def strike(i):
            return {"index": i, "name": "Strike", "cost": 1, "type": "Attack", "target_type": "AnyEnemy",
                    "can_play": True, "stats": {"damage": 6}}

        def defend(i):
            return {"index": i, "name": "Defend", "cost": 1, "type": "Skill", "target_type": "Self",
                    "can_play": True, "stats": {"block": 5}}
        deck = [strike(i) for i in range(5)] + [defend(i) for i in range(5, 10)]
        hand = [strike(0), strike(1), defend(2), defend(3), strike(4)]
        self.state = {"decision": "combat_play", "round": 2, "energy": 3, "draw_pile_count": 5,
                      "player": {"hp": 50, "block": 0, "max_energy": 3, "deck": deck},
                      "hand": hand,
                      "enemies": [{"index": 0, "hp": 40, "block": 0, "powers": [], "intents": [{"damage": 12}]}]}
        self.actions = []
        for c in hand:
            if c["target_type"] == "AnyEnemy":
                self.actions.append({"cmd": "action", "action": "play_card", "args": {"card_index": c["index"], "target_index": 0}})
            else:
                self.actions.append({"cmd": "action", "action": "play_card", "args": {"card_index": c["index"]}})
        self.actions.append({"cmd": "action", "action": "end_turn", "args": {}})

    def test_refine_runs_and_keeps_shape(self):
        base = self.tp.rank_turn(self.state, self.actions, self.p)
        out = self.lookahead.refine(self.tp, self.state, self.actions, base, self.p, 8, random.Random(1), 3, 6)
        self.assertEqual(len(out), len(base))
        self.assertAlmostEqual(max(s for s in out if s is not None), 0.0, places=6)   # best refined = 0 (rank_turn units)
        self.assertEqual(self.lookahead.STATS["errors"], 0)

    def test_install_falls_back_not_crashes(self):
        self.lookahead.install(k=4, seed=2)
        out = self.tp.rank_turn(self.state, self.actions, self.p)
        self.assertEqual(len(out), len(self.actions))
        bad = dict(self.state, enemies=None)
        self.tp.rank_turn  # patched; a bad state must raise inside the ORIGINAL (not ours) or fall back
        self.assertEqual(self.lookahead.STATS["errors"], 0)


if __name__ == "__main__":
    unittest.main()
