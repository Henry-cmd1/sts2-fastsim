import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from archive import Archive, RecordingRunner, resume, play_actions, open_game  # noqa: E402
from fake_runner import FakeRunner  # noqa: E402
from archive.derive import extract_row, new_writer, derive_game  # noqa: E402
from archive.shards import ShardWriter, ShardDataset, Vocab, prefetch_batches  # noqa: E402
import numpy as np  # noqa: E402


def act(i):
    return {"cmd": "action", "action": "play", "args": {"i": i}}


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.arch = Archive(self.tmp.name, "v0.test+1", "abcd")

    def tearDown(self):
        self.arch.close()
        self.tmp.cleanup()

    def play(self, seed, actions, checkpoints="every", score=None):
        rec = RecordingRunner(FakeRunner(), self.arch, seed, checkpoints=checkpoints, scratch=self.tmp.name)
        state = rec.send({"cmd": "start_run", "character": "Ironclad", "ascension": 0, "seed": seed})
        hashes = [state]
        for a in actions:
            hashes.append(rec.send(a))
        rec.finish(score=score if score is not None else float(len(actions)))
        return hashes, rec

    def test_trie_shares_prefixes(self):
        self.play("S1", [act(1), act(2), act(3)], checkpoints="none")
        self.play("S1", [act(1), act(2), act(4)], checkpoints="none")
        self.assertEqual(self.arch.stats()["nodes"], 5)   # root, 1, 2 shared; 3 and 4 split
        kids = self.arch.children(self.arch.path("S1", [act(1), act(2)])[-1])
        self.assertEqual(sorted(k["request"]["args"]["i"] for k in kids), [3, 4])

    def test_resume_equals_replay(self):
        actions = [act(i) for i in range(1, 10)]
        original, _ = self.play("S2", actions)
        self.assertGreater(self.arch.stats()["ckpts"], 0)
        # resume for a longer plan sharing the first 7 actions and compare every state
        plan = actions[:7] + [act(50), act(51)]
        state, depth = resume(self.arch, FakeRunner(), "S2", plan)
        self.assertGreater(depth, 0)
        self.assertLessEqual(depth, 7)
        # the state after `depth` actions equals the original one
        self.assertEqual(state, original[depth])
        r = FakeRunner()
        state, depth = resume(self.arch, r, "S2", plan)
        got = play_actions(r, plan, depth)
        fresh = FakeRunner()
        fresh.send({"cmd": "start_run", "seed": "S2"})
        want = play_actions(fresh, plan)
        self.assertEqual(got, want)

    def test_no_checkpoint_starts_fresh(self):
        r = FakeRunner()
        state, depth = resume(self.arch, r, "NEW", [act(1)])
        self.assertEqual(depth, 0)
        self.assertEqual(state["step"], 0)

    def test_stats_and_scores(self):
        self.play("S3", [act(1), act(2)], checkpoints="none", score=1.0)
        self.play("S3", [act(1), act(9)], checkpoints="none", score=3.0)
        ids = self.arch.path("S3", [act(1)])
        node = self.arch.children(ids[0])[0]
        self.assertEqual(node["visits"], 2)
        a, b = (c for c in self.arch.children(ids[1]))
        self.arch.add_fork(ids[1], a["node"], b["node"], 1.0, 3.0, "g1")
        self.assertEqual(self.arch.stats()["forks"], 1)

    def test_eviction_keeps_pinned(self):
        self.arch.max_ckpt_bytes = 10
        ids = self.arch.path("S4", [act(1), act(2)])
        self.arch.put_checkpoint(ids[1], "x" * 2000)
        self.arch.put_checkpoint(ids[2], "y" * 2000, pinned=True)
        self.assertGreater(self.arch.evict(), 0)
        self.assertFalse(self.arch.has_checkpoint(ids[1]))
        self.assertTrue(self.arch.has_checkpoint(ids[2]))

    def test_requests_of(self):
        reqs = [act(1), act(2), act(3)]
        ids = self.arch.path("S5", reqs)
        self.assertEqual(self.arch.requests_of(ids[-1]), reqs)

    def test_open_game_resumes_and_branches(self):
        base = [act(i) for i in range(1, 10)]
        self.play("S6", base)                              # stores a checkpoint at every map_select
        runner = FakeRunner()
        game = open_game(self.arch, runner, "S6", base[:7] + [act(70)], checkpoints="every")
        self.assertGreater(game.resumed_depth, 0)
        self.assertEqual(game.resumed_depth + game.replayed, 8)
        self.assertTrue(game.via_reload)                       # exactness not proven: reload is an edge
        self.assertEqual([r for r in game.requests if r.get("cmd") != "load_save"], base[:7] + [act(70)])
        game.play(lambda state, rng: act(80), max_steps=20)
        self.assertTrue(game.done)
        game.finish(score=2.0)
        # replaying the recorded trace (reload edge resolved from the blob) gives the same final state
        from archive import replay
        self.assertEqual(game.state, replay(self.arch, FakeRunner(), "S6", game.requests))
        # once resume is marked exact, no reload edge is recorded and the tree shares the live prefix
        self.arch.set_meta("resume_exact", 1)
        game2 = open_game(self.arch, FakeRunner(), "S6", base[:7] + [act(71)], checkpoints="every")
        self.assertFalse(game2.via_reload)
        self.assertEqual(game2.requests, base[:7] + [act(71)])
        node = self.arch.path("S6", base[:7])[-1]
        self.assertEqual(len(self.arch.children(node)), 1)     # only the live branch shares this node

    def test_memo_and_dedupe(self):
        self.assertIsNone(self.arch.memo_get("fight", "abc", "pol", 3))
        self.arch.memo_put({"hp": 12}, "fight", "abc", "pol", 3)
        self.assertEqual(self.arch.memo_get("fight", "abc", "pol", 3), {"hp": 12})
        a = self.arch.path("S7", [act(1)])
        b = self.arch.path("S8", [act(1)])
        same = '{"gold": 5, "save_time": 111}'
        other = '{"gold": 5, "save_time": 222}'
        self.arch.put_checkpoint(a[1], same)
        self.arch.put_checkpoint(b[1], other)                 # same state, different timestamp
        self.assertEqual(self.arch.checkpoint_sha(a[1]), self.arch.checkpoint_sha(b[1]))


class ShardTests(unittest.TestCase):
    def test_roundtrip_and_batches(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            w = ShardWriter(d, {"hp": "i2", "floor": "i1"}, {"deck": "i4"}, shard_rows=10)
            rows = []
            for i in range(35):
                deck = list(range(i % 7))
                w.add({"hp": i, "floor": i % 17}, {"deck": deck})
                rows.append((i, i % 17, deck))
            w.close()
            ds = ShardDataset(d)
            self.assertEqual(len(ds), 35)
            idx = np.array([34, 0, 12, 20, 9])
            b = ds.batch(idx)
            self.assertEqual(b["hp"].tolist(), [34, 0, 12, 20, 9])
            values, offsets = b["deck"]
            for pos, i in enumerate(idx):
                self.assertEqual(values[offsets[pos]:offsets[pos + 1]].tolist(), rows[i][2])
            seen = sum(len(x["hp"]) for x in prefetch_batches(ds, 8, 5))
            self.assertEqual(seen, 40)

    def test_vocab_is_stable(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            v = Vocab(pathlib.Path(d) / "vocab.json")
            a, b = v("CARD.STRIKE_IRONCLAD"), v("CARD.BASH")
            v.save()
            v2 = Vocab(pathlib.Path(d) / "vocab.json")
            self.assertEqual((v2("CARD.STRIKE_IRONCLAD"), v2("CARD.BASH"), v2("CARD.NEW")), (a, b, 3))


class DeriveTests(unittest.TestCase):
    def test_extract_row_card_reward_and_combat(self):
        from archive.shards import Vocab
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            v = Vocab(pathlib.Path(d) / "v.json")
            reward = {"decision": "card_reward", "context": {"act": 1, "floor": 3, "room_type": "Monster"},
                      "player": {"hp": 70, "max_hp": 80, "gold": 99, "potions": [{}],
                                 "deck": [{"id": "CARD.STRIKE_IRONCLAD", "name": "Strike"}, {"id": "CARD.BASH", "name": "Bash+", "upgraded": True}],
                                 "relics": [{"name": "Burning Blood"}]},
                      "cards": [{"index": 0, "id": "CARD.ANGER", "name": "Anger"}, {"index": 1, "id": "CARD.CLEAVE", "name": "Cleave"}]}
            req = {"cmd": "action", "action": "select_card_reward", "args": {"card_index": 1}}
            s, r = extract_row(reward, req, v, trace=7, step=4)
            self.assertEqual((s["trace"], s["step"], s["hp"], s["n_options"], s["chosen"]), (7, 4, 70, 2, 1))
            self.assertEqual(len(r["deck"]), 2)
            self.assertEqual(r["deck"][1] % 2, 1)           # upgraded bit
            skip = extract_row(reward, {"cmd": "action", "action": "skip_card_reward", "args": {}}, v)[0]
            self.assertEqual(skip["chosen"], -1)
            combat = {"decision": "combat_play", "energy": 3, "player": {"hp": 50, "max_hp": 80, "deck": []},
                      "context": {}, "hand": [{"index": 0, "id": "CARD.DEFEND_IRONCLAD"}, {"index": 3, "id": "CARD.BASH"}],
                      "enemies": [{"name": "Jaw Worm"}]}
            s, _ = extract_row(combat, {"cmd": "action", "action": "play_card", "args": {"card_index": 3, "target_index": 0}}, v)
            self.assertEqual((s["chosen"], s["energy"]), (1, 3))

    def test_derive_game_rows(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            arch = Archive(d, "b", "")
            seq = [act(i) for i in range(1, 8)]
            rec = RecordingRunner(FakeRunner(), arch, "D1", checkpoints="every", scratch=d)
            rec.send({"cmd": "start_run", "character": "Ironclad", "ascension": 0, "seed": "D1"})
            for a in seq:
                rec.send(a)
            rec.finish(score=1.0)
            writer, vocab = new_writer(pathlib.Path(d) / "dec")
            n = derive_game(FakeRunner(), arch, "D1", seq, writer, vocab, trace_id=1)
            writer.close(); vocab.save()
            self.assertEqual(n, len(seq))
            self.assertEqual(len(ShardDataset(pathlib.Path(d) / "dec")), len(seq))
            writer2, vocab2 = new_writer(pathlib.Path(d) / "dec2")
            n2 = derive_game(FakeRunner(), arch, "D1", seq, writer2, vocab2, trace_id=2, from_step=5)
            writer2.close()
            self.assertEqual(n2, len(seq) - 5)


if __name__ == "__main__":
    unittest.main()


class CloneTests(unittest.TestCase):
    def setUp(self):
        import json
        from archive.clone import FightClone
        from tests.fake_runner import FakeRunner
        self.FakeRunner, self.json, self.FightClone = FakeRunner, json, FightClone
        base = FakeRunner()
        base.send({"cmd": "start_run", "seed": 5})
        self.load = {"cmd": "load_save", "json": json.dumps(base.s)}

    def straight(self, seq):
        r = self.FakeRunner()
        r.send(self.load)
        out = None
        for i in seq:
            out = r.send({"cmd": "action", "action": "x", "args": {"i": i}})
        return out

    def test_clone_matches_straight_line_and_caches(self):
        import random
        runner = self.FakeRunner()
        fc = self.FightClone(runner, self.load)
        rng = random.Random(1)
        for _ in range(30):
            seq = [rng.randrange(3) for _ in range(rng.randrange(1, 7))]
            node = fc.root
            for i in seq:
                node, state = fc.expand(node, {"cmd": "action", "action": "x", "args": {"i": i}})
            self.assertEqual(state, self.straight(seq))
        before = dict(fc.stats)
        node = fc.root
        for i in (0, 0, 0):   # a repeated line is free
            node, _ = fc.expand(node, {"cmd": "action", "action": "x", "args": {"i": i}})
        again = fc.stats["played"]
        node = fc.root
        for i in (0, 0, 0):
            node, _ = fc.expand(node, {"cmd": "action", "action": "x", "args": {"i": i}})
        self.assertEqual(fc.stats["played"], again)
        self.assertGreater(fc.stats["hits"], before["hits"])
        self.assertGreater(fc.stats["reloads"], 1)

    def test_rollout(self):
        fc = self.FightClone(self.FakeRunner(), self.load)
        node, state = fc.rollout(fc.root, lambda s, r: {"cmd": "action", "action": "x", "args": {"i": 1}})
        self.assertEqual(state["decision"], "game_over")
        node2, state2 = fc.rollout(fc.root, lambda s, r: {"cmd": "action", "action": "x", "args": {"i": 1}})
        self.assertEqual((node, state), (node2, state2))
