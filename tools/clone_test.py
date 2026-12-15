"""Mid-combat save test (docs/CLONING.md step 1).

For each saved fight: load, walk into combat, set the draw order, play a few random actions so the
state is mid-turn, then `write_continue_save mem:x`. Checks:
  - is the save accepted mid-combat, and does the state change by saving?
  - does `load_save mem:x` return the same state (digest) as at the save point, and where does it
    land (decision, round, hand, HP, enemy HP)?
  - 20 random action sequences: sequence 0 played live right after the save and again after a
    reload; every sequence played twice after reloads. Identical digests at every step?
  - ms per save and per load (wall and runner CPU).

    python tools/clone_test.py --main <main checkout> --fights 20 --sequences 20 --steps 30
"""
import argparse
import json
import pathlib
import random
import sys
import time
from statistics import mean, median

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from verify import AFTER_FIGHT, Runner, deck_ids, digest, fast_dir, first_difference  # noqa: E402


def view(s):
    p = s.get("player") or {}
    return {"decision": s.get("decision"), "round": s.get("round"), "hp": p.get("hp"), "energy": s.get("energy"),
            "hand": [c.get("id") for c in s.get("hand") or []],
            "enemies": [(e.get("name"), e.get("hp")) for e in s.get("enemies") or []],
            "draw": s.get("draw_pile_count"), "discard": s.get("discard_pile_count")}


class Meter:
    def __init__(self, runner):
        import psutil
        self.r, self.p = runner, psutil.Process(runner.proc.pid)

    def send(self, req):
        c0 = sum(self.p.cpu_times()[:2])
        t0 = time.perf_counter()
        s = self.r.send(req)
        return s, (time.perf_counter() - t0) * 1000, (sum(self.p.cpu_times()[:2]) - c0) * 1000


def play_seq(runner, state, rng, steps, choose):
    hashes = []
    for _ in range(steps):
        if state.get("decision") in AFTER_FIGHT or state.get("type") == "error":
            break
        state = runner.send(choose(state, rng))
        hashes.append(digest(state))
    return hashes, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--fights", type=int, default=20)
    ap.add_argument("--sequences", type=int, default=20)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    root = pathlib.Path(args.main).resolve()
    sys.path.insert(0, str(root / "simulator"))
    from full_run import choose
    names = sorted(p.name for p in (root / ".data/gym/saves").glob("*.json"))
    rng0 = random.Random(args.seed)
    rng0.shuffle(names)
    r = Runner(fast_dir(), {"STS2_QUIET": "1"})
    m = Meter(r)
    rows, save_ms, load_ms, save_cpu, load_cpu = [], [], [], [], []
    replay_ms, replay_cpu = [], []
    try:
        for name in names:
            if len(rows) >= args.fights:
                break
            text = (root / ".data/gym/saves" / name).read_text(encoding="utf-8")
            rng = random.Random(hash(name) & 0xFFFF)
            state = r.send({"cmd": "load_save", "json": text})
            # room-start checkpoint (at the map, before entering the fight's room)
            start_saved = r.send({"cmd": "write_continue_save", "path": "mem:start"})
            prefix = []

            def go(req):
                prefix.append(req)
                return r.send(req)
            if state.get("decision") == "map_select" and state.get("choices"):
                c = state["choices"][0]
                state = go({"cmd": "action", "action": "select_map_node", "args": {"col": c["col"], "row": c["row"]}})
            for _ in range(20):
                if state.get("decision") in ("combat_play", "game_over") or state.get("type") == "error":
                    break
                state = go(choose(state, rng))
            if state.get("decision") != "combat_play":
                continue
            ids = deck_ids(state)
            rng.shuffle(ids)
            go({"cmd": "set_draw_order", "cards": ids})
            state = go({"cmd": "get_state"})
            # go mid-turn: up to 2 non-end_turn actions (play a card / potion) in the first turn
            for _ in range(2):
                req = choose(state, rng)
                if req.get("action") == "end_turn" or state.get("decision") != "combat_play":
                    break
                state = go(req)
            if state.get("decision") != "combat_play":
                continue
            before = r.send({"cmd": "get_state"})
            saved, ms, cpu = m.send({"cmd": "write_continue_save", "path": "mem:x"})
            after = r.send({"cmd": "get_state"})
            row = {"save": name, "at_save": view(before), "save_result": {k: saved.get(k) for k in ("type", "success", "message", "size")},
                   "state_changed_by_save": digest(before) != digest(after)}
            if not saved.get("success"):
                rows.append(row)
                print(json.dumps(row)[:600], flush=True)
                continue
            save_ms.append(ms)
            save_cpu.append(cpu)
            live, _ = play_seq(r, after, random.Random(1000), args.steps, choose)
            loaded_views, seq_ok, reload_twice_ok, first_bad = [], 0, 0, None
            for j in range(args.sequences):
                plays = []
                for rep in range(2):
                    loaded, ms, cpu = m.send({"cmd": "load_save", "path": "mem:x"})
                    load_ms.append(ms)
                    load_cpu.append(cpu)
                    if j == 0 and rep == 0:
                        row["load_equals_save_state"] = digest(loaded) == digest(before)
                        st0 = r.send({"cmd": "load_save", "path": "mem:start"})
                        row["midcombat_load_equals_room_start"] = digest(st0) == digest(loaded)
                        if digest(st0) != digest(loaded):
                            a, b = view(st0), view(loaded)
                            p0, p1 = st0.get("player") or {}, loaded.get("player") or {}
                            row["midcombat_vs_room_start"] = {k: [p0.get(k), p1.get(k)] for k in set(p0) | set(p1)
                                                              if p0.get(k) != p1.get(k) and k != "deck"}
                            row["midcombat_vs_room_start_deck_same"] = p0.get("deck") == p1.get("deck")
                        loaded = r.send({"cmd": "load_save", "path": "mem:x"})
                        row["after_load"] = view(loaded)
                    h, _ = play_seq(r, loaded, random.Random(1000 + j), args.steps, choose)
                    plays.append((digest(loaded), h))
                if plays[0] == plays[1]:
                    reload_twice_ok += 1
                elif first_bad is None:
                    first_bad = {"seq": j, "step": first_difference(plays[0][1], plays[1][1])}
                if j == 0:
                    row["live_vs_reload_seq0"] = first_difference(live, plays[0][1])
                    row["live_steps"] = len(live)
            # option 2: room-start checkpoint (mem:start, written at the map) + replay the recorded prefix
            rp_ok, rp_ms, rp_cpu, rp_live = 0, [], [], None
            for j in range(args.sequences):
                c0, t0 = sum(m.p.cpu_times()[:2]), time.perf_counter()
                st = r.send({"cmd": "load_save", "path": "mem:start"})
                for req in prefix:
                    st = r.send(req)
                st = r.send({"cmd": "get_state"})
                rp_ms.append((time.perf_counter() - t0) * 1000)
                rp_cpu.append((sum(m.p.cpu_times()[:2]) - c0) * 1000)
                same = digest(st) == digest(before)
                h, _ = play_seq(r, st, random.Random(1000 + j), args.steps, choose)
                if j == 0:
                    rp_live = first_difference(live, h)
                    row["replay_state"] = None if same else view(st)
                rp_ok += same
            replay_ms.extend(rp_ms)
            replay_cpu.extend(rp_cpu)
            row.update({"prefix_len": len(prefix), "replay_equals_save_state": f"{rp_ok}/{args.sequences}",
                        "replay_live_vs_seq0": rp_live,
                        "replay_ms_median": round(median(rp_ms), 1), "replay_cpu_ms_median": round(median(rp_cpu), 1)})
            row.update({"sequences_identical_on_two_reloads": f"{reload_twice_ok}/{args.sequences}",
                        "first_reload_mismatch": first_bad})
            rows.append(row)
            print(json.dumps(row)[:900], flush=True)
    finally:
        r.close()
    q = lambda v: {"mean": round(mean(v), 2), "median": round(median(v), 2), "max": round(max(v), 2)} if v else None  # noqa: E731
    out = {"fights": len(rows), "saves_accepted": sum(1 for x in rows if x["save_result"].get("success")),
           "state_changed_by_save": sum(1 for x in rows if x.get("state_changed_by_save")),
           "load_equals_save_state": sum(1 for x in rows if x.get("load_equals_save_state")),
           "live_equals_reload": sum(1 for x in rows if x.get("live_vs_reload_seq0", 1) is None),
           "all_sequences_identical": sum(1 for x in rows if x.get("first_reload_mismatch") is None
                                          and x["save_result"].get("success")),
           "replay_clone_exact": sum(1 for x in rows if x.get("replay_equals_save_state", "").split("/")[0] == str(args.sequences)),
           "replay_live_equal": sum(1 for x in rows if "replay_live_vs_seq0" in x and x["replay_live_vs_seq0"] is None),
           "replay_clone_ms": q(replay_ms), "replay_clone_cpu_ms": q(replay_cpu),
           "save_ms": q(save_ms), "load_ms": q(load_ms), "save_cpu_ms": q(save_cpu), "load_cpu_ms": q(load_cpu),
           "rows": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    path = pathlib.Path(__file__).resolve().parents[1] / ".reports" / f"clone_test_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("report:", path)


if __name__ == "__main__":
    main()
