"""Max throughput of a fight gym on the fast runner (for PPO on a learned fight net).

  FASTSIM=1 python tools/gym_throughput.py --main <main repo> --workers 16 --seconds 120 [--rooms Elite,Boss] [--policy random|planner]

Each worker owns one warm runner and loops: reset = load a gym save (sampled from elite/boss saves, held-out excluded),
walk to the first combat_play, reshuffle the draw pile with a fresh seed; then step until the fight ends. `random`
plays a uniformly random legal action (pure environment speed, no policy cost); `planner` uses the agent (adds its
Python cost, ~30 ms per decision under load). Reports resets/s, env steps/s, steps per fight, fights/hour, and the
reset share of time; plus the policy-row demand a batched GPU server must serve: rows per step = legal actions per
decision (the candidate count), so rows/s = steps/s x mean candidates. -> .reports/gym_throughput.json"""
import argparse
import json
import pathlib
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_w = {}
AFTER = {"card_reward", "map_select", "game_over", "rewards", "event_choice", "rest_site", "shop", "treasure"}


def init(main, rooms, policy):
    sys.path.insert(0, str(pathlib.Path(main) / "simulator"))
    import collect_bc2
    import verify
    rows = [json.loads(l) for l in (pathlib.Path(main) / ".data/gym/index.jsonl").read_text(encoding="utf-8").splitlines() if l]
    saves = [r["save"] for r in rows if r["room"] in rooms and not collect_bc2.held_out(r["save"])]
    _w.update(verify=verify, saves=saves, main=main, policy=policy,
              runner=verify.Runner(verify.fast_dir(), env={"STS2_QUIET": "1"}))
    if policy == "planner":
        import pair_labels
        import train_v6
        champion = train_v6.DIRECTORY / "champion_net.json"
        pair_labels.init(train_v6.base_policy(), str(champion) if champion.exists() else None)
        _w["agent_factory"] = pair_labels.make_agent


def legal(state):
    out = [{"cmd": "action", "action": "end_turn", "args": {}}]
    for c in state.get("hand") or []:
        if not c.get("can_play"):
            continue
        if c.get("target_type") == "AnyEnemy":
            out += [{"cmd": "action", "action": "play_card", "args": {"card_index": c["index"], "target_index": e["index"]}}
                    for e in state.get("enemies") or []]
        else:
            out.append({"cmd": "action", "action": "play_card", "args": {"card_index": c["index"]}})
    return out


def worker(args):
    seconds, seed = args
    from full_run import choose
    rng = random.Random(seed)
    runner, verify = _w["runner"], _w["verify"]
    main = pathlib.Path(_w["main"])
    t_end = time.perf_counter() + seconds
    t_reset = t_step = 0.0
    fights = steps = cands = 0
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        save = rng.choice(_w["saves"])
        state = runner.send({"cmd": "load_save", "path": str(main / ".data/gym/saves" / save)})
        for _ in range(20):
            if state.get("decision") == "combat_play" or state.get("type") == "error" or state.get("decision") in AFTER:
                break
            if state.get("decision") == "map_select" and state.get("choices"):
                n = state["choices"][0]
                state = runner.send({"cmd": "action", "action": "select_map_node", "args": {"col": n["col"], "row": n["row"]}})
            else:
                state = runner.send(choose(state, rng))
        if state.get("decision") != "combat_play":
            t_reset += time.perf_counter() - t0
            continue
        ids = verify.deck_ids(state)
        rng.shuffle(ids)
        runner.send({"cmd": "set_draw_order", "cards": ids})
        state = runner.send({"cmd": "get_state"})
        t_reset += time.perf_counter() - t0
        agent = _w["agent_factory"]({}) if _w["policy"] == "planner" else None
        t1 = time.perf_counter()
        n = 0
        while state.get("decision") not in AFTER and state.get("type") != "error" and n < 500:
            if state.get("decision") == "combat_play":
                options = legal(state)
                cands += len(options)
                request = rng.choice(options) if agent is None else agent.decide(state, rng)
            else:
                request = choose(state, rng)
            state = runner.send(request)
            n += 1
        t_step += time.perf_counter() - t1
        steps += n
        fights += 1
    return {"fights": fights, "steps": steps, "cands": cands, "t_reset": t_reset, "t_step": t_step}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rooms", default="Elite,Boss")
    ap.add_argument("--policy", choices=["random", "planner"], default="random")
    a = ap.parse_args()
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.main, set(a.rooms.split(",")), a.policy)) as pool:
        res = list(pool.map(worker, [(a.seconds, i) for i in range(a.workers)]))
    wall = time.perf_counter() - t0
    f, s, c = (sum(r[k] for r in res) for k in ("fights", "steps", "cands"))
    tr, ts = sum(r["t_reset"] for r in res), sum(r["t_step"] for r in res)
    out = {"workers": a.workers, "policy": a.policy, "wall_s": wall, "fights": f, "env_steps": s,
           "fights_per_hour": 3600 * f / wall, "steps_per_s": s / wall, "resets_per_s": f / wall,
           "steps_per_fight": s / max(1, f), "mean_candidates_per_decision": c / max(1, s),
           "policy_rows_per_s_if_scored_per_candidate": c / wall,
           "reset_share_of_worker_time": tr / max(1e-9, tr + ts), "ms_per_reset": 1000 * tr / max(1, f),
           "ms_per_step": 1000 * ts / max(1, s)}
    pathlib.Path(".reports").mkdir(exist_ok=True)
    pathlib.Path(".reports/gym_throughput.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
