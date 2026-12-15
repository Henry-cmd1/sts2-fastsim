"""Cost of selective rollout search on the fast runner (v11): at a combat decision, try the planner's
close top-3 candidate first actions with K engine rollouts each, through FightClone.

  python tools/rollout_bench.py --main <main repo> --saves 20 --k 4 --workers 1

For each saved fight: walk from the room start to the first combat_play (setup, always replayed), take up to
3 distinct first actions (from choose() under different RNG seeds, standing in for the planner's top-3), play
K rollouts per candidate to the end of the fight with `choose`, and verify a sample of rollouts against a
straight-line replay in a fresh runner (exactness). Reports per rollout, per decision (3 x K rollouts) and
per fight (D close decisions, --decisions) in wall and runner-CPU terms. Uses FASTSIM_RUNNER / .build."""
import argparse
import json
import pathlib
import random
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import verify  # noqa: E402
from archive.clone import FightClone  # noqa: E402


def setup_requests(runner, text, rng):
    """load_save + the requests that bring the run to the first combat_play; returns (requests, state)."""
    from full_run import choose
    load = {"cmd": "load_save", "json": text}
    state = runner.send(load)
    reqs = [load]
    if state.get("decision") == "map_select" and state.get("choices"):
        n = state["choices"][0]
        r = {"cmd": "action", "action": "select_map_node", "args": {"col": n["col"], "row": n["row"]}}
        reqs.append(r)
        state = runner.send(r)
    for _ in range(20):
        if state.get("decision") in ("combat_play", "game_over") or state.get("type") == "error":
            break
        r = choose(state, rng)
        reqs.append(r)
        state = runner.send(r)
    return reqs, state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", required=True)
    ap.add_argument("--saves", type=int, default=20)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--decisions", type=int, default=8, help="close decisions per fight, for the per-fight estimate")
    ap.add_argument("--no-batch", action="store_true")
    ap.add_argument("--check", type=int, default=3, help="rollouts per fight replayed straight for exactness")
    a = ap.parse_args()
    sys.path.insert(0, str(pathlib.Path(a.main) / "simulator"))
    from full_run import choose
    paths = sorted(pathlib.Path(a.main, ".data/gym/saves").glob("*.json"))
    paths = paths[:: max(1, len(paths) // a.saves)][: a.saves]
    runner = verify.Runner(verify.fast_dir(), env={"STS2_QUIET": "1"})
    tot = {"rollouts": 0, "steps": 0, "wall": 0.0, "fights": 0, "checked": 0, "bad": 0, "decisions": 0}
    for path in paths:
        text = path.read_text(encoding="utf-8")
        try:
            reqs, state = setup_requests(runner, text, random.Random(1))
            if state.get("decision") != "combat_play":
                continue
            t0 = time.perf_counter()
            fc = FightClone(runner, reqs, batch=not a.no_batch)
            cands = []
            for s in range(12):
                c = choose(fc.state(fc.root), random.Random(s))
                if c not in cands:
                    cands.append(c)
                if len(cands) == 3:
                    break
            lines = []
            for ci, cand in enumerate(cands):
                child, _ = fc.expand(fc.root, cand)
                for k in range(a.k):
                    rng = random.Random(1000 * ci + k)
                    node, end = fc.rollout(child, lambda s, r: choose(s, r), rng)
                    lines.append((cand, node, end))
                    tot["rollouts"] += 1
            tot["wall"] += time.perf_counter() - t0
            tot["steps"] += fc.stats["played"]
            tot["decisions"] += 1
            tot["fights"] += 1
            # exactness: replay a few rollouts straight in a fresh process-state (same runner, reload)
            for cand, node, end in lines[: a.check]:
                prefix = fc.prefix(node)
                runner.send(reqs[0])
                last = None
                for r in reqs[1:] + prefix:
                    last = runner.send(r)
                tot["checked"] += 1
                if fc.digest(last) != node:
                    tot["bad"] += 1
        except Exception as error:
            print("skip", path.name, error)
            runner.close()
            runner = verify.Runner(verify.fast_dir(), env={"STS2_QUIET": "1"})
    runner.close()
    if not tot["fights"]:
        print("no fights played")
        return 1
    per_roll = tot["wall"] / max(1, tot["rollouts"])
    per_dec = tot["wall"] / tot["decisions"]
    out = {"fights": tot["fights"], "k": a.k, "rollouts": tot["rollouts"], "engine_steps": tot["steps"],
           "ms_per_rollout": 1000 * per_roll, "ms_per_decision_3xK": 1000 * per_dec,
           "s_per_fight_est": per_dec * a.decisions, "decisions_assumed": a.decisions,
           "exactness_checked": tot["checked"], "exactness_bad": tot["bad"], "batch": not a.no_batch}
    pathlib.Path(".reports").mkdir(exist_ok=True)
    pathlib.Path(".reports/rollout_bench.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0 if tot["bad"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
