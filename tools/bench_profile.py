"""Where does a bench.py rollout spend its time (agent decide vs runner request vs replay), and why does
a rollout come back invalid? Instrumented copy of the main project's bench.play, one process.
Run with the warm pool for the fast runner:  FASTSIM=1  PYTHONPATH=<sts2-fastsim>/hook

    python tools/bench_profile.py --main <main checkout> --fights 24 --shuffles 2
"""
import argparse
import json
import os
import pathlib
import random
import shutil
import sys
import tempfile
import time
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--fights", type=int, default=24)
    ap.add_argument("--shuffles", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    root = pathlib.Path(args.main).resolve()
    sys.path.insert(0, str(root / "simulator"))
    os.chdir(root)
    import ab_test
    import agent_v6
    import bench
    import train_v6
    from engine import Engine
    from fight_search import AFTER_FIGHT, replay_to
    from gym import SAVES, shuffled_ids
    champion = train_v6.DIRECTORY / "champion_net.json"
    net = None
    if champion.exists():
        net = str(pathlib.Path(tempfile.mkdtemp()) / "champion_net.json")
        shutil.copyfile(champion, net)
    ab_test.init(train_v6.base_policy(), net)
    params, learned = ab_test._state["policy"]
    fights = [json.loads(l) for l in (bench.GYM / "index.jsonl").read_text(encoding="utf-8").splitlines() if l]
    fights = [f for f in fights if (bench.SAVES / f["save"]).exists()]
    chosen = bench.pick(fights, args.fights, random.Random(args.seed))
    tot = Counter()
    reasons = Counter()
    examples = {}
    by_action = {}
    for f in chosen:
        for k in range(args.shuffles):
            agent = agent_v6.Agent(dict(params), learned, 0.0, net=ab_test._state["net"])
            rng = random.Random(7 * k + 1)
            t0 = time.monotonic()
            engine = Engine()
            tot["engine_start"] += time.monotonic() - t0
            reason = "ok"
            try:
                t = time.monotonic()
                state = replay_to(engine, str(SAVES / f["save"]), [])
                tot["replay_to"] += time.monotonic() - t
                if state.get("decision") != "combat_play":
                    reason = f"after load: {state.get('type')}/{state.get('decision')}"
                    examples.setdefault(reason, (f["save"], str(state.get("message"))[:200]))
                else:
                    engine.send({"cmd": "set_draw_order", "cards": shuffled_ids(state, rng)})
                    state = engine.send({"cmd": "get_state"})
                    for _ in range(400):
                        if state.get("decision") in AFTER_FIGHT or state.get("type") == "error":
                            break
                        t = time.monotonic()
                        req = agent.decide(state, rng)
                        tot["decide"] += time.monotonic() - t
                        t = time.monotonic()
                        state = engine.send(req)
                        dt = time.monotonic() - t
                        tot["send"] += dt
                        key = req.get("action") or req.get("cmd")
                        by_action[key] = by_action.get(key, [0, 0.0, 0.0])
                        by_action[key][0] += 1
                        by_action[key][1] += dt
                        by_action[key][2] = max(by_action[key][2], dt)
                        tot["steps"] += 1
                    if state.get("type") == "error":
                        reason = "error in fight"
                        examples.setdefault(reason, (f["save"], str(state.get("message"))[:200]))
                    elif state.get("decision") not in AFTER_FIGHT:
                        reason = f"not finished: {state.get('decision')}"
            except Exception as e:  # noqa: BLE001
                reason = f"exception {type(e).__name__}"
                examples.setdefault(reason, (f["save"], str(e)[:200]))
            finally:
                t = time.monotonic()
                engine.close()
                tot["close"] += time.monotonic() - t
            tot["rollouts"] += 1
            reasons[reason] += 1
    out = {"fastsim": os.environ.get("FASTSIM"), "totals_sec": {k: round(v, 2) for k, v in tot.items()},
           "per_rollout_sec": {k: round(v / max(1, tot["rollouts"]), 3) for k, v in tot.items() if k not in ("rollouts", "steps")},
           "decide_ms_per_step": round(1000 * tot["decide"] / max(1, tot["steps"]), 1),
           "send_ms_per_step": round(1000 * tot["send"] / max(1, tot["steps"]), 1),
           "send_by_action": {k: {"n": v[0], "mean_ms": round(1000 * v[1] / v[0], 1), "max_ms": round(1000 * v[2], 1)}
                              for k, v in sorted(by_action.items(), key=lambda kv: -kv[1][1])},
           "reasons": dict(reasons), "examples": examples}
    print(json.dumps(out, indent=1))
    rep = pathlib.Path(__file__).resolve().parents[1] / ".reports"
    (rep / f"bench_profile_{'fast' if os.environ.get('FASTSIM') == '1' else 'old'}_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
