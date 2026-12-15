"""Where does a game's time go? Plays seeded games with the champion agent in one process and
splits wall time into: runner (waiting for the engine), decode (JSON parsing), agent (decide),
plus a cProfile of the agent's hottest functions.

    python tools/profile_game.py --main "<slay-the-spire-2-ai folder>" --games 4 [--runner fast|base]

Uses the main project's champion net if present (as ab_test does), else the base policy.
"""
import argparse
import cProfile
import io
import json
import os
import pathlib
import pstats
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from verify import Runner, fast_dir  # noqa: E402


class TimedRunner(Runner):
    def __init__(self, *a, **kw):
        self.t_runner = 0.0
        self.t_decode = 0.0
        self.bytes = 0
        self.calls = 0
        super().__init__(*a, **kw)

    def send(self, request):
        started = time.perf_counter()
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        line = self.lines.get(timeout=180)
        got = time.perf_counter()
        while line is not None and not line.startswith("{"):
            line = self.lines.get(timeout=180)
        if line is None:
            raise RuntimeError("runner closed")
        state = json.loads(line)
        self.t_runner += got - started
        self.t_decode += time.perf_counter() - got
        self.bytes += len(line)
        self.calls += 1
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--runner", choices=["fast", "base"], default="fast")
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()
    main_sim = pathlib.Path(args.main).expanduser().resolve() / "simulator"
    sys.path.insert(0, str(main_sim))
    import ab_test
    import agent_v6
    import setup_headless
    import train_v6
    champion = train_v6.DIRECTORY / "champion_net.json"
    ab_test.init(train_v6.base_policy(), str(champion) if champion.exists() else None)
    params, learned = ab_test._state["policy"]
    folder = fast_dir() if args.runner == "fast" else setup_headless.OUTPUT
    runner = TimedRunner(folder, {"STS2_QUIET": "1"})
    profiler = cProfile.Profile()
    t_agent, decisions, by_decision = 0.0, 0, {}
    started = time.perf_counter()
    for g in range(args.games):
        seed = f"PROF{g:04d}"
        if args.runner == "base" and g:
            runner.close()
            runner = TimedRunner(folder, {"STS2_QUIET": "1"})
        agent = agent_v6.Agent(params, learned, 0.0, net=ab_test._state["net"])
        rng = random.Random(seed)
        state = runner.send({"cmd": "start_run", "character": "Ironclad", "ascension": 0, "seed": seed})
        for _ in range(6000):
            if state.get("type") == "error" or state.get("decision") == "game_over":
                break
            if state.get("decision") == "map_select":
                full_map = runner.send({"cmd": "get_map"})
                if full_map.get("type") == "map":
                    state = {**state, "map": full_map}
            t = time.perf_counter()
            profiler.enable()
            request = agent.decide(state, rng)
            profiler.disable()
            dt = time.perf_counter() - t
            t_agent += dt
            decisions += 1
            key = state.get("decision")
            by_decision[key] = by_decision.get(key, 0.0) + dt
            state = runner.send(request)
    total = time.perf_counter() - started
    out = io.StringIO()
    pstats.Stats(profiler, stream=out).sort_stats("cumulative").print_stats(args.top)
    report = {"runner": args.runner, "games": args.games, "total_sec": round(total, 2),
              "sec_per_game": round(total / args.games, 2),
              "runner_sec": round(runner.t_runner, 2), "decode_sec": round(runner.t_decode, 2),
              "agent_sec": round(t_agent, 2), "decisions": decisions, "engine_calls": runner.calls,
              "mean_response_kb": round(runner.bytes / max(1, runner.calls) / 1024, 1),
              "agent_sec_by_decision": {k: round(v, 2) for k, v in sorted(by_decision.items(), key=lambda kv: -kv[1])}}
    runner.close()
    print(json.dumps(report, indent=1))
    print(out.getvalue())


if __name__ == "__main__":
    main()
