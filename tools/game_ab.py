"""Whole-game statistical gate: the same seeds played by the champion policy (as in the main project's
ab_test.py) with the old runner and with the fast runner through the warm-pool hook (FASTSIM=1).
Reports valid-game fraction, mean score, floors, acts cleared, deaths per act, stuck/errors and
recoveries for each, paired score difference with SD, identical games, and wall/CPU time.

    python tools/game_ab.py --main <main checkout> --seeds 64 --workers 4 [--prefix GATE]
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pathlib
import shutil
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, stdev

REPO = pathlib.Path(__file__).resolve().parents[1]
VALID = ("defeat", "victory")


def play_game(seed):
    """Worker: one game with the policy loaded by ab_test.init; returns the run summary (trimmed)."""
    import ab_test
    import agent_v6
    from compare import game_score
    from full_run import practice
    params, learned = ab_test._state["policy"]
    agent = agent_v6.Agent(dict(params), learned, 0.0, net=ab_test._state["net"])
    t = time.monotonic()
    run = practice(seed, 6000, policy="fastsim-gate", decide=agent.decide, persist=False, keep_trace=False,
                   fetch_map=True)
    keep = {k: run.get(k) for k in ("status", "acts_cleared", "total_floor", "steps", "recoveries", "error",
                                     "last_fight", "best")}
    keep["seed"] = seed
    keep["score"] = round(game_score(run), 4) if run.get("status") in VALID else None
    keep["wall_sec"] = round(time.monotonic() - t, 2)
    return keep


def run_mode(mode, seeds, policy, net, workers, main_sim):
    saved = {k: os.environ.get(k) for k in ("FASTSIM", "PYTHONPATH", "FASTSIM_STATS")}
    stats = pathlib.Path(tempfile.mkdtemp(prefix="game_ab_")) / "pool_stats.jsonl"
    paths = [str(REPO / "tools"), main_sim]
    if mode == "fast":
        os.environ["FASTSIM"] = "1"
        os.environ["FASTSIM_STATS"] = str(stats)
        paths.insert(0, str(REPO / "hook"))
    else:
        os.environ.pop("FASTSIM", None)
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    import ab_test
    t = time.monotonic()
    try:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=ab_test.init,
                                 initargs=(policy, net)) as ex:
            out = list(ex.map(play_game, seeds))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    pool = [json.loads(l) for l in stats.read_text().splitlines()] if stats.exists() else []
    return out, time.monotonic() - t, pool


def summarize(rows):
    valid = [r for r in rows if r["status"] in VALID]
    deaths = Counter()
    for r in valid:
        if r["status"] == "defeat":
            act = (r.get("last_fight") or {}).get("act") or (r.get("acts_cleared") or 0) + 1
            deaths[f"act{act}"] += 1
    return {"games": len(rows), "valid": len(valid), "valid_frac": round(len(valid) / max(1, len(rows)), 3),
            "status": dict(Counter(r["status"] for r in rows)),
            "mean_score": round(mean(r["score"] for r in valid), 4) if valid else None,
            "mean_total_floor": round(mean(r.get("total_floor") or 0 for r in valid), 2) if valid else None,
            "acts_cleared": dict(sorted(Counter(r.get("acts_cleared") or 0 for r in valid).items())),
            "victories": sum(r["status"] == "victory" for r in valid),
            "deaths_by_act": dict(sorted(deaths.items())),
            "recoveries_total": sum(r.get("recoveries") or 0 for r in rows),
            "games_with_recoveries": sum(1 for r in rows if r.get("recoveries")),
            "errors": [[r["seed"], (r.get("error") or "")[:160]] for r in rows if r["status"] not in VALID],
            "game_wall_sec": {"mean": round(mean(r["wall_sec"] for r in rows), 2),
                              "max": max(r["wall_sec"] for r in rows)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--seeds", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prefix", default="GATE")
    ap.add_argument("--order", default="old,fast")
    args = ap.parse_args()
    main_sim = str(pathlib.Path(args.main).resolve() / "simulator")
    sys.path.insert(0, main_sim)
    os.chdir(pathlib.Path(args.main).resolve())
    import train_v6
    seeds = [f"{args.prefix}{i:04d}" for i in range(args.seeds)]
    policy = train_v6.base_policy()
    champion = train_v6.DIRECTORY / "champion_net.json"
    net = None
    if champion.exists():
        net = str(pathlib.Path(tempfile.mkdtemp(prefix="game_ab_net_")) / "champion_net.json")
        shutil.copyfile(champion, net)
    res, walls, pools = {}, {}, {}
    for mode in args.order.split(","):
        res[mode], walls[mode], pools[mode] = run_mode(mode, seeds, policy, net, args.workers, main_sim)
        print(mode, "wall", round(walls[mode], 1), json.dumps(summarize(res[mode]))[:600], flush=True)
    old, fast = res["old"], res["fast"]
    pairs = [(a, b) for a, b in zip(old, fast) if a["status"] in VALID and b["status"] in VALID]
    diff = [b["score"] - a["score"] for a, b in pairs]
    sd = stdev(diff) if len(diff) > 1 else 0.0
    se = sd / math.sqrt(len(diff)) if diff else 0.0
    fields = ("status", "acts_cleared", "total_floor", "steps", "score")
    identical = [a["seed"] for a, b in pairs if all(a.get(k) == b.get(k) for k in fields)]
    differ = [{"seed": a["seed"], **{k: [a.get(k), b.get(k)] for k in fields if a.get(k) != b.get(k)}}
              for a, b in zip(old, fast) if not all(a.get(k) == b.get(k) for k in fields)]
    report = {"seeds": len(seeds), "prefix": args.prefix, "workers": args.workers,
              "old": summarize(old), "fast": summarize(fast), "pairs": len(pairs),
              "score_diff_mean": round(mean(diff), 4) if diff else None, "score_diff_sd": round(sd, 4),
              "t": round(mean(diff) / se, 2) if se else 0.0, "identical_games": len(identical),
              "differing_games": differ[:64],
              "wall_sec": {k: round(v, 1) for k, v in walls.items()},
              "speedup": round(walls["old"] / walls["fast"], 2), "pool_stats": pools.get("fast"),
              "games": {"old": old, "fast": fast}}
    print(json.dumps({k: v for k, v in report.items() if k not in ("games", "pool_stats", "differing_games")}), flush=True)
    print("differing:", json.dumps(differ[:10])[:1500])
    path = REPO / ".reports" / f"game_ab_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("report:", path)


if __name__ == "__main__":
    main()
