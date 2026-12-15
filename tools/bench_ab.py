"""A-vs-A of the main project's fight bench across runners: the same saved fights, shuffles and policy
played once with the old runner and once with the fast runner through the warm-pool hook (FASTSIM=1).
Pairs are per (save, shuffle); reports HP lost and deaths for each, the paired difference with its SD and
t, exact-match count, and wall time for each runner. bench.py itself is not run (it appends to the
main project's bench_results.jsonl); its play() and pick() are used as they are.

    python tools/bench_ab.py --main <main checkout> --fights 128 --shuffles 4 --workers 4
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pathlib
import random
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, stdev

REPO = pathlib.Path(__file__).resolve().parents[1]


def run_mode(mode, jobs, policy, net, workers, main_sim):
    env_backup = {k: os.environ.get(k) for k in ("FASTSIM", "PYTHONPATH", "FASTSIM_STATS")}
    stats = pathlib.Path(tempfile.mkdtemp(prefix="bench_ab_")) / "pool_stats.jsonl"
    if mode == "fast":
        os.environ["FASTSIM"] = "1"
        os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO / "hook"), main_sim])
        os.environ["FASTSIM_STATS"] = str(stats)
    else:
        os.environ.pop("FASTSIM", None)
        os.environ["PYTHONPATH"] = main_sim
    import ab_test
    import bench
    t = time.monotonic()
    try:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=ab_test.init,
                                 initargs=(policy, net)) as ex:
            out = list(ex.map(bench.play, [(s, {}, 7 * k + 1) for s, k in jobs], chunksize=4))
    finally:
        for k, v in env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    wall = time.monotonic() - t
    pool = [json.loads(l) for l in stats.read_text().splitlines()] if stats.exists() else []
    return out, wall, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--fights", type=int, default=128)
    ap.add_argument("--shuffles", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--order", default="old,fast")
    args = ap.parse_args()
    main_sim = str(pathlib.Path(args.main).resolve() / "simulator")
    sys.path.insert(0, main_sim)
    os.chdir(pathlib.Path(args.main).resolve())
    import bench
    import train_v6
    rng = random.Random(args.seed)
    fights = [json.loads(l) for l in (bench.GYM / "index.jsonl").read_text(encoding="utf-8").splitlines() if l]
    fights = [f for f in fights if (bench.SAVES / f["save"]).exists()]
    chosen = bench.pick(fights, args.fights, rng)
    jobs = [(f["save"], k) for f in chosen for k in range(args.shuffles)]
    # one snapshot of the policy and net for both runners (training may replace the champion meanwhile)
    policy = train_v6.base_policy()
    champion = train_v6.DIRECTORY / "champion_net.json"
    net = None
    if champion.exists():
        net = str(pathlib.Path(tempfile.mkdtemp(prefix="bench_ab_net_")) / "champion_net.json")
        shutil.copyfile(champion, net)
    res, walls, pools = {}, {}, {}
    for mode in args.order.split(","):
        res[mode], walls[mode], pools[mode] = run_mode(mode, jobs, policy, net, args.workers, main_sim)
        print(mode, "wall", round(walls[mode], 1), "s; valid", sum(r is not None for r in res[mode]), "/", len(jobs),
              flush=True)
    old, fast = res["old"], res["fast"]
    meta = {f["save"]: f for f in chosen}
    pairs = [(s, k, a, b) for (s, k), a, b in zip(jobs, old, fast) if a is not None and b is not None]
    diff = [b["lost"] - a["lost"] for _, _, a, b in pairs]
    sd = stdev(diff) if len(diff) > 1 else 0.0
    se = sd / math.sqrt(len(diff)) if diff else 0.0
    mism = [{"save": s, "shuffle": k, "room": meta[s]["room"], "enemies": meta[s]["enemies"], "old": a, "fast": b}
            for s, k, a, b in pairs if a != b]
    report = {"fights": len(chosen), "shuffles": args.shuffles, "jobs": len(jobs), "pairs": len(pairs),
              "invalid_old": sum(r is None for r in old), "invalid_fast": sum(r is None for r in fast),
              "invalid_one_side": sum((a is None) != (b is None) for a, b in zip(old, fast)),
              "lost_old": round(mean(a["lost"] for _, _, a, _ in pairs), 3),
              "lost_fast": round(mean(b["lost"] for _, _, _, b in pairs), 3),
              "lost_diff": round(mean(diff), 3), "paired_sd": round(sd, 3), "se": round(se, 4),
              "t": round(mean(diff) / se, 2) if se else 0.0,
              "deaths_old": sum(a["died"] for _, _, a, _ in pairs), "deaths_fast": sum(b["died"] for _, _, _, b in pairs),
              "identical_pairs": len(pairs) - len(mism),
              "wall_sec": {k: round(v, 1) for k, v in walls.items()},
              "speedup": round(walls["old"] / walls["fast"], 2) if walls.get("fast") else None,
              "workers": args.workers, "order": args.order, "pool_stats": pools.get("fast"),
              "mismatches": mism[:60]}
    print(json.dumps({k: v for k, v in report.items() if k not in ("mismatches", "pool_stats")}), flush=True)
    rep = REPO / ".reports"
    rep.mkdir(exist_ok=True)
    path = rep / f"bench_ab_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("report:", path)


if __name__ == "__main__":
    main()
