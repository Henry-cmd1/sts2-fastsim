"""Per-encounter bench from the gym saves (every Act 1/2 elite and boss at the entry states our own runs produced).

  FASTSIM=1 PYTHONPATH=<fastsim>/hook python tools/elite_bench.py --main <main repo> --workers 16 \
      --per-encounter 20 --shuffles 4 [--rooms Elite,Boss] [--acts 1,2] [--policy '{"reranker":1}']

Uses the main project's own rollout (`pair_labels.run`: load the save, shuffle the draw pile, play with the
agent) so results are comparable with its labels; the fast warm-pool hook makes each fight ~0.1-0.3 s of CPU
instead of ~2 s. Output: table by (act, room, encounter): fights, deaths (%), mean HP lost, SE, and the death-
chance per visit with a Wilson interval -> .reports/elite_bench.json (+ printed table). Held-out saves
(collect_bc2.held_out) are excluded unless --include-held-out."""
import argparse
import json
import os
import pathlib
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import sqrt

HERE = pathlib.Path(__file__).resolve().parent
_w = {}


def init(main, policy, champion, look=0):
    sys.path.insert(0, str(pathlib.Path(main) / "simulator"))
    import pair_labels as pl
    import train_v6
    net = champion or (str(train_v6.DIRECTORY / "champion_net.json") if (train_v6.DIRECTORY / "champion_net.json").exists() else None)
    pl.init(train_v6.base_policy(), net)
    _w.update(pl=pl, overrides=json.loads(policy) if policy else {}, look=look)
    if look:
        sys.path.insert(0, str(HERE))
        import lookahead
        lookahead.install(k=look, seed=7)
        _w["lookahead"] = lookahead


def job(args):
    save, seed = args
    pl = _w["pl"]
    agent = pl.make_agent(_w["overrides"])
    if _w.get("look"):
        _w["lookahead"].wrap_decide(agent, enabled=False)       # arm A: one-ply
    res = pl.run(save, seed, agent, random.Random(seed), [])
    out = None if res is None else (res[0], bool(res[1]))
    if _w.get("look"):                                           # arm B: same save, same shuffle, two-turn lookahead
        agent_b = pl.make_agent(_w["overrides"])
        _w["lookahead"].wrap_decide(agent_b, enabled=True)
        res_b = pl.run(save, seed, agent_b, random.Random(seed), [])
        return save, seed, (out, None if res_b is None else (res_b[0], bool(res_b[1])), os.getpid(), dict(_w["lookahead"].STATS))
    return save, seed, out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-encounter", type=int, default=20)
    ap.add_argument("--shuffles", type=int, default=4)
    ap.add_argument("--rooms", default="Elite,Boss")
    ap.add_argument("--acts", default="1,2")
    ap.add_argument("--policy", help="JSON overrides for the agent, e.g. '{\"reranker\":1}'")
    ap.add_argument("--champion")
    ap.add_argument("--include-held-out", action="store_true")
    ap.add_argument("--only", help="substring of the enemies key, e.g. Decimillipede")
    ap.add_argument("--lookahead", type=int, default=0, metavar="K",
                    help="paired arms on every fight: one-ply vs two-turn lookahead (K sampled next hands); reports both")
    a = ap.parse_args()
    main_repo = pathlib.Path(a.main)
    sys.path.insert(0, str(main_repo / "simulator"))
    import collect_bc2
    rows = [json.loads(l) for l in (main_repo / ".data/gym/index.jsonl").read_text(encoding="utf-8").splitlines() if l]
    rooms, acts = set(a.rooms.split(",")), {int(x) for x in a.acts.split(",")}
    groups = {}
    for r in rows:
        if r["room"] not in rooms or r["act"] not in acts:
            continue
        if not a.include_held_out and collect_bc2.held_out(r["save"]):
            continue
        if a.only and a.only not in "+".join(r["enemies"]):
            continue
        groups.setdefault((r["act"], r["room"], "+".join(sorted(set(r["enemies"])))), []).append(r["save"])
    jobs, owner = [], {}
    for key, saves in sorted(groups.items()):
        for save in saves[: a.per_encounter]:
            for k in range(a.shuffles):
                seed = 5_000_000 + k
                jobs.append((save, seed))
                owner[(save, seed)] = key
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.main, a.policy, a.champion, a.lookahead)) as pool:
        results = list(pool.map(job, jobs, chunksize=4))
    if a.lookahead:
        both = {}
        last = {}
        for save, seed, pair in results:
            key = owner[(save, seed)]
            if pair and len(pair) > 3:
                last[pair[2]] = pair[3]          # counters are cumulative per worker process: keep the latest
            if pair and pair[0] and pair[1]:
                e = both.setdefault(key, {"n": 0, "deaths_oneply": 0, "deaths_look": 0, "loss_oneply": 0.0, "loss_look": 0.0})
                e["n"] += 1
                e["deaths_oneply"] += pair[0][1]
                e["deaths_look"] += pair[1][1]
                e["loss_oneply"] += pair[0][0]
                e["loss_look"] += pair[1][0]
        rows = []
        for (act, room, enemies), e in sorted(both.items()):
            n = e["n"]
            rows.append({"act": act, "room": room, "enemies": enemies, "fights": n,
                         "death_oneply": e["deaths_oneply"] / n, "death_look": e["deaths_look"] / n,
                         "death_gain_pts": 100 * (e["deaths_oneply"] - e["deaths_look"]) / n,
                         "mean_loss_oneply": e["loss_oneply"] / n, "mean_loss_look": e["loss_look"] / n})
            print(f"act{act} {room:5s} {enemies[:36]:36s} n={n:4d} death {100*rows[-1]['death_oneply']:5.1f}% -> "
                  f"{100*rows[-1]['death_look']:5.1f}%  loss {rows[-1]['mean_loss_oneply']:5.1f} -> {rows[-1]['mean_loss_look']:5.1f}")
        pathlib.Path(".reports").mkdir(exist_ok=True)
        stats = {k: sum(v.get(k, 0) for v in last.values()) for k in ("calls", "refined", "errors", "incomplete_cards")}
        stats["last_error"] = next((v["last_error"] for v in last.values() if v.get("last_error")), None)
        print("lookahead STATS", stats)
        pathlib.Path(".reports/elite_bench_lookahead.json").write_text(json.dumps({"k": a.lookahead, "rows": rows, "stats": stats}, indent=1), encoding="utf-8")
        return
    table = {}
    for save, seed, res in results:
        t = table.setdefault(owner[(save, seed)], {"fights": 0, "invalid": 0, "deaths": 0, "loss": []})
        if res is None:
            t["invalid"] += 1
            continue
        t["fights"] += 1
        t["deaths"] += res[1]
        t["loss"].append(res[0])
    out = []
    for (act, room, enemies), t in sorted(table.items()):
        n = t["fights"]
        lo, hi = wilson(t["deaths"], n)
        out.append({"act": act, "room": room, "enemies": enemies, "fights": n, "invalid": t["invalid"],
                    "death_rate": t["deaths"] / n if n else None, "death_ci95": [round(lo, 3), round(hi, 3)],
                    "mean_loss": statistics.mean(t["loss"]) if n else None,
                    "loss_se": statistics.stdev(t["loss"]) / sqrt(n) if n > 1 else None})
        print(f"act{act} {room:5s} {enemies[:40]:40s} n={n:4d} deaths={100*out[-1]['death_rate'] if n else 0:5.1f}%  loss={out[-1]['mean_loss'] or 0:5.1f}")
    pathlib.Path(".reports").mkdir(exist_ok=True)
    pathlib.Path(".reports/elite_bench.json").write_text(json.dumps({"seconds": time.perf_counter() - t0, "fights": len(jobs), "table": out}, indent=1), encoding="utf-8")
    print(f"{len(jobs)} fights in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
