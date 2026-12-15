"""Fast-runner throughput with the rollout-time distribution (verify.py reports only the median).

    python tools/tput_probe.py --main <main checkout> --report .reports/verify_X.json [--seconds 120]
        [--env STS2_SETTLE_SEL=0] [--workers 4]
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verify  # noqa: E402


def timed(args):
    t = time.monotonic()
    verify._rollout(args[:3])
    return args[3], time.monotonic() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--env", default="")
    args = ap.parse_args()
    main_root = pathlib.Path(args.main).resolve()
    gym = main_root / ".data/gym/saves"
    names = [r["save"] for r in json.loads(pathlib.Path(args.report).read_text(encoding="utf-8"))["fights"]["results"]]
    names = [n for n in names if (gym / n).exists()]
    saves = {n: (gym / n).read_text(encoding="utf-8") for n in names}
    env = {"STS2_QUIET": "1"}
    for kv in filter(None, args.env.split(",")):
        k, v = kv.split("=", 1)
        env[k] = v
    jobs = iter([("fast", saves[n], k, n) for k in range(1000) for n in names])
    times, started = [], time.monotonic()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=verify._init_worker,
                             initargs=(str(main_root / "simulator"), "", str(verify.fast_dir()), env)) as ex:
        pending = {ex.submit(timed, next(jobs)) for _ in range(args.workers * 2)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in finished:
                times.append(f.result())
            if time.monotonic() - started < args.seconds:
                for _ in finished:
                    pending.add(ex.submit(timed, next(jobs)))
    elapsed = time.monotonic() - started
    secs = sorted(t for _, t in times)
    q = lambda p: round(secs[min(len(secs) - 1, int(p * len(secs)))], 3)  # noqa: E731
    slow = sorted(times, key=lambda x: -x[1])[:15]
    by_save = {}
    for n, t in times:
        by_save.setdefault(n, []).append(t)
    out = {"env": env, "workers": args.workers, "rollouts": len(times), "seconds": round(elapsed, 1),
           "per_sec": round(len(times) / elapsed, 2), "p50": q(.5), "p90": q(.9), "p99": q(.99), "max": q(1 - 1e-9),
           "sum_sec": round(sum(secs), 1), "over_1s": sum(t > 1 for t in secs), "over_4s": sum(t > 4 for t in secs),
           "slowest": [[n, round(t, 2)] for n, t in slow],
           "slow_saves_mean": sorted(([n, round(sum(v) / len(v), 2), len(v)] for n, v in by_save.items()),
                                     key=lambda x: -x[1])[:10]}
    print(json.dumps(out, indent=1))
    rep = pathlib.Path(__file__).resolve().parents[1] / ".reports"
    (rep / f"tput_probe_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
