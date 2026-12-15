"""How much of a fresh runner's time is .NET start-up/JIT, and do runtime settings cut it?

For each environment variant, start fresh fast-runner processes and time: process start to the 'ready'
line, then load_save of a saved fight, then the fight itself played with the heuristic policy.

    python tools/startup_bench.py --main "<slay-the-spire-2-ai folder>" --reps 5 [--runner fast|base]

Variants are DOTNET_* environment switches (no code changes): tiered PGO off, quick JIT for loops, no
tiered compilation, TieredCompilation with a larger background JIT budget, a larger gen0 GC budget.
Run when the machine is otherwise quiet or at least equally busy for all variants (they run interleaved).
"""
import argparse
import json
import pathlib
import random
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify import Runner, fast_dir, fight_requests  # noqa: E402

VARIANTS = {
    "default": {},
    "pgo_off": {"DOTNET_TieredPGO": "0"},
    "quickjit_loops": {"DOTNET_TC_QuickJitForLoops": "1", "DOTNET_OSR_HitLimit": "2", "DOTNET_TieredPGO": "0"},
    "no_tiering": {"DOTNET_TieredCompilation": "0"},
    "tc_bg_fast": {"DOTNET_TieredPGO": "0", "DOTNET_TC_BackgroundWorkerTimeoutMs": "0", "DOTNET_TC_CallCountThreshold": "10"},
    "gen0_64mb": {"DOTNET_GCgen0size": "0x4000000", "DOTNET_TieredPGO": "0"},
    "conserve_off_concurrent_gc_off": {"DOTNET_gcConcurrent": "0", "DOTNET_TieredPGO": "0"},
}


def one(folder, env, save_json, seed):
    t0 = time.perf_counter()
    r = Runner(folder, {"STS2_QUIET": "1", **env})
    t_ready = time.perf_counter() - t0
    try:
        t1 = time.perf_counter()
        hashes, _, _ = fight_requests(r, save_json, seed)
        t_fight = time.perf_counter() - t1
    finally:
        r.close()
    return t_ready, t_fight, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--saves", type=int, default=3)
    parser.add_argument("--runner", choices=["fast", "base"], default="fast")
    args = parser.parse_args()
    main_root = pathlib.Path(args.main).expanduser().resolve()
    sys.path.insert(0, str(main_root / "simulator"))
    import setup_headless
    folder = fast_dir() if args.runner == "fast" else setup_headless.OUTPUT
    saves = sorted((main_root / ".data/gym/saves").glob("*.json"))
    random.Random(2).shuffle(saves)
    texts = [p.read_text(encoding="utf-8") for p in saves[:args.saves]]
    results = {name: {"ready": [], "fight": [], "exact": True} for name in VARIANTS}
    reference = {}
    for rep in range(args.reps + 1):                       # rep 0 warms the disk cache; not counted
        for name, env in VARIANTS.items():
            for k, text in enumerate(texts):
                ready, fight, hashes = one(folder, env, text, 11 + k)
                if k not in reference:
                    reference[k] = hashes
                results[name]["exact"] &= hashes == reference[k]
                if rep:
                    results[name]["ready"].append(ready)
                    results[name]["fight"].append(fight)
        print(f"rep {rep} done", flush=True)
    out = {}
    for name, r in results.items():
        out[name] = {"ready_sec_median": round(statistics.median(r["ready"]), 3),
                     "fight_sec_median": round(statistics.median(r["fight"]), 3),
                     "total_sec_median": round(statistics.median(a + b for a, b in zip(r["ready"], r["fight"])), 3),
                     "same_states_as_default": r["exact"]}
    base = out["default"]["total_sec_median"]
    for name in out:
        out[name]["speedup_vs_default"] = round(base / out[name]["total_sec_median"], 3)
    print(json.dumps(out, indent=1))
    reports = HERE.parent / ".reports"
    reports.mkdir(exist_ok=True)
    (reports / f"startup_bench_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
