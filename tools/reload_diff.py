"""Why is a game continued after a reload not equal to live play? Diff the run state of both.

Plays a seeded game with the heuristic policy up to a map_select decision `--at` map decisions in (early
enough to be before the first divergence), saves a checkpoint there, then:
  live:   flattens the run state (reflection over RunState, 5 levels) and keeps playing the next
          requests, flattening again after each one;
  loaded: a fresh fast runner loads the checkpoint, flattens, replays the same requests.
The first request after which the two game states (responses) differ, and every run-state field that
differs before it (for example an RNG counter or an odds table that load_save does not restore), are
printed. Find the field to patch (setup_fast.py's LoadSave patch) or to include in checkpoints.

    python tools/reload_diff.py --main "<slay-the-spire-2-ai folder>" --seed ARCH0002 --at 2
"""
import argparse
import json
import pathlib
import random
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify import Runner, digest, fast_dir  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True)
    parser.add_argument("--seed", default="ARCH0002")
    parser.add_argument("--at", type=int, default=2, help="checkpoint at the Nth map_select (0 = first)")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--runner", choices=["fast", "base"], default="fast")
    args = parser.parse_args()
    main_root = pathlib.Path(args.main).expanduser().resolve()
    sys.path.insert(0, str(main_root / "simulator"))
    import setup_headless
    from full_run import choose
    folder = fast_dir() if args.runner == "fast" else setup_headless.OUTPUT
    work = pathlib.Path(tempfile.mkdtemp(prefix="fastsim_reload_"))
    live = Runner(folder, {"STS2_QUIET": "1"})
    rng = random.Random(args.seed)
    state = live.send({"cmd": "start_run", "character": "Ironclad", "ascension": 0, "seed": args.seed})
    maps = 0
    after = []
    save_path = work / "ck.json"
    saved = False
    for _ in range(args.steps):
        if state.get("type") == "error" or state.get("decision") == "game_over":
            break
        if state.get("decision") == "map_select" and not saved:
            if maps == args.at:
                r = live.send({"cmd": "write_continue_save", "path": str(save_path)})
                assert r.get("success"), r
                saved = True
                flat_live = live.send({"cmd": "runstate_digest", "depth": args.depth})["fields"]
            maps += 1
        request = choose(state, rng)
        if saved:
            after.append(request)
        state = live.send(request)
        if saved:
            states_live = locals().setdefault("states_live", [])
            states_live.append((digest(state), state))
            if len(after) >= 120:
                break
    states_live = locals().get("states_live", [])
    # loaded
    loaded = Runner(folder, {"STS2_QUIET": "1"})
    first = loaded.send({"cmd": "load_save", "path": str(save_path)})
    flat_loaded = loaded.send({"cmd": "runstate_digest", "depth": args.depth})["fields"]
    print(f"checkpoint at map #{args.at}; replaying {len(after)} requests")
    keys = sorted(set(flat_live) | set(flat_loaded))
    diff0 = {k: (flat_live.get(k), flat_loaded.get(k)) for k in keys if flat_live.get(k) != flat_loaded.get(k)}
    print(f"run-state fields differing right after load: {len(diff0)} of {len(keys)}")
    for k, v in list(diff0.items())[:60]:
        print("  ", k, v)
    bad = None
    for i, request in enumerate(after):
        state = loaded.send(request)
        if digest(state) != states_live[i][0]:
            bad = i
            break
    if bad is None:
        print("loaded game stayed equal to live for all replayed requests (try another --at / --seed)")
    else:
        print(f"first differing response after {bad + 1} requests; request: {json.dumps(after[bad])[:200]}")
        flat_live2 = None
        print("live decision:", states_live[bad][1].get("decision"), "| loaded decision:", state.get("decision"))
    out = HERE.parent / ".reports"
    out.mkdir(exist_ok=True)
    (out / f"reload_diff_{args.seed}_{args.at}.json").write_text(json.dumps(
        {"after_load_differences": {k: list(v) for k, v in diff0.items()}, "first_bad_request": bad,
         "requests": after[:bad + 1 if bad is not None else 0]}, indent=1), encoding="utf-8")
    live.close()
    loaded.close()


if __name__ == "__main__":
    main()
