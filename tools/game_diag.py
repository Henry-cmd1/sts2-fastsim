"""Where does a verify game diverge? Plays one seed in the old runner and in a fresh fast runner
(same heuristic as verify.play_game) and prints the requests and decisions around the first difference.

    python tools/game_diag.py --main <main checkout> --seeds FASTV0001,FASTV0003 [--fast-env STS2_SETTLE_SEL=0]
"""
import argparse
import json
import pathlib
import random
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from verify import Runner, digest, fast_dir  # noqa: E402


def play(runner, seed, steps, save_dir, tag):
    from full_run import choose
    rng = random.Random(seed)
    rows, seen = [], set()
    state = runner.send({"cmd": "start_run", "character": "Ironclad", "ascension": 0, "seed": seed})
    rows.append(({"cmd": "start_run"}, state))
    for _ in range(steps):
        if state.get("type") == "error" or state.get("decision") == "game_over":
            break
        ctx = state.get("context") or {}
        where = (ctx.get("act"), ctx.get("floor"))
        if state.get("decision") == "combat_play" and where not in seen:
            seen.add(where)
            saved = runner.send({"cmd": "write_continue_save", "path": str(save_dir / f"{tag}_{seed}_{where}.json")})
            rows.append(({"cmd": "write_continue_save"}, saved))
        try:
            request = choose(state, rng)
        except RuntimeError:
            break
        state = runner.send(request)
        rows.append((request, state))
    return rows


def brief(state):
    ctx = state.get("context") or {}
    p = state.get("player") or {}
    return {"decision": state.get("decision"), "room": ctx.get("room_type"), "floor": ctx.get("floor"),
            "event": state.get("event_name"), "deck_size": p.get("deck_size"), "hp": p.get("hp")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--seeds", default="FASTV0001,FASTV0002,FASTV0003")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--fast-env", default="", help="comma list K=V for the fast runner")
    ap.add_argument("--context", type=int, default=3)
    args = ap.parse_args()
    sys.path.insert(0, str(pathlib.Path(args.main).resolve() / "simulator"))
    import setup_headless
    base, fast = setup_headless.OUTPUT, fast_dir()
    fenv = {"STS2_QUIET": "1"}
    for kv in filter(None, args.fast_env.split(",")):
        k, v = kv.split("=", 1)
        fenv[k] = v
    work = pathlib.Path(tempfile.mkdtemp(prefix="game_diag_"))
    out = {"fast_env": fenv, "seeds": {}}
    for seed in args.seeds.split(","):
        res = {}
        for tag, folder, env in (("base", base, {"STS2_QUIET": "1"}), ("fast", fast, fenv)):
            r = Runner(folder, env=env)
            try:
                res[tag] = play(r, seed, args.steps, work, tag)
            finally:
                r.close()
        b, f = res["base"], res["fast"]
        d = next((i for i, (x, y) in enumerate(zip(b, f)) if digest(x[1]) != digest(y[1])), None)
        if d is None and len(b) != len(f):
            d = min(len(b), len(f))
        row = {"steps_base": len(b), "steps_fast": len(f), "diverged_at": d}
        if d is not None:
            lo = max(0, d - args.context)
            row["window"] = [{"i": i, "request": b[i][0] if i < len(b) else None,
                              "base": brief(b[i][1]) if i < len(b) else None,
                              "fast": brief(f[i][1]) if i < len(f) else None,
                              "same": i < len(b) and i < len(f) and digest(b[i][1]) == digest(f[i][1])}
                             for i in range(lo, min(d + 2, max(len(b), len(f))))]
            prev = b[d - 1][1] if d > 0 else {}
            row["prompt_before"] = {k: prev.get(k) for k in ("decision", "event_name", "options", "cards", "prompt",
                                                             "min_select", "max_select") if k in prev}
        out["seeds"][seed] = row
        print(json.dumps({seed: row}, indent=1)[:4000], flush=True)
    rep = pathlib.Path(__file__).resolve().parents[1] / ".reports"
    rep.mkdir(exist_ok=True)
    import time
    path = rep / f"game_diag_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("report:", path)


if __name__ == "__main__":
    main()
