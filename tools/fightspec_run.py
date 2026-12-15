"""Play fights built from specs (docs/data/human_deck_fightspecs.jsonl on main) on the fast runner, in parallel.

  python tools/fightspec_run.py --main <main repo> --specs <jsonl> --template <act-2 gym save> --shuffles 8 --workers 4

Per spec and shuffle (set_draw_order with a seeded permutation, so every deck sees the same variety), build
the fight in ONE `batch` request, then play it to the end with the main project's `choose` policy.
Output .reports/fightspec_run.json: per spec the outcomes (win/death, HP lost, rounds), the build state
(did it reach combat_play, errors, unmapped ids), and an overall table by encounter. Rows whose build
fails are reported, not skipped silently."""
import argparse
import json
import os
import pathlib
import random
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

END = {"card_reward", "map_select", "game_over", "rewards", "event_choice", "rest_site", "shop", "treasure"}
_w = {}


def init(main, template):
    sys.path.insert(0, str(pathlib.Path(main) / "simulator"))
    import verify
    _w["runner"] = verify.Runner(verify.fast_dir(), env={"STS2_QUIET": "1"})
    _w["template"] = pathlib.Path(template).read_text(encoding="utf-8") if template else None
    _w["verify"] = verify


def play(job):
    from archive.fightspec import build_requests
    from full_run import choose
    spec, shuffle = job
    runner = _w["runner"]
    reqs = build_requests(spec, _w["template"])
    state = runner.send({"cmd": "batch", "requests": reqs})
    row = {"seed": spec["seed"], "encounter": spec["encounter"], "shuffle": shuffle, "unmapped": spec.get("unmapped", [])}
    if state.get("decision") != "combat_play":
        row.update(built=False, message=state.get("message"), decision=state.get("decision"))
        return row
    hp0 = (state.get("player") or {}).get("hp")
    rng = random.Random(shuffle)
    ids = _w["verify"].deck_ids(state)
    rng.shuffle(ids)
    state = runner.send({"cmd": "set_draw_order", "cards": ids})
    state = runner.send({"cmd": "get_state"})
    steps = 0
    while steps < 600 and state.get("decision") not in END and state.get("type") != "error":
        state = runner.send(choose(state, rng))
        steps += 1
    hp1 = (state.get("player") or {}).get("hp")
    row.update(built=True, end=state.get("decision"), steps=steps, hp_start=hp0, hp_end=hp1,
               died=state.get("decision") == "game_over", error=state.get("message") if state.get("type") == "error" else None)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--template")
    ap.add_argument("--shuffles", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    specs = [json.loads(l) for l in pathlib.Path(a.specs).read_text(encoding="utf-8").splitlines() if l.strip()]
    jobs = [(s, k) for s in specs for k in range(a.shuffles)]
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.main, a.template)) as pool:
        rows = list(pool.map(play, jobs, chunksize=2))
    by = {}
    for r in rows:
        e = by.setdefault(r["encounter"], {"n": 0, "built": 0, "deaths": 0, "hp_lost": 0.0})
        e["n"] += 1
        if r.get("built"):
            e["built"] += 1
            e["deaths"] += bool(r["died"])
            if r["hp_start"] is not None and r["hp_end"] is not None:
                e["hp_lost"] += max(0, r["hp_start"] - r["hp_end"])
    for e in by.values():
        e["death_rate"] = e["deaths"] / max(1, e["built"])
        e["mean_hp_lost"] = e["hp_lost"] / max(1, e["built"])
    pathlib.Path(".reports").mkdir(exist_ok=True)
    pathlib.Path(".reports/fightspec_run.json").write_text(json.dumps({"by_encounter": by, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(by, indent=1))


if __name__ == "__main__":
    main()
