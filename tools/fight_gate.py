"""Gate check for fights that verify.py flags against the old runner.

For each save: old runner once; fast runner cold (new process), warm (same process again), from a
memory checkpoint, and one batch replay. Fast self-consistency = cold == warm == memory and batch
final == warm final. Against the old runner: the request before the first difference, both responses
in brief, and whether the old runner's reply still shows the pre-answer state ('base_unsettled').

    python tools/fight_gate.py --main <main checkout> --report .reports/verify_X.json
    python tools/fight_gate.py --main <main checkout> --saves A.json,B.json
"""
import argparse
import json
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from verify import Runner, digest, fast_dir, first_difference, fight_requests  # noqa: E402
from fight_diag import Recording, json_diff, short  # noqa: E402

SELECTION = {"select_cards", "skip_select", "select_card_reward", "skip_card_reward", "claim_reward", "skip_reward",
             "select_reward", "proceed", "choose_bundle"}
VOLATILE = ("player", "hand", "draw_pile", "discard_pile", "exhaust_pile", "enemies", "energy")


def view(state):
    p = state.get("player") or {}
    ctx = state.get("context") or {}
    return {"decision": state.get("decision"), "room": ctx.get("room_type"), "hp": p.get("hp"),
            "energy": state.get("energy", p.get("energy")), "hand": [c.get("id") for c in state.get("hand") or []],
            "deck_size": p.get("deck_size")}


def play(runner, save_json, shuffle, work, tag, path=None):
    rec = Recording(runner)
    h, req, last = fight_requests(rec, save_json, shuffle, path=path, end_path=work / f"{tag}.json")
    return h, req, rec.responses, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--report", help="verify report: take its failing fights")
    ap.add_argument("--saves", default="")
    ap.add_argument("--shuffle", type=int, default=11)
    args = ap.parse_args()
    main_root = pathlib.Path(args.main).resolve()
    sys.path.insert(0, str(main_root / "simulator"))
    import setup_headless
    base, fast = setup_headless.OUTPUT, fast_dir()
    names = [s for s in args.saves.split(",") if s]
    if args.report:
        rows = json.loads(pathlib.Path(args.report).read_text(encoding="utf-8"))["fights"]["results"]
        names += [r["save"] for r in rows if r["fresh_vs_warm"] is not None or r["warm_twice"] is not None
                  or r.get("memory_snapshot") is not None or not r["batch_final_equal"]]
    gym = main_root / ".data/gym/saves"
    work = pathlib.Path(tempfile.mkdtemp(prefix="fight_gate_"))
    env = {"STS2_QUIET": "1"}
    out = []
    for n in names:
        save_json = (gym / n).read_text(encoding="utf-8")
        r = Runner(base, env)
        try:
            hb, req, rb, lastb = play(r, save_json, args.shuffle, work, "b")
        finally:
            r.close()
        f = Runner(fast, env)
        try:
            h1, _, r1, last1 = play(f, save_json, args.shuffle, work, "f1")
            h2, _, r2, last2 = play(f, save_json, args.shuffle, work, "f2")
            f.send({"cmd": "load_save", "json": save_json})
            f.send({"cmd": "write_continue_save", "path": "mem:g"})
            h3, _, _, _ = play(f, None, args.shuffle, work, "f3", path="mem:g")
            batch_last = f.send({"cmd": "batch", "requests": [{"cmd": "load_save", "json": save_json}] + req})
        finally:
            f.close()
        row = {"save": n, "steps_base": len(hb), "steps_fast": len(h1),
               "fast_cold_vs_warm": first_difference(h1, h2), "fast_warm_vs_memory": first_difference(h2, h3),
               "fast_batch_final_equal": digest(batch_last) == digest(last2),
               "base_vs_fast": first_difference(hb, h1)}
        row["fast_self_consistent"] = (row["fast_cold_vs_warm"] is None and row["fast_warm_vs_memory"] is None
                                       and row["fast_batch_final_equal"])
        d = row["base_vs_fast"]
        if d is not None and 1 <= d < min(len(rb), len(r1)) + 1 and d - 1 < len(req):
            request = req[d - 1]
            bprev, bnow, fnow = rb[d - 1], rb[d] if d < len(rb) else {}, r1[d] if d < len(r1) else {}
            # pre-effect: the old reply equals the prompt it answered on the volatile fields, the fast one does not
            same_as_prompt = all(bnow.get(k) == bprev.get(k) for k in VOLATILE)
            fast_moved = any(fnow.get(k) != bprev.get(k) for k in VOLATILE) or fnow.get("decision") != bnow.get("decision")
            row.update({"step": d, "request": request, "prompt": view(bprev), "base": view(bnow), "fast": view(fnow),
                        "base_shows_pre_effect": same_as_prompt and fast_moved,
                        "fields": [[p, short(a, 120), short(b, 120)] for p, a, b in json_diff(bnow, fnow)[:12]]})
            row["class"] = ("base_unsettled" if row["fast_self_consistent"] and row["base_shows_pre_effect"]
                            and request.get("action") in SELECTION else
                            "fast_inconsistent" if not row["fast_self_consistent"] else "other")
        else:
            row["class"] = "exact" if row["fast_self_consistent"] else "fast_inconsistent"
        out.append(row)
        print(json.dumps({k: row.get(k) for k in ("save", "class", "fast_cold_vs_warm", "fast_warm_vs_memory",
                                                  "fast_batch_final_equal", "base_vs_fast", "request")}), flush=True)
    counts = {}
    for row in out:
        counts[row["class"]] = counts.get(row["class"], 0) + 1
    print("classes:", counts)
    rep = pathlib.Path(__file__).resolve().parents[1] / ".reports"
    rep.mkdir(exist_ok=True)
    path = rep / f"fight_gate_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps({"counts": counts, "fights": out}, indent=1), encoding="utf-8")
    print("report:", path)


if __name__ == "__main__":
    main()
