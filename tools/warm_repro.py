"""Reproduce a fight that differs only in a long-lived fast process: replay verify's gym-save order
in one fast runner up to the target, then play the target several times from file and from memory
and compare the hashes (plus the request and field differences at the first divergence).

    python tools/warm_repro.py --main <main checkout> --target GY575749980_2_2.json [--repeats 6]
"""
import argparse
import json
import pathlib
import random
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from verify import Runner, fast_dir, first_difference, fight_requests  # noqa: E402
from fight_diag import Recording, json_diff, short  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--saves", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--shuffle", type=int, default=11)
    ap.add_argument("--report", help="verify report: replay its fight order (the gym folder changes)")
    args = ap.parse_args()
    main_root = pathlib.Path(args.main).resolve()
    sys.path.insert(0, str(main_root / "simulator"))
    gym = main_root / ".data/gym/saves"
    names = sorted(p.name for p in gym.glob("*.json"))
    random.Random(1).shuffle(names)
    names = names[:args.saves]
    if args.report:
        names = [r["save"] for r in json.loads(pathlib.Path(args.report).read_text(encoding="utf-8"))["fights"]["results"]]
    idx = names.index(args.target)
    work = pathlib.Path(tempfile.mkdtemp(prefix="warm_repro_"))
    c = Runner(fast_dir(), {"STS2_QUIET": "1"})
    try:
        rec = Recording(c)
        h_cold, req_cold, _ = fight_requests(rec, (gym / args.target).read_text(encoding="utf-8"), args.shuffle,
                                             end_path=work / "c.json")
        cold = {"mode": "cold", "h": h_cold, "req": req_cold, "resp": rec.responses}
    finally:
        c.close()
    f = Runner(fast_dir(), {"STS2_QUIET": "1"})
    plays = []
    t = time.monotonic()
    try:
        # verify plays each save as: file, file, memory, batch; mimic the first three
        missing = 0
        for n in names[:idx]:
            if not (gym / n).exists():
                missing += 1
                continue
            sj = (gym / n).read_text(encoding="utf-8")
            fight_requests(f, sj, args.shuffle, end_path=work / "e.json")
            fight_requests(f, sj, args.shuffle, end_path=work / "e.json")
            f.send({"cmd": "load_save", "json": sj})
            f.send({"cmd": "write_continue_save", "path": "mem:v"})
            fight_requests(f, None, args.shuffle, path="mem:v", end_path=work / "e.json")
        warm_sec = round(time.monotonic() - t, 1)
        sj = (gym / args.target).read_text(encoding="utf-8")
        for k in range(args.repeats):
            mem = k % 3 == 2
            if mem:
                f.send({"cmd": "load_save", "json": sj})
                f.send({"cmd": "write_continue_save", "path": "mem:v"})
            rec = Recording(f)
            h, req, _ = fight_requests(rec, None if mem else sj, args.shuffle, path="mem:v" if mem else None,
                                       end_path=work / "e.json")
            plays.append({"mode": "memory" if mem else "file", "h": h, "req": req, "resp": rec.responses})
        info = f.send({"cmd": "fast_info"})
    finally:
        f.close()
    ref = cold
    rows = []
    for k, p in enumerate(plays):
        d = first_difference(ref["h"], p["h"])
        row = {"play": k, "mode": p["mode"], "steps": len(p["h"]), "vs_cold": d}
        if d is not None and d >= 1:
            row["request"] = p["req"][d - 1] if d - 1 < len(p["req"]) else None
            if d < min(len(ref["resp"]), len(p["resp"])):
                row["fields"] = [[q, short(a, 100), short(b, 100)] for q, a, b in json_diff(ref["resp"][d], p["resp"][d])[:12]]
        errs = [r for r in p["resp"] if r.get("type") == "error"]
        if errs:
            row["error"] = {k: errs[0].get(k) for k in ("message", "stack_trace")}
        rows.append(row)
        print(json.dumps(row)[:1500], flush=True)
    out = {"target": args.target, "index": idx, "warm_fights": idx * 3, "warm_sec": warm_sec, "missing_saves": missing,
           "runs": info.get("runs"), "plays": rows}
    rep = pathlib.Path(__file__).resolve().parents[1] / ".reports"
    path = rep / f"warm_repro_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("index", idx, "warm_sec", warm_sec, "report:", path)


if __name__ == "__main__":
    main()
