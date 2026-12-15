"""Replay a linux_gate set N times in one fast runner (as `check` does) and list every fight whose
digests differ from expected.json, with the request and differing fields at the first difference.

    python tools/gate_repeat.py --main <main checkout> --gate gate_set --passes 3
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verify  # noqa: E402
from fight_diag import Recording, json_diff, short  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--gate", default="gate_set")
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args()
    sys.path.insert(0, str(pathlib.Path(args.main) / "simulator"))
    gate = pathlib.Path(args.gate)
    spec = json.loads((gate / "expected.json").read_text(encoding="utf-8"))
    runner = verify.Runner(verify.fast_dir(), env={"STS2_QUIET": "1"})
    bad = []
    try:
        for p in range(args.passes):
            for i, (name, expected) in enumerate(spec["fights"].items()):
                rec = Recording(runner)
                h, req, _ = verify.fight_requests(rec, (gate / "saves" / name).read_text(encoding="utf-8"), spec["shuffle"])
                d = verify.first_difference(expected, h)
                if d is not None:
                    row = {"pass": p, "index": i, "save": name, "step": d,
                           "request": req[d - 1] if 0 < d <= len(req) else None,
                           "decision_got": rec.responses[d].get("decision") if d < len(rec.responses) else None,
                           "message": (rec.responses[d].get("message") or "")[:200] if d < len(rec.responses) else None}
                    bad.append(row)
                    print(json.dumps(row), flush=True)
            print(f"pass {p} done, {len(bad)} mismatches so far", flush=True)
    finally:
        runner.close()
    out = pathlib.Path(__file__).resolve().parents[1] / ".reports" / f"gate_repeat_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"passes": args.passes, "fights": len(spec["fights"]), "mismatches": bad}, indent=1), encoding="utf-8")
    print("report:", out)


if __name__ == "__main__":
    main()
