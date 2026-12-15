"""Cross-platform equivalence gate (portability spec rule 3).

  record (on the the training PC):  python tools/linux_gate.py record --main <main repo> --out gate_set --saves 50
      copies N gym saves into gate_set/saves/ and writes gate_set/expected.json with the per-step
      state digests of each fight (fast runner, fixed shuffle seed).
  check (on Linux):     python tools/linux_gate.py check --main <main repo> --gate gate_set
      replays the same saves with the same shuffle seed and compares digests at every step.
Exit code 0 only if all fights are identical at every step. Writes .reports/linux_gate.json.
Paths come from arguments/environment (FASTSIM_RUNNER for the built runner folder)."""
import argparse
import json
import os
import pathlib
import platform
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify  # noqa: E402

SEED = 11


def gym_saves(main):
    return sorted(pathlib.Path(main, ".data/gym/saves").glob("*.json"))


def play(paths, shuffle):
    runner = verify.Runner(verify.fast_dir(), env={"STS2_QUIET": "1"})
    out = {}
    try:
        for path in paths:
            text = pathlib.Path(path).read_text(encoding="utf-8")
            try:
                hashes, requests, _ = verify.fight_requests(runner, text, shuffle)
                out[pathlib.Path(path).name] = hashes
            except Exception as error:  # a crashed runner counts as a mismatch
                out[pathlib.Path(path).name] = [f"error: {error}"]
                runner.close()
                runner = verify.Runner(verify.fast_dir(), env={"STS2_QUIET": "1"})
    finally:
        runner.close()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--main", required=True)
    rec.add_argument("--out", required=True)
    rec.add_argument("--saves", type=int, default=50)
    rec.add_argument("--only", nargs="+", help="re-record just these save files into an existing --out gate set")
    chk = sub.add_parser("check")
    chk.add_argument("--main", required=True)
    chk.add_argument("--gate", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(pathlib.Path(args.main) / "simulator"))
    if args.mode == "record" and args.only:
        out = pathlib.Path(args.out)
        spec = json.loads((out / "expected.json").read_text(encoding="utf-8"))
        for name in args.only:
            src = pathlib.Path(args.main, ".data/gym/saves", name)
            if src.exists():
                (out / "saves" / name).write_bytes(src.read_bytes())
        spec["fights"].update(play([out / "saves" / n for n in args.only], spec["shuffle"]))
        spec["os"] = platform.platform()
        (out / "expected.json").write_text(json.dumps(spec), encoding="utf-8")
        print(f"re-recorded {len(args.only)} fights into {out}")
        return 0
    if args.mode == "record":
        out = pathlib.Path(args.out)
        (out / "saves").mkdir(parents=True, exist_ok=True)
        picks = gym_saves(args.main)[:: max(1, len(gym_saves(args.main)) // args.saves)][: args.saves]
        for p in picks:
            (out / "saves" / p.name).write_bytes(p.read_bytes())
        expected = play([out / "saves" / p.name for p in picks], SEED)
        (out / "expected.json").write_text(json.dumps({"os": platform.platform(), "shuffle": SEED,
                                                       "fights": expected}), encoding="utf-8")
        print(f"recorded {len(expected)} fights to {out}")
        return 0
    gate = pathlib.Path(args.gate)
    spec = json.loads((gate / "expected.json").read_text(encoding="utf-8"))
    got = play([gate / "saves" / name for name in spec["fights"]], spec["shuffle"])
    bad = {}
    for name, hashes in spec["fights"].items():
        have = got.get(name, [])
        if have != hashes:
            step = next((i for i, (a, b) in enumerate(zip(hashes, have)) if a != b), min(len(hashes), len(have)))
            bad[name] = {"first_diff_step": step, "expected_len": len(hashes), "got_len": len(have)}
    report = {"recorded_on": spec["os"], "checked_on": platform.platform(), "fights": len(spec["fights"]),
              "identical": len(spec["fights"]) - len(bad), "mismatches": bad}
    pathlib.Path(".reports").mkdir(exist_ok=True)
    pathlib.Path(".reports/linux_gate.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{report['identical']}/{report['fights']} fights identical at every step"
          + ("" if not bad else f"; first mismatches: {list(bad)[:5]}"))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
