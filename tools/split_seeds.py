"""Split a seed range between machines and merge their per-seed results (the training PC + Mac gate sharing).

  python tools/split_seeds.py plan --start 0 --count 512 --weights a=3,b=1      # prints each machine's seeds
  python tools/split_seeds.py plan ... --machine b --out seeds_mac.txt             # seed list for one machine
  python tools/split_seeds.py merge a.jsonl b.jsonl --count 512 --out merged.jsonl

Assignment is interleaved by weight (seed i goes to the machine that is furthest behind its share), so every machine
gets a spread over the seed range and a straggler hurts less; it is deterministic, so rerunning gives the same split.
`merge` checks that every seed 0..count-1 appears exactly once (key "seed" or the first field), reports missing or
duplicated seeds, and writes the union sorted by seed. Cross-machine exactness is covered by linux_gate.py check
(50/50 on the Mac, one fight pending re-record)."""
import argparse
import json
import pathlib
import sys


def plan(start, count, weights):
    names = list(weights)
    got = {n: 0 for n in names}
    total = sum(weights.values())
    out = {n: [] for n in names}
    for k in range(count):
        # the machine most below its target share after k+1 seeds
        target = {n: (k + 1) * weights[n] / total for n in names}
        n = max(names, key=lambda m: target[m] - got[m])
        got[n] += 1
        out[n].append(start + k)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--weights", required=True, help="name=weight,... e.g. a=3,b=1 (relative speed)")
    p.add_argument("--machine")
    p.add_argument("--out")
    m = sub.add_parser("merge")
    m.add_argument("files", nargs="+")
    m.add_argument("--start", type=int, default=0)
    m.add_argument("--count", type=int, required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "plan":
        weights = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(","))}
        result = plan(a.start, a.count, weights)
        if a.machine:
            text = "\n".join(str(s) for s in result[a.machine])
            (pathlib.Path(a.out).write_text(text + "\n") if a.out else print(text))
        else:
            for n, seeds in result.items():
                print(f"{n}: {len(seeds)} seeds, first {seeds[:6]}")
        return 0
    rows = {}
    dup = []
    for f in a.files:
        for line in pathlib.Path(f).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            seed = r["seed"] if isinstance(r, dict) and "seed" in r else r[0]
            if seed in rows:
                dup.append(seed)
            rows[seed] = r
    want = set(range(a.start, a.start + a.count))
    missing = sorted(want - set(rows))
    print(f"{len(rows)} seeds merged; missing {len(missing)} {missing[:10]}; duplicated {len(dup)} {dup[:10]}")
    pathlib.Path(a.out).write_text("\n".join(json.dumps(rows[k]) for k in sorted(rows)) + "\n", encoding="utf-8")
    return 0 if not missing and not dup else 1


if __name__ == "__main__":
    sys.exit(main())
