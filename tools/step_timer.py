"""Time every request of one fight (fast or old runner) to find slow steps.

    python tools/step_timer.py --main <main checkout> --save GQ761626567_2_16.json [--base] [--env K=V]
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from verify import Runner, fast_dir, fight_requests  # noqa: E402


class Timed:
    def __init__(self, runner):
        self.runner, self.rows = runner, []

    def send(self, request):
        t = time.monotonic()
        state = self.runner.send(request)
        self.rows.append((round(time.monotonic() - t, 3), request.get("action") or request.get("cmd"),
                          state.get("decision"), state.get("type"), (state.get("message") or "")[:120]))
        return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--save", required=True)
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--env", default="")
    ap.add_argument("--shuffle", type=int, default=0)
    ap.add_argument("--min", type=float, default=0.2, help="print requests slower than this (s)")
    args = ap.parse_args()
    root = pathlib.Path(args.main).resolve()
    sys.path.insert(0, str(root / "simulator"))
    env = {"STS2_QUIET": "1"}
    for kv in filter(None, args.env.split(",")):
        k, v = kv.split("=", 1)
        env[k] = v
    if args.base:
        import setup_headless
        folder = setup_headless.OUTPUT
    else:
        folder = fast_dir()
    sj = (root / ".data/gym/saves" / args.save).read_text(encoding="utf-8")
    r = Runner(folder, env)
    try:
        for play in range(2):
            rec = Timed(r)
            t = time.monotonic()
            fight_requests(rec, sj, args.shuffle)
            print(f"play {play}: {time.monotonic() - t:.2f}s, {len(rec.rows)} requests")
            for row in rec.rows:
                if row[0] > args.min or row is rec.rows[-1]:
                    print("  ", json.dumps(row))
    finally:
        r.close()


if __name__ == "__main__":
    main()
