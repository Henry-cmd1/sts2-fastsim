"""Does resuming from an archived checkpoint give exactly the same game as playing from the start?

For each seed: play a whole game with the main project's heuristic policy, recording it into an
archive with a checkpoint at every map_select. Then, for sampled checkpoints, bring a runner to that
node with archive.resume() (load the stored save) and replay the remaining requests; every state
must equal the original game's state at the same step. Reports exactness and the time saved.

    python tools/archive_verify.py --main "<slay-the-spire-2-ai folder>" [--seeds 4] [--samples 6] [--runner fast|base] [--reuse]

--reuse resumes all checkpoints in ONE runner process (the warm-pool case); the default starts a
fresh process per resume.
"""
import argparse
import json
import pathlib
import random
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from verify import Runner, digest, fast_dir, field_diff  # noqa: E402
from archive import Archive, RecordingRunner, resume, play_actions  # noqa: E402


class Recorder:
    """Runner wrapper that also keeps every state and digest by request index."""

    def __init__(self, runner):
        self.runner, self.states, self.hashes = runner, [], []

    def send(self, request):
        state = self.runner.send(request)
        if request.get("cmd") in ("start_run", "action", "set_draw_order", "set_player", "enter_room"):
            self.states.append(state)
            self.hashes.append(digest(state))
        return state


def play_recorded(runner, archive, seed, steps):
    from full_run import choose
    rng = random.Random(seed)
    inner = Recorder(runner)
    rec = RecordingRunner(inner, archive, seed, checkpoints="every", scratch=tempfile.gettempdir(), policy_id="heuristic")
    state = rec.send({"cmd": "start_run", "character": "Ironclad", "ascension": 0, "seed": seed})
    for _ in range(steps):
        if state.get("type") == "error" or state.get("decision") == "game_over":
            break
        try:
            request = choose(state, rng)
        except RuntimeError:
            break
        state = rec.send(request)
    rec.finish(score=None, outcome={"decision": state.get("decision")})
    return rec, inner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--runner", choices=["fast", "base"], default="fast")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    main_root = pathlib.Path(args.main).expanduser().resolve()
    sys.path.insert(0, str(main_root / "simulator"))
    import setup_headless
    folder = fast_dir() if args.runner == "fast" else setup_headless.OUTPUT
    work = pathlib.Path(tempfile.mkdtemp(prefix="fastsim_archive_"))
    archive = Archive(work / "archive", "verify", "")
    env = {"STS2_QUIET": "1"}
    report = {"runner": str(folder), "reuse": args.reuse, "seeds": [], "ok": True}
    shared = Runner(folder, env) if args.reuse else None
    rng = random.Random(5)
    for i in range(args.seeds):
        seed = f"ARCH{i:04d}"
        runner = Runner(folder, env)
        t = time.monotonic()
        try:
            rec, inner = play_recorded(runner, archive, seed, args.steps)
        finally:
            runner.close()
        full_time = time.monotonic() - t
        n = len(rec.requests)
        ids = archive.path(seed, rec.requests, create=False)
        marks = [d for d in range(1, len(ids)) if archive.has_checkpoint(ids[d])]
        picks = sorted(rng.sample(marks, min(args.samples, len(marks))))
        row = {"seed": seed, "requests": n, "checkpoints": len(marks), "game_sec": round(full_time, 2),
               "samples": [], "ckpt_kb_avg": round(archive.stats()["ckpt_bytes"] / max(1, archive.stats()["ckpts"]) / 1024, 1)}
        for depth in picks:
            r = shared if args.reuse else Runner(folder, env)
            t = time.monotonic()
            try:
                state, got = resume(archive, r, seed, rec.requests[:depth])
                t_load = time.monotonic() - t
                hashes = [digest(state)]
                states = [state]
                for request in rec.requests[got:]:
                    state = r.send(request)
                    hashes.append(digest(state))
                    states.append(state)
                t_total = time.monotonic() - t
            finally:
                if not args.reuse:
                    r.close()
            want = inner.hashes[got:]            # original states from step `got` on
            bad = next((k for k, (a, b) in enumerate(zip(want, hashes)) if a != b), None)
            if bad is None and len(want) != len(hashes):
                bad = min(len(want), len(hashes))
            sample = {"at": depth, "resumed_depth": got, "load_sec": round(t_load, 3), "replay_sec": round(t_total, 2),
                      "diverged_after_resume_steps": bad}
            if bad is not None and bad < len(states):
                sample["diff"] = field_diff(inner.states[got + bad], states[bad])[:12]
                report["ok"] = False
            row["samples"].append(sample)
            print(json.dumps({k: v for k, v in sample.items() if k != "diff"}), flush=True)
        report["seeds"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "samples"}), flush=True)
    if shared:
        shared.close()
    out = HERE.parent / ".reports"
    out.mkdir(exist_ok=True)
    path = out / f"archive_verify_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"report: {path}\n" + ("EXACT" if report["ok"] else "DIVERGED"))
    if report["ok"]:
        print("If this ran on the production build with the production runner, mark it: "
              "Archive(root, build_label).set_meta('resume_exact', 1)")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
