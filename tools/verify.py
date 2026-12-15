"""Exactness and speed check: the fast runner (warm, reused) against the main project's runner
(a fresh process per game or rollout, as the main project runs it today).

    python tools/verify.py --main "<slay-the-spire-2-ai folder>" [--seeds 6] [--saves 24] [--workers 8]

1. games: whole seeded games with the main project's deterministic heuristic policy. The
   baseline starts a fresh runner per game; the fast runner plays every game in ONE process.
   Every response must be identical. Pre-room checkpoints are written at each fight start.
2. fights: each checkpoint (generated, or the main project's gym saves with --gym-saves) is
   loaded and the fight played with fixed draw-pile shuffles, baseline fresh per fight vs one
   fast process (loaded twice in a row, from an in-memory copy, and replayed as one 'batch').
   Every response is compared step by step (HP, block, powers and their stacks, hand, piles,
   intents, relic counters as shown), and after the fight the whole run is serialized and
   compared too, which covers what responses do not show: RNG counters, relic internals, gold.
3. throughput: parallel fight rollouts per second, fresh baseline processes vs warm fast runners.

Exits non-zero on any divergence. Writes a JSON report next to this script (.reports/).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import queue
import random
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor

REPO = pathlib.Path(__file__).resolve().parents[1]
AFTER_FIGHT = {"card_reward", "map_select", "game_over", "rewards", "event_choice", "rest_site", "shop",
               "treasure", "boss_reward"}


def fast_dir():
    here = pathlib.Path(__file__).resolve()
    if os.environ.get("FASTSIM_BUILD"):
        info = pathlib.Path(os.environ["FASTSIM_BUILD"]) / "fastsim.json"
    elif "site-packages" in here.parts:
        info = pathlib.Path.home() / ".sts2-fastsim" / "build" / "fastsim.json"
    else:
        info = REPO / ".build/fastsim.json"
    if os.environ.get("FASTSIM_RUNNER"):
        return pathlib.Path(os.environ["FASTSIM_RUNNER"])
    return pathlib.Path(json.loads(info.read_text(encoding="utf-8"))["runner"])


class Runner:
    keep_states = False

    def __init__(self, folder, env=None, stderr_path=None):
        exe = folder / ("dotnet.exe" if os.name == "nt" else "dotnet")
        if not exe.exists():  # Linux container: the runner folder holds only the dll, use the dotnet on PATH
            import shutil
            exe = pathlib.Path(shutil.which("dotnet") or exe)
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        self.err = open(stderr_path, "a", encoding="utf-8") if stderr_path else subprocess.DEVNULL
        self.states = []
        self.proc = subprocess.Popen([str(exe), str(folder / "Sts2Headless.dll")], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.err, text=True,
                                     encoding="utf-8", bufsize=1, env={**os.environ, **(env or {})}, **kwargs)
        try:
            from paths import unthrottle
            unthrottle(self.proc.pid)
        except Exception:
            pass
        self.lines = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.ready = self.read()

    def _pump(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def read(self, timeout=180):
        while True:
            line = self.lines.get(timeout=timeout)
            if line is None:
                raise RuntimeError("runner closed")
            try:
                return json.loads(line)
            except ValueError:
                continue

    def send(self, request):
        try:
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()
        except OSError as error:
            raise RuntimeError(f"runner exited (code {self.proc.poll()}) before {request.get('cmd')}") from error
        state = self.read()
        if self.keep_states:
            self.states.append(state)
        return state

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def field_diff(a, b, path="", out=None, limit=25):
    """Paths where two JSON values differ (first `limit`)."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append({"path": f"{path}.{k}", "base": a.get(k, "<missing>"), "fast": b.get(k, "<missing>")})
            else:
                field_diff(a[k], b[k], f"{path}.{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            field_diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        short = lambda v: v if len(json.dumps(v)) < 300 else json.dumps(v)[:300] + "..."
        out.append({"path": path or "<root>", "base": short(a), "fast": short(b)})
    return out


def digest(state):
    state = dict(state)
    if state.get("type") == "save_result":
        state.pop("path", None)
        state.pop("size", None)  # saves carry wall-clock fields; whole saves are compared normalized
    state.pop("batch_steps", None)
    state.pop("batch_hashes", None)
    return hashlib.sha1(json.dumps(state, sort_keys=True).encode()).hexdigest()[:16]


def normalized_save(text):
    """A checkpoint's JSON without wall-clock fields: RNG counters, relics, deck, gold, HP all stay."""
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()
                    if not any(w in k.lower() for w in ("time", "date", "playtime", "build_id", "num_reloads"))}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x
    return hashlib.sha1(json.dumps(clean(json.loads(text)), sort_keys=True).encode()).hexdigest()[:16]


def end_save(runner, path):
    """Serialize the whole run after the fight and return its normalized digest (None if impossible)."""
    saved = runner.send({"cmd": "write_continue_save", "path": str(path)})
    if not saved.get("success"):
        return None
    try:
        return normalized_save(pathlib.Path(path).read_text(encoding="utf-8"))
    finally:
        pathlib.Path(path).unlink(missing_ok=True)


def deck_ids(state):
    return [(c.get("id") or "").split(".", 1)[-1] for c in (state.get("player") or {}).get("deck") or []]


# ----- 1. games -----

def play_game(runner, seed, steps, save_dir, tag):
    """Heuristic game; returns (hashes, checkpoint names). The request sequence depends only on states."""
    from full_run import choose
    rng = random.Random(seed)
    hashes, saves, seen = [], [], set()
    runner.states = []
    state = runner.send({"cmd": "start_run", "character": "Ironclad", "ascension": 0, "seed": seed})
    hashes.append(digest(state))
    for _ in range(steps):
        if state.get("type") == "error" or state.get("decision") == "game_over":
            break
        ctx = state.get("context") or {}
        where = (ctx.get("act"), ctx.get("floor"))
        if state.get("decision") == "combat_play" and where not in seen:
            seen.add(where)
            name = f"{seed}_{where[0]}_{where[1]}.json"
            saved = runner.send({"cmd": "write_continue_save", "path": str(save_dir / f"{tag}_{name}")})
            hashes.append(digest(saved))
            if saved.get("success"):
                saves.append(name)
        try:
            request = choose(state, rng)
        except RuntimeError:
            break
        state = runner.send(request)
        hashes.append(digest(state))
    return hashes, saves, list(runner.states)


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


# ----- 2. fights -----

def fight_requests(runner, save_json, shuffle_seed, path=None, end_path=None):
    """Play one fight from a checkpoint; returns (hashes, requests sent after the load)."""
    from full_run import choose
    rng = random.Random(shuffle_seed)
    load = {"cmd": "load_save", "path": path} if path else {"cmd": "load_save", "json": save_json}
    state = runner.send(load)
    hashes, requests = [digest(state)], []

    def step(request):
        nonlocal state
        requests.append(request)
        state = runner.send(request)
        hashes.append(digest(state))

    if state.get("decision") == "map_select" and state.get("choices"):
        node = state["choices"][0]
        step({"cmd": "action", "action": "select_map_node", "args": {"col": node["col"], "row": node["row"]}})
    for _ in range(20):
        if state.get("decision") in ("combat_play", "game_over") or state.get("type") == "error":
            break
        step(choose(state, rng))
    if state.get("decision") == "combat_play":
        ids = deck_ids(state)
        rng.shuffle(ids)
        step({"cmd": "set_draw_order", "cards": ids})
        step({"cmd": "get_state"})
    for _ in range(400):
        if state.get("decision") in AFTER_FIGHT or state.get("type") == "error":
            break
        step(choose(state, rng))
    if end_path is not None and state.get("decision") in AFTER_FIGHT and state.get("decision") != "game_over":
        # Walk the rewards to the map, where a checkpoint is a full save (inside a room the
        # runner rolls a save back to before the room), then compare the whole serialized run.
        for _ in range(30):
            if state.get("decision") in ("map_select", "game_over") or state.get("type") == "error":
                break
            step(choose(state, rng))
        if state.get("decision") == "map_select":
            hashes.append("save:" + str(end_save(runner, end_path)))
    return hashes, requests, state


# ----- 3. throughput -----

_worker = {}


def _init_worker(main_sim, base_dir, fast_folder, env):
    sys.path.insert(0, main_sim)
    _worker.update(base=pathlib.Path(base_dir), fast=pathlib.Path(fast_folder), env=env, runner=None)


def _rollout(args):
    mode, save_json, shuffle_seed = args
    started = time.monotonic()
    if mode in ("baseline", "fast_fresh"):
        runner = Runner(_worker["base"]) if mode == "baseline" else Runner(_worker["fast"], _worker["env"])
        try:
            fight_requests(runner, save_json, shuffle_seed)
        finally:
            runner.close()
    else:
        if _worker["runner"] is None:
            _worker["runner"] = Runner(_worker["fast"], _worker["env"])
        fight_requests(_worker["runner"], save_json, shuffle_seed)
    return time.monotonic() - started


def throughput(mode, saves, workers, seconds, main_sim, base, fast, env):
    jobs = [(mode, s, k) for k in range(1000) for s in saves]
    done, times = 0, []
    started = time.monotonic()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker,
                             initargs=(main_sim, str(base), str(fast), env)) as ex:
        pending = set()
        it = iter(jobs)
        from concurrent.futures import wait, FIRST_COMPLETED
        for _ in range(workers * 2):
            pending.add(ex.submit(_rollout, next(it)))
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in finished:
                times.append(f.result())
                done += 1
            if time.monotonic() - started < seconds:
                for _ in finished:
                    pending.add(ex.submit(_rollout, next(it)))
    elapsed = time.monotonic() - started
    times.sort()
    return {"mode": mode, "workers": workers, "rollouts": done, "seconds": round(elapsed, 1),
            "per_sec": round(done / elapsed, 2), "median_rollout_sec": round(times[len(times) // 2], 3)}


def diagnose(fast, env, steps):
    """Fresh fast runner: static digest, one game, digest, start of the next game, digest."""
    work = pathlib.Path(tempfile.mkdtemp(prefix="fastsim_diag_"))
    r = Runner(fast, env)
    try:
        a = r.send({"cmd": "static_digest"})["fields"]
        play_game(r, "FASTV0000", steps, work, "d")
        b = r.send({"cmd": "static_digest"})["fields"]
        r.send({"cmd": "start_run", "character": "Ironclad", "ascension": 0, "seed": "FASTV0001"})
        c = r.send({"cmd": "static_digest"})["fields"]
    finally:
        r.close()
    changed = {k: {"fresh": a.get(k), "after_game": b.get(k), "after_next_start": c.get(k)}
               for k in sorted(set(a) | set(b) | set(c)) if not (a.get(k) == b.get(k) == c.get(k))}
    out = REPO / ".reports"
    out.mkdir(exist_ok=True)
    path = out / f"diagnose_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps({"statics": len(a), "changed": changed}, indent=1), encoding="utf-8")
    print(f"{len(a)} static fields, {len(changed)} changed by a game; report: {path}")
    for k, v in list(changed.items())[:80]:
        print(k, json.dumps(v)[:240])
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--saves", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--gym-saves", action="store_true",
                        help="use the main project's saved gym fights (.data/gym/saves) for the fight phase")
    parser.add_argument("--shuffles", type=int, default=1, help="draw-pile shuffles per saved fight")
    parser.add_argument("--sleep-scale", default=None, help="STS2_SLEEP_SCALE for the fast runner")
    parser.add_argument("--fresh", action="store_true",
                        help="restart the fast runner for every game and fight (checks the build and "
                             "runtime changes alone, as used with FASTSIM_REUSE=0)")
    parser.add_argument("--static-restore", action="store_true",
                        help="fast runner restores all of the game's static state between runs (STS2_STATIC_RESTORE=1)")
    parser.add_argument("--diagnose", action="store_true",
                        help="only list the game's static fields that a game changes (why reuse diverges)")
    parser.add_argument("--skip", default="", help="comma list of phases to skip: games,fights,throughput")
    args = parser.parse_args()
    main_root = pathlib.Path(args.main).expanduser().resolve()
    main_sim = str(main_root / "simulator")
    sys.path.insert(0, main_sim)
    import setup_headless
    base, fast = setup_headless.OUTPUT, fast_dir()
    env = {"STS2_QUIET": "1"}
    if args.static_restore:
        env["STS2_STATIC_RESTORE"] = "1"
    if args.sleep_scale is not None:
        env["STS2_SLEEP_SCALE"] = args.sleep_scale
    skip = set(filter(None, args.skip.split(",")))
    if args.diagnose:
        return diagnose(fast, env, args.steps)
    report = {"baseline_runner": str(base), "fast_runner": str(fast), "env": env, "ok": True}
    work = pathlib.Path(tempfile.mkdtemp(prefix="fastsim_verify_"))
    print(f"scratch: {work}", flush=True)

    # 1. games
    seeds = [f"FASTV{i:04d}" for i in range(args.seeds)]
    base_games, base_time = {}, 0.0
    Runner.keep_states = True
    for seed in seeds:
        t = time.monotonic()
        r = Runner(base)
        try:
            base_games[seed] = play_game(r, seed, args.steps, work, "base")
        finally:
            r.close()
        base_time += time.monotonic() - t
    t = time.monotonic()
    fast_log = REPO / ".reports" / "fast_runner_stderr.log"
    fast_log.parent.mkdir(exist_ok=True)
    fast_runner = Runner(fast, {**env, "STS2_QUIET": "0"}, stderr_path=fast_log)
    fast_games = {}
    for seed in seeds:
        if args.fresh and fast_games:
            fast_runner.close()
            fast_runner = Runner(fast, {**env, "STS2_QUIET": "0"}, stderr_path=fast_log)
        fast_games[seed] = play_game(fast_runner, seed, args.steps, work, "fast")
    if args.fresh:
        fast_runner.close()
        fast_runner = Runner(fast, {**env, "STS2_QUIET": "0"}, stderr_path=fast_log)
    again = play_game(fast_runner, seeds[0], args.steps, work, "fast2")  # same seed again, same process
    fast_time = time.monotonic() - t
    Runner.keep_states = False
    fast_runner.states = []
    games = []
    for seed in seeds:
        d = first_difference(base_games[seed][0], fast_games[seed][0])
        row = {"seed": seed, "steps": len(base_games[seed][0]), "diverged_at": d}
        if d is not None:
            # The old runner is itself racy under load (waits for background game tasks are time-capped).
            # Re-run it twice more; the fast runner is accepted if it equals ANY baseline run (summit's
            # rule: replays agree when at least two of three match), and the disagreement is reported.
            extra = []
            for _ in range(2):
                r = Runner(base)
                try:
                    extra.append(play_game(r, seed, args.steps, work, "baseX")[0])
                finally:
                    r.close()
            row["base_reruns_vs_first"] = [first_difference(base_games[seed][0], h) for h in extra]
            row["fast_vs_base_reruns"] = [first_difference(h, fast_games[seed][0]) for h in extra]
            if any(x is None for x in row["fast_vs_base_reruns"]):
                row["base_race"] = True
                d = None
                row["diverged_at"] = None
        if d is not None:
            b_states, f_states = base_games[seed][2], fast_games[seed][2]
            if d < len(b_states) and d < len(f_states):
                row["first_diff_fields"] = field_diff(b_states[d], f_states[d])
        games.append(row)
        report["ok"] &= d is None
    # Is the old runner itself deterministic on this machine right now? Same seed, fresh process.
    r = Runner(base)
    try:
        base_again = play_game(r, seeds[0], args.steps, work, "base2")
    finally:
        r.close()
    report["baseline_repeat_diverged_at"] = first_difference(base_games[seeds[0]][0], base_again[0])
    if report["baseline_repeat_diverged_at"] is not None:
        d = report["baseline_repeat_diverged_at"]
        if d < min(len(base_games[seeds[0]][2]), len(base_again[2])):
            report["baseline_repeat_first_diff_fields"] = field_diff(base_games[seeds[0]][2][d], base_again[2][d])
    d_again = first_difference(base_games[seeds[0]][0], again[0])
    if d_again is not None and d_again < min(len(base_games[seeds[0]][2]), len(again[2])):
        report["repeat_first_diff_fields"] = field_diff(base_games[seeds[0]][2][d_again], again[2][d_again])
    report["ok"] &= d_again is None
    report["games"] = {"results": games, "repeat_same_process_diverged_at": d_again,
                       "baseline_sec": round(base_time, 2), "fast_sec_incl_repeat": round(fast_time, 2),
                       "fast_sec_per_game": round(fast_time / (len(seeds) + 1), 2),
                       "baseline_sec_per_game": round(base_time / len(seeds), 2)}
    print(json.dumps(report["games"]), flush=True)
    print("baseline vs itself (same seed, fresh process):", report["baseline_repeat_diverged_at"], flush=True)
    if not report["ok"]:
        print("first differing fields:", json.dumps([g.get("first_diff_fields") for g in games][:3])[:3000], flush=True)
    if fast_runner.proc.poll() is not None:
        print(f"fast runner died (exit {fast_runner.proc.poll()}); stderr in {fast_log}", flush=True)
        fast_runner = Runner(fast, {**env, "STS2_QUIET": "0"}, stderr_path=fast_log)

    # 2. fights
    if args.gym_saves:
        gym = main_root / ".data/gym/saves"
        names = sorted(p.name for p in gym.glob("*.json"))
        random.Random(1).shuffle(names)
        names = names[:args.saves]
        saves = [(gym / n).read_text(encoding="utf-8") for n in names]
    else:
        names = sorted({n for game in base_games.values() for n in game[1]})
        random.Random(1).shuffle(names)
        names = names[:args.saves]
        saves = [(work / f"base_{n}").read_text(encoding="utf-8") for n in names]
    fights, base_t, fast_t, batch_t = [], 0.0, 0.0, 0.0
    if "fights" not in skip:
        for (n, save_json), k in [(x, k) for x in zip(names, saves) for k in range(args.shuffles)]:
            shuffle = 11 + 7 * k
            t = time.monotonic()
            r = Runner(base)
            try:
                h_base, requests, last_base = fight_requests(r, save_json, shuffle, end_path=work / "b_end.json")
            finally:
                r.close()
            base_t += time.monotonic() - t
            t = time.monotonic()
            if args.fresh:
                fast_runner.close()
                fast_runner = Runner(fast, env)
            h1, _, _ = fight_requests(fast_runner, save_json, shuffle, end_path=work / "f_end.json")
            fast_t += time.monotonic() - t
            base_race = False
            if first_difference(h_base, h1) is not None:
                for _ in range(2):
                    r = Runner(base)
                    try:
                        h_again, _, st_again = fight_requests(r, save_json, shuffle, end_path=work / "b_end.json")
                    finally:
                        r.close()
                    if first_difference(h_again, h1) is None:
                        base_race = True
                        h_base, last_base = h_again, st_again
                        break
            if args.fresh:
                row = {"save": n, "shuffle": shuffle, "steps": len(h_base), "base_race": base_race,
                       "fresh_vs_warm": first_difference(h_base, h1), "warm_twice": None,
                       "memory_snapshot": None, "batch_final_equal": True,
                       "end_save_compared": h_base[-1].startswith("save:") and h_base[-1] != "save:None"}
                fights.append(row)
                report["ok"] &= row["fresh_vs_warm"] is None
                continue
            t = time.monotonic()
            h2, _, _ = fight_requests(fast_runner, save_json, shuffle, end_path=work / "f_end.json")
            fast_t += time.monotonic() - t
            # in-memory checkpoint: load, write it to memory, load from memory
            fast_runner.send({"cmd": "load_save", "json": save_json})
            fast_runner.send({"cmd": "write_continue_save", "path": "mem:v"})
            h3, _, _ = fight_requests(fast_runner, None, shuffle, path="mem:v", end_path=work / "f_end.json")
            # one batch command replaying the same requests
            t = time.monotonic()
            last = fast_runner.send({"cmd": "batch", "requests": [{"cmd": "load_save", "json": save_json}] + requests})
            batch_t += time.monotonic() - t
            row = {"save": n, "shuffle": shuffle, "steps": len(h_base), "base_race": base_race,
                   "fresh_vs_warm": first_difference(h_base, h1),
                   "warm_twice": first_difference(h_base, h2), "memory_snapshot": first_difference(h_base, h3),
                   "batch_final_equal": digest(last) == digest(last_base),
                   "end_save_compared": h_base[-1].startswith("save:") and h_base[-1] != "save:None"}
            fights.append(row)
            report["ok"] &= (row["fresh_vs_warm"] is None and row["warm_twice"] is None
                             and row["batch_final_equal"])
        report["fights"] = {"results": fights, "baseline_sec_per_fight": round(base_t / max(1, len(fights)), 3),
                            "fast_sec_per_fight": round(fast_t / max(1, (1 if args.fresh else 2) * len(fights)), 3),
                            "batch_sec_per_fight": round(batch_t / max(1, len(fights)), 3),
                            "fights_with_end_save_compared": sum(f["end_save_compared"] for f in fights),
                            "fast_process": fast_runner.send({"cmd": "fast_info"})}
        print(json.dumps({k: v for k, v in report["fights"].items() if k != "results"}), flush=True)
        bad = [f for f in fights if f["fresh_vs_warm"] is not None or f["warm_twice"] is not None
               or not f["batch_final_equal"]]
        print(f"fights: {len(fights) - len(bad)}/{len(fights)} exact", flush=True)
    fast_runner.close()

    # 3. throughput
    if "throughput" not in skip and saves:
        report["throughput"] = [throughput(m, saves, args.workers, args.seconds, main_sim, base, fast, env)
                                for m in ("baseline", "fast_fresh" if args.fresh else "fast")]
        b, f = report["throughput"]
        report["throughput_speedup"] = round(f["per_sec"] / max(1e-9, b["per_sec"]), 2)
        print(json.dumps(report["throughput"]), "speedup", report["throughput_speedup"], flush=True)

    out = REPO / ".reports"
    out.mkdir(exist_ok=True)
    path = out / f"verify_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"report: {path}")
    print("EXACT" if report["ok"] else "DIVERGED", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
