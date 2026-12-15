"""Knowledge Demon act-2 boss fights: is each fight played to a real outcome, and how long do the
requests take? Plays every gym save whose act-2 boss is the Knowledge Demon (floor 16 of act 2) with
the verify heuristic, in the fast runner and/or the old runner.

    python tools/kd_scan.py --main <main checkout> [--runners fast,old] [--limit 60] [--env STS2_KD_FIX=1]
"""
import argparse
import json
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from verify import Runner, fast_dir, fight_requests  # noqa: E402


class Timed:
    """Wall and runner-process CPU seconds per request (CPU is what the runner itself spent; under a
    fully loaded machine the wall time also holds the time the process waited for a core)."""

    def __init__(self, runner):
        import psutil
        self.runner, self.rows, self.cpu = runner, [], []
        self.proc = psutil.Process(runner.proc.pid)

    def _cpu(self):
        c = self.proc.cpu_times()
        return c.user + c.system

    def send(self, request):
        t, c = time.monotonic(), self._cpu()
        state = self.runner.send(request)
        self.rows.append((request, state, time.monotonic() - t))
        self.cpu.append(self._cpu() - c)
        return state


def q(values, p):
    values = sorted(values)
    return round(values[min(len(values) - 1, int(p * len(values)))], 3) if values else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--runners", default="fast,old")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--env", default="")
    ap.add_argument("--shuffle", type=int, default=0)
    args = ap.parse_args()
    root = pathlib.Path(args.main).resolve()
    sys.path.insert(0, str(root / "simulator"))
    import setup_headless
    env = {"STS2_QUIET": "1"}
    for kv in filter(None, args.env.split(",")):
        k, v = kv.split("=", 1)
        env[k] = v
    saves = []
    for p in sorted((root / ".data/gym/saves").glob("*_2_16.json")):
        ids = re.findall(r'"boss_id": *"([^"]*)"', p.read_text(encoding="utf-8"))
        if len(ids) > 1 and ids[1] == "ENCOUNTER.KNOWLEDGE_DEMON_BOSS":
            saves.append(p)
    saves = saves[:args.limit]
    out = {"env": env, "saves": len(saves), "runners": {}}
    for name in args.runners.split(","):
        folder = fast_dir() if name == "fast" else setup_headless.OUTPUT
        # the old runner cannot load a second save in one process ("A card selector is already active")
        fresh = name != "fast"
        r = None if fresh else Runner(folder, env)
        rows = []
        t0 = time.monotonic()
        try:
            for p in saves:
                if fresh:
                    if r is not None:
                        r.close()
                    r = Runner(folder, env)
                rec = Timed(r)
                t = time.monotonic()
                _, req, st = fight_requests(rec, p.read_text(encoding="utf-8"), args.shuffle)
                combat = [s for _, s, _ in rec.rows if s.get("decision") == "combat_play"]
                last = combat[-1] if combat else {}
                enemies = last.get("enemies") or []
                boss_hp = max((e.get("hp") or 0 for e in enemies), default=None)
                outcome = ("victory" if st.get("decision") != "game_over" and st.get("type") != "error" else
                           "error" if st.get("type") == "error" else
                           "win" if st.get("victory") else "death")
                rows.append({"save": p.name, "sec": round(time.monotonic() - t, 3), "outcome": outcome,
                             "end": st.get("decision"), "rounds": sum(1 for x in req if x.get("action") == "end_turn"),
                             "kd_prompts": sum(1 for _, s, _ in rec.rows if s.get("decision") == "card_select"),
                             "hp_before_last_turn": (last.get("player") or {}).get("hp"), "boss_hp_last": boss_hp,
                             "max_request_sec": round(max(d for _, _, d in rec.rows), 3),
                             "cpu_sec": round(sum(rec.cpu), 3), "max_request_cpu_sec": round(max(rec.cpu), 3),
                             "slow_requests": sum(1 for _, _, d in rec.rows if d > 2),
                             "slowest": [[round(d, 2), q.get("action") or q.get("cmd"), s.get("decision"),
                                          (s.get("player") or {}).get("hp")]
                                         for q, s, d in sorted(rec.rows, key=lambda x: -x[2])[:3] if d > 1],
                             "errors": [s.get("message", "")[:160] for _, s, _ in rec.rows if s.get("type") == "error"][:2]})
                print(name, json.dumps(rows[-1]), flush=True)
        finally:
            if r is not None:
                r.close()
        secs = [x["sec"] for x in rows]
        req_max = [x["max_request_sec"] for x in rows]
        cpu = [x["cpu_sec"] for x in rows]
        cpu_max = [x["max_request_cpu_sec"] for x in rows]
        counts = {}
        for x in rows:
            counts[x["outcome"]] = counts.get(x["outcome"], 0) + 1
        false_loss = sum(1 for x in rows if x["outcome"] == "death" and x["rounds"] <= 1 and x["max_request_sec"] > 5)
        out["runners"][name] = {"outcomes": counts, "suspected_false_losses": false_loss,
                                "fight_sec": {"p50": q(secs, .5), "p90": q(secs, .9), "p99": q(secs, .99), "max": max(secs, default=None),
                                              "total": round(sum(secs), 1)},
                                "max_request_sec": {"p50": q(req_max, .5), "p99": q(req_max, .99), "max": max(req_max, default=None)},
                                "fight_cpu_sec": {"p50": q(cpu, .5), "p90": q(cpu, .9), "p99": q(cpu, .99), "max": max(cpu, default=None)},
                                "max_request_cpu_sec": {"p50": q(cpu_max, .5), "p99": q(cpu_max, .99), "max": max(cpu_max, default=None)},
                                "rounds_mean": round(sum(x["rounds"] for x in rows) / max(1, len(rows)), 2),
                                "kd_prompts_total": sum(x["kd_prompts"] for x in rows),
                                "wall_sec": round(time.monotonic() - t0, 1), "fights": rows}
        print(name, json.dumps({k: v for k, v in out["runners"][name].items() if k != "fights"}), flush=True)
    if {"fast", "old"} <= set(out["runners"]):
        a = {x["save"]: x for x in out["runners"]["old"]["fights"]}
        b = {x["save"]: x for x in out["runners"]["fast"]["fights"]}
        same = [s for s in a if s in b and all(a[s][k] == b[s][k] for k in ("outcome", "rounds", "hp_before_last_turn", "boss_hp_last"))]
        out["old_vs_fast_same_outcome_rounds_hp"] = f"{len(same)}/{len(a)}"
        print("old vs fast same outcome/rounds/hp:", out["old_vs_fast_same_outcome_rounds_hp"])
    rep = pathlib.Path(__file__).resolve().parents[1] / ".reports"
    rep.mkdir(exist_ok=True)
    path = rep / f"kd_scan_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("report:", path)


if __name__ == "__main__":
    main()
