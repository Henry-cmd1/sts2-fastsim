"""Parallel selective rollout search (docs/specs/rollout_search.md) on the fast runner, wired to fightspec.

  python tools/rollout_search.py --main <main repo> --specs docs/data/human_deck_fightspecs.jsonl \
      --template <act-2 gym save> --encounter THE_INSATIABLE_BOSS --shuffles 4 --workers 16 --fights 3 --delta 0.3

For every (spec, shuffle) the fight is played twice with the same eval shuffle: BASE = the planner/agent alone,
SEARCH = the same agent, but at decisions where the top-2 planner scores are closer than --delta the top-3 candidates
are decided by engine rollouts: common random numbers (the same future draw orders for every candidate), successive
halving (K1 -> K2 draws, drop the worst), stop at 2 SE, and the override rule (play the searched best only if it beats
the planner's top by more than 2 SE of the paired difference). Rollout draw seeds are disjoint from eval seeds.
Parallelism: every rollout is one job for the worker pool (warm fast runners, FASTSIM pool hook if set); several
fights run concurrently (--fights threads) so the pool stays full. Reports per-fight loss base vs search, paired
gain, % decisions searched, rollouts and seconds per fight -> .reports/rollout_search.json.
Rollout = replay the fight from its spec (one batch), replay the script so far stepwise (keeps the agent's pile
tracker in step, as pair_labels does), reshuffle the rest of the draw pile with the rollout draw seed, play the
candidate, let the agent finish. Loss = HP lost (+15 on death), same as pair_labels."""
import argparse
import copy
import json
import os
import pathlib
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from math import sqrt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

DEATH_EXTRA = 15.0
ROLLOUT_SEED_BASE = 10_000_000   # disjoint from eval shuffles
_w = {}


def _setup(main, template, champion):
    sys.path.insert(0, str(pathlib.Path(main) / "simulator"))
    import pair_labels as pl
    import train_v6
    import verify
    from fight_search import AFTER_FIGHT
    from gym import shuffled_ids
    net = champion or (str(train_v6.DIRECTORY / "champion_net.json") if (train_v6.DIRECTORY / "champion_net.json").exists() else None)
    if not getattr(pl, "_ab_ready", False):
        pl.init(train_v6.base_policy(), net)
        pl._ab_ready = True
    _w.update(pl=pl, verify=verify, AFTER=AFTER_FIGHT, shuffled=shuffled_ids,
              template=pathlib.Path(template).read_text(encoding="utf-8") if template else None)


def make(overrides, look):
    """Agent for one play. look=True: two-turn lookahead (tools/lookahead.py) is active for this agent."""
    agent = _w["pl"].make_agent(overrides)
    k = int(os.environ.get("ROLLOUT_LOOKAHEAD", "0") or 0)
    if k:
        import lookahead
        lookahead.install(k=k, seed=7)
        lookahead.wrap_decide(agent, enabled=look)
    return agent


def init_worker(main, template, champion):
    _setup(main, template, champion)
    _w["runner"] = _w["verify"].Runner(_w["verify"].fast_dir(), env={"STS2_QUIET": "1"})


def start_fight(runner, spec, order_seed):
    from archive.fightspec import build_requests
    state = runner.send({"cmd": "batch", "requests": build_requests(spec, _w["template"])})
    if state.get("decision") != "combat_play":
        return None
    runner.send({"cmd": "set_draw_order", "cards": _w["shuffled"](state, random.Random(order_seed))})
    return runner.send({"cmd": "get_state"})


def death_extra(e_last, e_start):
    """Loss added on death. Flat DEATH_EXTRA by default; with --graded-weight W (env ROLLOUT_GRADED): W x the
    fraction of enemy HP still alive at death, so a loss that nearly won is cheaper than one that never dented the enemy."""
    w = float(os.environ.get("ROLLOUT_GRADED", "0") or 0)
    if w <= 0 or not e_start:
        return DEATH_EXTRA
    return w * min(1.0, max(0.0, e_last / e_start))


def enemy_hp(state):
    return sum(max(0, e.get("hp", 0)) for e in state.get("enemies") or [])


def extrapolate(e0, hp0, state, turns, start):
    """Loss estimate when a rollout is cut after `turns` enemy turns: HP lost so far plus the HP the rest of the
    fight should cost, extrapolating THIS rollout's own rates (enemy HP removed and HP lost per turn since the
    decision). Death if the projection exceeds the HP left."""
    hp1, e1 = state["player"]["hp"], enemy_hp(state)
    n = max(1, turns)
    dmg_rate = max(3.0, (e0 - e1) / n)
    lose_rate = max(0.0, (hp0 - hp1) / n)
    extra = lose_rate * min(12.0, e1 / dmg_rate)
    if hp1 - extra <= 0:
        return start + DEATH_EXTRA, True
    return (start - hp1) + extra, False


def play(runner, spec, order_seed, agent, rng, script=(), first=None, draw_seed=None, chooser=None, trace_prefix=False,
         snap=None, horizon=None):
    """Core loop shared by rollouts and the evaluated fights. `chooser(state, step) -> request|None` may override
    the agent's decision (search). Returns (loss, died, requests)."""
    state = start_fight(runner, spec, order_seed)
    if state is None:
        return None
    start = state["player"]["hp"]
    hp, requests = start, []
    steps = list(script) + ([first] if first is not None else [])
    skip = 0
    hz_turns, hz_stop = horizon if horizon else (0, False)
    e_start, e_last = enemy_hp(state), enemy_hp(state)
    mark = None          # (enemy hp, player hp) at the decision, for the truncated estimate
    n_end, trunc = 0, None
    if snap is not None and script and first is not None:
        # fast replay: the scripted prefix goes in ONE batch and the agent's pile tracker is restored from the
        # snapshot taken at the decision, instead of stepping and observing every scripted state
        state = runner.send({"cmd": "batch", "requests": list(script)})
        if state.get("type") == "error" or state.get("decision") != "combat_play":
            return None
        hp = state["player"]["hp"]
        mark = (enemy_hp(state), hp)
        if snap[0] is not None:
            agent._pt = copy.deepcopy(snap[0])
        agent._pl = copy.deepcopy(snap[1])
        agent._last_choice = first
        requests = list(script)
        if draw_seed is not None:
            runner.send({"cmd": "set_draw_order", "cards": _w["shuffled"](state, random.Random(draw_seed))})
        requests.append(first)
        state = runner.send(first)
        skip = len(steps)
    for step in range(skip, 500):
        decision = state.get("decision")
        if decision in _w["AFTER"] or state.get("type") == "error":
            break
        if decision == "combat_play":
            hp = state["player"]["hp"]
            e_last = enemy_hp(state)
        if step == len(script) and mark is None and decision == "combat_play":
            mark = (enemy_hp(state), state["player"]["hp"])
        if step < len(steps):
            request = steps[step]
            if draw_seed is not None and first is not None and step == len(script) and decision == "combat_play":
                runner.send({"cmd": "set_draw_order", "cards": _w["shuffled"](state, random.Random(draw_seed))})
            if decision == "combat_play":
                try:
                    agent._pl = agent._observe_piles(state)
                    agent._last_choice = request
                except Exception:
                    pass
        else:
            seen = len(agent.trace) if getattr(agent, "trace", None) is not None else 0
            request = agent.decide(state, rng)
            override = chooser(state, agent, seen, list(requests)) if chooser else None
            if override is not None:
                request = override
                try:
                    agent._last_choice = request
                except Exception:
                    pass
        requests.append(request)
        state = runner.send(request)
        if hz_turns and mark is not None and step >= len(script) and trunc is None:
            if request.get("action") == "end_turn":
                n_end += 1
            if n_end >= hz_turns and state.get("decision") == "combat_play":
                est, est_died = extrapolate(mark[0], mark[1], state, n_end, start)
                trunc = {"loss": est, "died": est_died, "steps": len(requests) - len(script)}
                if hz_stop:
                    return est, est_died, requests, trunc
    if state.get("type") == "error" or state.get("decision") not in _w["AFTER"]:
        return None
    died = state.get("decision") == "game_over" and not state.get("victory")
    return (start if died else start - hp) + (death_extra(e_last, e_start) if died else 0.0), died, requests, {**(trunc or {}), "full_steps": len(requests) - len(script)}


class _Timed:
    """Wraps the runner and the agent of one rollout to split its time: engine vs agent (planner)."""
    def __init__(self, runner, agent):
        self.runner, self.agent, self.t_send, self.t_decide, self.sends, self.decides = runner, agent, 0.0, 0.0, 0, 0
        runner_send, agent_decide = runner.send, agent.decide
        def send(request):
            t = time.perf_counter()
            try:
                return runner_send(request)
            finally:
                self.t_send += time.perf_counter() - t
                self.sends += 1
        def decide(state, rng):
            t = time.perf_counter()
            try:
                return agent_decide(state, rng)
            finally:
                self.t_decide += time.perf_counter() - t
                self.decides += 1
        self.send, self.decide = send, decide


def rollout_job(job):
    spec, order_seed, script, first, draw_seed, overrides, rng_seed, snap, verify_fast, horizon = job
    agent = make(overrides, True)
    runner = _w["runner"]
    prof = os.environ.get("ROLLOUT_PROFILE") == "1"
    t0 = time.perf_counter()
    if prof:
        timed = _Timed(runner, agent)
        agent.decide = timed.decide
        runner = type("R", (), {"send": staticmethod(timed.send)})
    res = play(runner, spec, order_seed, agent, random.Random(rng_seed), script, first, draw_seed, snap=snap,
               horizon=horizon)
    if prof:
        with open(f".reports/rollout_prof_{os.getpid()}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"total": time.perf_counter() - t0, "send": timed.t_send, "decide": timed.t_decide,
                                "sends": timed.sends, "decides": timed.decides, "script": len(script),
                                "fast": snap is not None}) + "\n")
    loss = None if res is None else res[0]
    extra = None if res is None else res[3]
    if verify_fast and snap is not None:      # same rollout the slow way: must give the same loss
        slow = play(_w["runner"], spec, order_seed, make(overrides, True), random.Random(rng_seed),
                    script, first, draw_seed)
        return {"loss": loss, "slow": None if slow is None else slow[0], "x": extra}
    return {"loss": loss, "x": extra}


def card_key(state, request):
    """Identity of a play that ignores WHICH copy of identical cards is played: (action, card content, target)."""
    if request.get("action") != "play_card":
        return (request.get("action"), None, None)
    args = request.get("args") or {}
    hand = {c.get("index"): c for c in state.get("hand") or []}
    card = hand.get(args.get("card_index")) or {}
    content = json.dumps({k: v for k, v in card.items() if k not in ("index", "uid", "instance", "instance_id")},
                         sort_keys=True, default=str)
    return ("play_card", content, args.get("target_index"))


def candidate_id(candidate):
    args = candidate.get("args") or {}
    return f"{candidate.get('action')}:{args.get('card_index')}:{args.get('target_index')}"


def mean_se(xs):
    return (statistics.mean(xs), statistics.stdev(xs) / sqrt(len(xs)) if len(xs) > 1 else 0.0)


class Searcher:
    def __init__(self, pool, spec, order_seed, overrides, delta, k1, k2, stats, max_searched=0):
        self.pool, self.spec, self.order_seed, self.overrides = pool, spec, order_seed, overrides
        self.delta, self.k1, self.k2, self.stats = delta, k1, k2, stats
        self.max_searched = max_searched      # cost cap per fight (0 = none)
        self.snap, self.fast_replay, self.verify_fast, self.dedupe, self.horizon = None, False, False, False, None
        self.override_se = 2.0

    def losses(self, script, candidate, draws):
        jobs = [(self.spec, self.order_seed, script, candidate, ROLLOUT_SEED_BASE + self.order_seed * 100 + d,
                 self.overrides, self.order_seed, self.snap, self.verify_fast and not self.stats.get("verified"),
                 self.horizon) for d in draws]
        self.stats["rollouts"] += len(jobs)
        if self.snap is not None:
            self.stats["fast_rollouts"] = self.stats.get("fast_rollouts", 0) + len(jobs)
        res = list(self.pool.map(rollout_job, jobs))
        for o in res:
            if "slow" in o:                              # verification rollout: fast vs slow replay
                self.stats["verified"] = self.stats.get("verified", 0) + 1
                self.stats["verify_mismatch"] = self.stats.get("verify_mismatch", 0) + (o["loss"] != o["slow"])
            x = o.get("x") or {}
            if self.horizon and "loss" in x and o["loss"] is not None:       # truncated estimate vs full outcome
                hz = self.stats.setdefault("hz", [])
                hz.append((candidate_id(candidate), x["loss"], o["loss"], x.get("steps"), x.get("full_steps"), self.stats["searched"]))
        return [o["loss"] for o in res]

    def choose(self, state, agent, seen, script):
        trace = getattr(agent, "trace", None)
        if state.get("decision") != "combat_play" or trace is None or len(trace) <= seen:
            return None
        r = trace[-1]
        idx = [i for i, o in enumerate(r["options"]) if o["action"] in ("play_card", "end_turn") and r["scores"][i] is not None]
        idx.sort(key=lambda i: -r["scores"][i])
        if len(idx) < 2:
            return None
        self.stats["decisions"] += 1
        if r["scores"][idx[0]] - r["scores"][idx[1]] >= self.delta:
            return None
        if self.max_searched and self.stats["searched"] >= self.max_searched:
            return None
        self.stats["searched"] += 1
        self.snap = None
        if self.fast_replay:
            try:   # _pt only exists when the agent tracks piles; absent -> nothing to restore (None)
                self.snap = (copy.deepcopy(getattr(agent, "_pt", None)), copy.deepcopy(getattr(agent, "_pl", None)))
            except Exception as error:
                self.snap = None
                self.stats["snap_errors"] = self.stats.get("snap_errors", 0) + 1
                self.stats["snap_error"] = repr(error)[:120]
        if self.dedupe:       # top-3 DISTINCT plays: identical card copies (Strike x5) are one candidate
            seen, cands = set(), []
            for i in idx:
                key = card_key(state, r["options"][i])
                if key in seen:
                    self.stats["dedup_skipped"] = self.stats.get("dedup_skipped", 0) + 1
                    continue
                seen.add(key)
                cands.append(i)
                if len(cands) == 3:
                    break
            if len(cands) < 2:      # everything equivalent: nothing to decide
                self.stats["searched"] -= 1
                return None
        else:
            cands = idx[:3]
        acts = [r["options"][i] for i in cands]
        data = {i: [] for i in range(len(cands))}
        alive = list(range(len(cands)))
        for draws in (range(0, self.k1), range(self.k1, self.k1 + self.k2)):
            for ci in alive:
                vals = self.losses(script, acts[ci], draws)
                if any(v is None for v in vals):
                    return None
                data[ci] += vals
            if len(alive) > 1 and draws.start == 0:
                means = {ci: statistics.mean(data[ci]) for ci in alive}
                alive.remove(max(alive, key=lambda ci: means[ci]))     # drop the worst (highest loss)
            best = min(alive, key=lambda ci: statistics.mean(data[ci]))
            if len(alive) > 1:
                other = [ci for ci in alive if ci != best][0]
                diff = [x - y for x, y in zip(data[other], data[best])]
                m, se = mean_se(diff)
                if m > 2 * se:      # leader clear: stop early
                    break
        override = False
        m = se = 0.0
        if best != 0 and data[0]:
            diff = [x - y for x, y in zip(data[0], data[best])]     # CRN: same draws; planner top minus searched best (>0: best is better)
            m, se = mean_se(diff)
            override = m > self.override_se * se
        # per-decision record for threshold calibration: planner gap, candidates, paired gain and its SE
        rec = {"gap": r["scores"][idx[0]] - r["scores"][idx[1]], "turn_t": len(script), "n_cands": len(cands),
               "cands": [candidate_id(a) for a in acts], "best": best, "override": override,
               "paired_gain": m, "paired_se": se,
               "means": {str(ci): statistics.mean(v) for ci, v in data.items() if v},
               "n_rollouts": {str(ci): len(v) for ci, v in data.items()}}
        self.stats.setdefault("dlog", []).append(rec)
        if override:
            self.stats["overrides"] += 1
            return acts[best]
        return None


def decision_gaps(agent):
    """Top1-top2 planner score gaps of the combat decisions the agent recorded in agent.trace."""
    gaps = []
    for r in getattr(agent, "trace", None) or []:
        sc = [r["scores"][i] for i, o in enumerate(r["options"])
              if o["action"] in ("play_card", "end_turn") and r["scores"][i] is not None]
        if len(sc) >= 2:
            sc.sort(reverse=True)
            gaps.append(sc[0] - sc[1])
    return gaps


def base_job(args):
    """Phase 1: play the fight with the agent alone (no search); returns (row base data, gaps)."""
    spec, order_seed, main, template, champion = args
    _setup(main, template, champion) if "pl" not in _w else None
    runner = _w["verify"].Runner(_w["verify"].fast_dir(), env={"STS2_QUIET": "1"})
    try:
        agent = make({}, False)
        agent.trace = []
        res = play(runner, spec, order_seed, agent, random.Random(order_seed))
        return res, decision_gaps(agent)
    finally:
        runner.close()


def quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(q * len(xs))))] if xs else 0.0


def fight_job(args):
    pool, spec, order_seed, a, main, template, champion = args
    t0 = time.perf_counter()
    _setup(main, template, champion) if "pl" not in _w else None
    runner = _w["verify"].Runner(_w["verify"].fast_dir(), env={"STS2_QUIET": "1"})
    try:
        agent = make({}, False)
        agent.trace = []
        base = args_base if (args_base := a.__dict__.get("_base", {}).get((spec["seed"], order_seed))) else \
            play(runner, spec, order_seed, agent, random.Random(order_seed))
        if base is None:
            return {"seed": spec["seed"], "encounter": spec["encounter"], "built": False}
        stats = {"decisions": 0, "searched": 0, "overrides": 0, "rollouts": 0}
        s = Searcher(pool, spec, order_seed, {}, a.delta, a.k1, a.k2, stats, a.max_searched)
        s.fast_replay, s.verify_fast, s.dedupe = a.fast_replay, a.verify_replay, a.dedupe
        s.horizon = (a.horizon, a.horizon_stop) if a.horizon else None
        s.override_se = a.override_se
        agent2 = make({}, True)
        agent2.trace = []
        res = play(runner, spec, order_seed, agent2, random.Random(order_seed), chooser=None if a.no_search else s.choose)
        return {"seed": spec["seed"], "encounter": spec["encounter"], "shuffle": order_seed, "built": True,
                "base_loss": base[0], "search_loss": None if res is None else res[0],
                "base_died": base[1], "search_died": None if res is None else res[1],
                **stats, "seconds": time.perf_counter() - t0}
    finally:
        runner.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--template")
    ap.add_argument("--champion")
    ap.add_argument("--encounter", help="only specs for this encounter id")
    ap.add_argument("--shuffles", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fights", type=int, default=2, help="fights played concurrently")
    ap.add_argument("--delta", type=float, default=0.3, help="trigger: top1-top2 planner gap below this")
    ap.add_argument("--target-rate", type=float, default=0.0,
                    help="if >0, calibrate delta so this fraction of decisions is searched (quantile of the gaps "
                         "seen when the agent plays the same fights alone; phase 1 reuses those base runs)")
    ap.add_argument("--max-searched", type=int, default=0, help="cap on searched decisions per fight (cost control)")
    ap.add_argument("--k1", type=int, default=4)
    ap.add_argument("--k2", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="max specs")
    ap.add_argument("--fast-replay", action="store_true",
                    help="replay the scripted prefix in one batch + restore the agent's pile tracker from a snapshot")
    ap.add_argument("--verify-replay", action="store_true",
                    help="with --fast-replay: run the first rollout of each searched decision both ways and count "
                         "loss mismatches (must be 0) -> stats verified / verify_mismatch")
    ap.add_argument("--dedupe", action="store_true",
                    help="candidates = top-3 distinct plays (copies of an identical card count once): fewer wasted rollouts")
    ap.add_argument("--horizon", type=int, default=0,
                    help="estimate each rollout after this many enemy turns (extrapolating its own rates); with "
                         "--horizon-stop the rollout ends there (cheap), else it plays on and the estimate is only "
                         "compared with the full loss (rank agreement report in the summary)")
    ap.add_argument("--horizon-stop", action="store_true")
    ap.add_argument("--graded-weight", type=float, default=0.0,
                    help="graded death loss: this x (enemy HP fraction left at death) instead of the flat +15 "
                         "(the training PC graded-value variant used 60; with --k2 12 --override-se 1.0)")
    ap.add_argument("--override-se", type=float, default=2.0,
                    help="play the searched best when its paired gain over the planner's top exceeds this many SE")
    ap.add_argument("--lookahead", type=int, default=0, metavar="K",
                    help="bench-only: two-turn lookahead with K sampled next hands (tools/lookahead.py) for the SEARCH arm "
                         "(and its rollouts); the BASE arm stays one-ply")
    ap.add_argument("--no-search", action="store_true",
                    help="with --lookahead: the SEARCH arm is the lookahead agent alone (no rollouts): one-ply vs two-turn")
    ap.add_argument("--profile", action="store_true", help="split rollout time into engine / agent (planner) / other")
    a = ap.parse_args()
    os.environ["ROLLOUT_GRADED"] = str(a.graded_weight)      # workers inherit it
    os.environ["ROLLOUT_LOOKAHEAD"] = str(a.lookahead)
    if a.profile:
        os.environ["ROLLOUT_PROFILE"] = "1"
        pathlib.Path(".reports").mkdir(exist_ok=True)
    specs = [json.loads(l) for l in pathlib.Path(a.specs).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.encounter:
        specs = [s for s in specs if s["encounter"] == a.encounter]
    if a.limit:
        specs = specs[:a.limit]
    _setup(a.main, a.template, a.champion)
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=init_worker, initargs=(a.main, a.template, a.champion)) as pool, \
            ThreadPoolExecutor(a.fights) as fights:
        a._base = {}
        if a.target_rate > 0:
            with ThreadPoolExecutor(a.fights) as ex:
                phase1 = list(ex.map(base_job, [(s, 1000 + k, a.main, a.template, a.champion)
                                                 for s in specs for k in range(a.shuffles)]))
            gaps = [g for _, gs in phase1 for g in gs]
            a.delta = quantile(gaps, a.target_rate)
            keys = [(s["seed"], 1000 + k) for s in specs for k in range(a.shuffles)]
            a._base = {k: res for k, (res, _) in zip(keys, phase1) if res is not None}
            print(f"calibrated delta={a.delta:.4f} for target rate {a.target_rate} from {len(gaps)} decisions")
        jobs = [(pool, s, 1000 + k, a, a.main, a.template, a.champion) for s in specs for k in range(a.shuffles)]
        for r in fights.map(fight_job, jobs):
            rows.append(r)
            print({k: r.get(k) for k in ("encounter", "base_loss", "search_loss", "searched", "overrides", "rollouts", "seconds")})
    done = [r for r in rows if r.get("built") and r.get("search_loss") is not None]
    gain = [r["base_loss"] - r["search_loss"] for r in done]
    summary = {"fights": len(done), "mean_base_loss": statistics.mean(r["base_loss"] for r in done) if done else None,
               "mean_search_loss": statistics.mean(r["search_loss"] for r in done) if done else None,
               "mean_gain": statistics.mean(gain) if gain else None,
               "gain_se": statistics.stdev(gain) / sqrt(len(gain)) if len(gain) > 1 else None,
               "deaths_base": sum(bool(r["base_died"]) for r in done), "deaths_search": sum(bool(r["search_died"]) for r in done),
               "pct_decisions_searched": 100 * sum(r["searched"] for r in done) / max(1, sum(r["decisions"] for r in done)),
               "verified": sum(r.get("verified", 0) for r in done), "verify_mismatch": sum(r.get("verify_mismatch", 0) for r in done),
               "fast_rollouts": sum(r.get("fast_rollouts", 0) for r in done), "snap_errors": sum(r.get("snap_errors", 0) for r in done),
               "dedup_skipped": sum(r.get("dedup_skipped", 0) for r in done),
               "overrides": sum(r["overrides"] for r in done), "rollouts": sum(r["rollouts"] for r in done),
               "mean_seconds_per_fight": statistics.mean(r["seconds"] for r in done) if done else None,
               "args": {k: v for k, v in vars(a).items() if k not in ("main", "template", "champion", "_base")}}
    pathlib.Path(".reports").mkdir(exist_ok=True)
    pathlib.Path(".reports/rollout_search.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    dlog = [d for r in done for d in r.get("dlog", [])]
    if dlog:
        gaps = sorted(d["gap"] for d in dlog)
        bins = {}
        for d in dlog:
            b = "<%.2f" % min(1.0, (int(d["gap"] / 0.1) + 1) * 0.1) if d["gap"] < 1.0 else ">=1.0"
            e = bins.setdefault(b, {"n": 0, "overrides": 0, "gain_sum": 0.0})
            e["n"] += 1
            e["overrides"] += d["override"]
            e["gain_sum"] += max(0.0, d["paired_gain"])
        summary["gap_table"] = {b: {"n": e["n"], "override_rate": e["overrides"] / e["n"],
                                    "mean_gain_if_best_differs": e["gain_sum"] / e["n"]} for b, e in sorted(bins.items())}
        summary["searched_gap_quantiles"] = {q: gaps[min(len(gaps) - 1, int(q * len(gaps)))] for q in (0.1, 0.5, 0.9)}
    hz = [h for r in done for h in r.get("hz", [])]
    if hz:
        est, full = [h[1] for h in hz], [h[2] for h in hz]
        mx, my = statistics.mean(est), statistics.mean(full)
        sx, sy = statistics.pstdev(est), statistics.pstdev(full)
        corr = (sum((x - mx) * (y - my) for x, y in zip(est, full)) / len(hz) / (sx * sy)) if sx and sy else None
        steps = [(h[3], h[4]) for h in hz if h[3] and h[4]]
        agree = pairs = same_best = decs = 0
        for r in done:
            by_dec = {}
            for cid, e, f, _, _, d in r.get("hz", []):
                by_dec.setdefault(d, {}).setdefault(cid, []).append((e, f))
            for cands in by_dec.values():
                means = {c: (statistics.mean(e for e, _ in v), statistics.mean(f for _, f in v)) for c, v in cands.items()}
                if len(means) < 2:
                    continue
                decs += 1
                same_best += min(means, key=lambda c: means[c][0]) == min(means, key=lambda c: means[c][1])
                ks = list(means)
                for i in range(len(ks)):
                    for j in range(i + 1, len(ks)):
                        pairs += 1
                        agree += (means[ks[i]][0] - means[ks[j]][0]) * (means[ks[i]][1] - means[ks[j]][1]) > 0
        summary["horizon"] = {"decisions": decs, "best_candidate_agrees": same_best / decs if decs else None,
                              "pairwise_sign_agreement": agree / pairs if pairs else None, "rollouts": len(hz), "corr_est_vs_full": corr, "bias": mx - my,
                              "mae": statistics.mean(abs(x - y) for x, y in zip(est, full)),
                              "mean_steps_to_horizon": statistics.mean(a for a, _ in steps) if steps else None,
                              "mean_steps_full": statistics.mean(b for _, b in steps) if steps else None}
    prof_files = list(pathlib.Path(".reports").glob("rollout_prof_*.jsonl"))
    if prof_files:
        rows_p = [json.loads(l) for f in prof_files for l in f.read_text(encoding="utf-8").splitlines() if l]
        tot = sum(r["total"] for r in rows_p) or 1.0
        summary["profile"] = {"rollouts": len(rows_p), "mean_rollout_s": tot / len(rows_p),
                              "engine_send_share": sum(r["send"] for r in rows_p) / tot,
                              "agent_decide_share": sum(r["decide"] for r in rows_p) / tot,
                              "other_share": 1 - (sum(r["send"] for r in rows_p) + sum(r["decide"] for r in rows_p)) / tot,
                              "mean_ms_per_send": 1000 * sum(r["send"] for r in rows_p) / max(1, sum(r["sends"] for r in rows_p)),
                              "mean_ms_per_decide": 1000 * sum(r["decide"] for r in rows_p) / max(1, sum(r["decides"] for r in rows_p)),
                              "mean_sends": sum(r["sends"] for r in rows_p) / len(rows_p),
                              "mean_script_len": sum(r["script"] for r in rows_p) / len(rows_p)}
        for f in prof_files:
            f.unlink()
        pathlib.Path(".reports/rollout_search.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
