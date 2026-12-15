---
status: sizing plan (Dec 15); numbers marked TBD come from tools/gym_throughput.py on the the training PC
---
# Fight gym throughput for a learned fight net (PPO at elites and bosses)

**Environment.** One warm fast runner per worker. Reset = `load_save` of an elite/boss gym save + walk to the first `combat_play` + `set_draw_order` with a fresh seed (~10-25 ms warm). Step = one `action` request (1.5-1.9 ms engine, ~2-5 ms with JSON in Python). Full-fight resets work because a fight start is a loadable save; mid-fight cloning is not available (CLONING.md), so PPO uses plain episodes, not tree branching.

**Measure** (the training PC, quiet window preferred): `FASTSIM=1 python tools/gym_throughput.py --main <main> --workers 16 --seconds 120 --policy random` (pure environment speed), then `--policy planner` (adds the agent's Python cost). Output: fights/hour, steps/s, steps per fight, ms per reset, reset share, mean candidates per decision.

**Back-of-envelope (to be replaced):** a boss fight is ~60-100 decisions. At ~4 ms per step plus reset ~20 ms, one worker does ~2-3 fights/s unloaded, i.e. ~8k fights/hour/worker; 16 workers ~100k fights/hour, ~7M decisions/hour. Under CPU sharing with training this falls 5-10x, so plan on a quiet window or fewer label workers.

**Policy inference sizing (4060, from the r16 student numbers: forward fp16 3.6k rows/s at batch 64, 16.8k at 256, 18.7k at 1024).** A learned fight net scores each legal action: rows per decision = legal actions (mean ~8-15, up to 48). Alternative: one forward per decision with a pointer head over candidates inside the net (1 row = the state, the action scoring done in-net): then rows/s = decisions/s. With 16 workers at ~250 decisions/s each unloaded = 4k decisions/s: row-per-state design needs ~4k rows/s = one 4060 at batch 64-256 with margin (3.6-16.8k); row-per-candidate design needs ~40k rows/s = does not fit. **Design rule: the fight net must score all candidates in one row (pointer/attention head), not one row per candidate.** With the planner finishing fights the Python agent is the bottleneck (30 ms under load), not the GPU.

**Server settings for PPO collection:** `max_batch_rows` 256, `max_wait_ms` 2-5, fp16 (`FASTSIM_INFER_HALF=1`), clients send one decision per request (8 rows only if a worker steps 8 envs: do that, 8 envs per worker process interleaved, so a worker never idles waiting on the GPU). A worker with 8 interleaved envs and 2 workers per core hides a ~7 ms server latency (measured 6.4-7.5 ms at 48 clients).

**What limits PPO then:** not the env, not the GPU, but sample efficiency; 7M decisions/hour is ~170M/day, in line with the the training PC's ~110M decisions/day for whole games (PLAN.md) but concentrated on the fights that matter.
