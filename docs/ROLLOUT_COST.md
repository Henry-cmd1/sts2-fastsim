---
status: estimate (Dec 15), to be replaced by the r13 rollout_bench numbers
---
# Making selective rollout search cheap (docs/specs/rollout_search.md, main repo)

Cost model per rollout = clone (room-start load ~6 ms + replay of the prefix, ~2-5 ms per action warm, batched into one call) + steps of the fight to the end x (engine step ~2-5 ms + planner `rank_turn` 1-6 ms). A fight is ~40-80 actions, so a rollout from mid-fight is roughly 0.1-0.4 s of CPU. The spec's schedule (4x3, then 8x2, up to 16) is ~30-50 rollouts per searched decision: ~3-20 s CPU per decision, ~25% of ~30 decisions searched => 25-150 s CPU per fight on one core. Too slow for 512-seed gates unless it is cut by 5-10x and spread over all cores.

## Levers, biggest first
1. **Parallelise by rollout, not by fight.** Rollouts of one decision are independent: farm them to the warm pool (20 workers, each a reused runner; the clone replay prefix is sent in one `batch` call). Wall time per decision ~ cost / workers. Needs the prefix + common-random-number seeds as the job (shuffle seed via `set_draw_order`), nothing else.
2. **Common random numbers (already in spec) + paired difference.** Compare candidates on the same resamples and test the *paired* difference: SE of the difference is much smaller than of each mean, so the stop rule at 2 SE triggers earlier. Typically halves K.
3. **Early stopping inside a rollout:** end the rollout when the fight outcome is decided in a way the planner's own bound already proves (all enemies dead, player dead) -- already natural -- and when HP-lost cannot change the ranking (player at full block with lethal on board). Also cap rollouts at a time budget per decision.
4. **Candidate dedupe by transposition:** many top-3 candidates reach the same state (card orders that commute): `FightClone` already merges identical response states; a hit costs 0. Check the hit rate on real fights (stats["transpositions"]).
5. **Turn-boundary clones.** Clone at the start of a turn (cheap prefix: the turns so far) and enumerate the turn's candidate *lines* from there, instead of one clone per mid-turn action: the replay prefix per candidate is then the same, and sibling rollouts share all steps of the common prefix through the cache.
6. **Truncated rollouts with a learned value (v12):** stop after 1-2 turns and score with the value head; 3-5x fewer steps. Not before v12 (needs a calibrated value; winner's curse risk).
7. **Cheaper finisher:** the planner is ~40% of a rollout step; a greedy 1-ply finisher (or the student policy batched on GPU) is 3-5x cheaper per step but biases the estimate (the spec's own risk note). Only after measuring regret difference on the round-2 labels.

## Targets
After 1+2+4+5 on 20 workers: ~1-3 s wall per searched decision, ~10-30 s wall per fight; gates then scale with cores (1 bench of 700 fights ~ 2-6 core-hours/20 workers). Measure first: `tools/rollout_bench.py` (ms per rollout / decision / fight, exactness check), then add the parallel driver if the spec passes its 0.3 HP oracle test at K=16.
