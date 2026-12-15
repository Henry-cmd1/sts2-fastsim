# What was verified, and how

All numbers come from a Windows laptop (i7-13650HX, 32 GB, RTX 4060) with a training job using the CPU at about 100%, so wall
times are inflated and noisy; CPU time per fight is about 0.1 s. A second machine (Apple silicon MacBook) was used for the
cross-platform gate. One Steam build of the game; the runner source is sts2-cli-update patched by the main project's setup.

## Checks, in the order they were built

1. **Whole games**, same seeds: original runner (one fresh process per game) vs one fast process for many games, comparing a SHA1
   digest of every response (`tools/verify.py`, `tools/game_ab.py`).
2. **Saved fights**: 200 fights saved at the start of elite/boss rooms, replayed with the same actions and the same draw-order shuffle
   in: a fresh fast process, a warm process (twice in a row), after a memory checkpoint, and as one `batch` request. Compared at every
   step, including the end-of-fight whole-run save (RNG counters, relics, gold, deck, progress). 200/200 self-consistent.
3. **A-vs-A benchmark**: 128 fights x 4 shuffles through the project's bench policy with the original runner and the fast runner:
   405/405 valid pairs identical (HP lost 19.326 vs 19.326, deaths 63 vs 63, paired SD 0).
4. **Whole-game statistical gate** (64 seeds, champion policy): valid games 60/64 vs 62/64; mean score 2.251 vs 2.259; paired difference
   +0.031, SD 0.597, t 0.40; 15x faster wall time. Games diverge early because of the event race described below, so this is a
   statistical check.
5. **Cross-platform gate**: 50 recorded fights replayed on the second machine: 49/50 identical at every step; the one miss was a
   recording from before a stall fix and was re-recorded. A fight that differs only where a wait times out should be rerun before it
   counts as a miss (waits are wall-clock bounded).

## Bugs found on the way (useful if you build your own fast runner)

* Static state leaks between runs in one process: `Rng.Chaotic` counter, `CardSelectCmd` selector stacks (`Stack<T>`, which generic
  collection snapshots miss), combat singletons (`CombatManager`, `NetCombatCardDb`, ...) and profile progress (`SaveManager`:
  discovered relics/potions). All are restored from a snapshot taken at start-up.
* Timing races: the stock runner polls with capped waits. After a card-selection answer in an event, a cold process replies before the
  effect has run while a warm one replies after it. sts2-fastsim waits for the effect (`STS2_SETTLE_SEL`, default on). The old
  reply (a stale event page needing an extra click) is the only systematic difference from the stock runner.
* A boss (Knowledge Demon) asks for a card selection during the enemy turn; the stock end-turn wait did not check for it, timed out after
  about 11 s and forced a false game over. Fixed upstream in the main project; the fast runner follows it.
* `load_save` does not restore the Unknown-room outcome odds or the map RNG, so a map checkpoint can resume into a different room.

## What is not verified

Linux, other game builds, multi-hour memory growth beyond 1000 resets (about 150 MB working set, flat), the GPU inference server on a
real training loop, and the archive's resume exactness (blocked by the `load_save` issue above).
