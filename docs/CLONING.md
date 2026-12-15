---
status: design draft 1 (Dec 15), nothing built beyond the mem: checkpoints already in FastExt
---
# Fight-state cloning for search (v12)

Search at elites and bosses (planning's v12) needs: from a fight state S, try action a, look at the result, go back to S, try b. That is "clone S" + "step" many times.

## Options, cheapest first
1. **mem: checkpoint (exists).** `write_continue_save mem:<name>` stores the serialized run in `FastExt.Snapshots`; `load_save mem:<name>` restores it into the *same warm process* (state reset + static restore). Measured on the the training PC (r6/r9): a reload plus a fight is about 0.1-0.25 s of CPU including JIT-warm play, so the reload alone is on the order of 15 ms (archive resume load 2.4 s fresh -> 0.015 s warm). That is ~60 clones/s/worker; with 20 workers ~1,000 clones/s. Limits: saves exist at rest points the game allows (continue saves are written at room boundaries, and gym saves resume at fight start), so a mid-turn state is not saveable this way. Needs verification: can a save be written mid-combat?
2. **Replay from the fight-start checkpoint.** Clone = load fight start + replay the action prefix (plus set_draw_order for shuffles). Always exact because the engine is deterministic given RNG; cost grows with prefix length (a turn is 3-8 actions, ~2-5 ms each warm). Fine for depth <= 2 turns. This is the safe default and needs no new runner code: `archive.Game.open_game(seed, prefix)` already does it with `via_reload` edges.
3. **Transposition cache.** Key = state hash (`state` digest from the batch command) -> memoised child states and outcomes (`Archive.memo`). Many action orders reach the same state; cache hits cost 0.
4. **In-process object clone (reflection deep copy of RunState/CombatState).** Fastest (microseconds) but risky: the game graph has event subscriptions, async tasks and static caches (we found 5 classes of leaks just resetting between runs). Not recommended unless 1-3 are too slow. If tried: clone only `CombatState` + player/enemy models, test by state equality after 10 random plays vs replay.
5. **OS-level fork/CRIU.** .NET is not fork-safe; CRIU needs Linux root. Skip.

## Plan
- Step 1 (the training PC, ~1 h): measure mid-combat `write_continue_save mem:` — does the engine allow it, and does load reproduce the same state hash and the same next-turn results (use `tools/reload_diff.py` on a combat save)? If yes, option 1 is the clone primitive. **Done (r12), see "Step 1 results": no for option 1 mid-turn; option 2 from a room-start `mem:` checkpoint is exact.**
- Step 2: `archive/clone.py`: `FightClone(runner, state_key)` with `fork()`, `step(action)`, `restore()`, backed by 1, falling back to 2, using 3 for dedupe. API returns state hashes and the minimal feature dict.
- Step 3: benchmark clones/s per worker, with and without the GPU inference server (batched leaf evaluation).
- Exactness gate: 200 saved fights, random play, `fork -> step -> restore -> step` equals straight-line play at every step.

## Step 1 results (the training PC, Dec 15, r12; tools/clone_test.py, report docs/reports/rog_20261214/r12_clone_test.json)
Setup: 20 gym fights; load, walk into combat, set the draw order, play up to 2 actions (mid-turn,
round 1), then `write_continue_save mem:x`. 20 random action sequences (verify heuristic, 30 steps), each
played twice after reloads. The machine was at 100% CPU from training, so wall times are inflated;
CPU times are the runner process's own (Windows CPU clock ticks are 15.6 ms).

- **Mid-combat save is accepted** (20/20, ~70-80 KB, saving does not change the live state) **but it is
  not a mid-turn clone.** `load_save mem:x` lands on the map before the fight's room (decision
  map_select), 20/20; never the mid-turn state. 15/20 equal the room-start state exactly; 5/20 are a
  hybrid: room start plus values from inside the fight (HP in 2: e.g. Blood Vial's +2 already counted,
  so re-entering heals twice; relic counters in 3; deck in 1). So option 1 cannot be used mid-combat,
  and a save written inside a room must not be used as a room-start checkpoint either.
- **Reload is deterministic:** every sequence played after two reloads of the same checkpoint gave the
  same digests at every step (20 fights x 20 sequences, 400/400).
- **Option 2 is exact:** clone = `load_save mem:start` (written at the map before the room) + replay the
  prefix (select_map_node, any pre-combat prompts, set_draw_order, get_state, the mid-turn actions;
  5 requests here). Reproduced the save-point state digest 400/400, and sequence 0 played from the clone
  equals the live continuation at every step 20/20.
- **Cost per clone (prefix 5):** runner CPU median 15.6 ms, mean 18.6 ms, max 188 ms (first-use JIT);
  wall median 504 ms under the full machine (in a quiet process ~30-50 ms, r12 trial). `write_continue_save
  mem:` CPU mean 0.8 ms, `load_save mem:` CPU mean 6 ms. A longer prefix adds ~2-5 ms CPU per action.
- Recommendation for step 2: `FightClone` = room-start `mem:` checkpoint + action-prefix replay (option 2),
  with the transposition cache (option 3) on top; checkpoint only at the map / fight start.

Known blocker: the Unknown-room odds and map RNG are not restored by load_save (r6 reload_diff). That affects room generation, not combat, so fight search is unaffected; it matters for macro search (Summit).

## Step 2 built (Dec 15)
`archive/clone.py` `FightClone`: nodes keyed by response-state digest (transposition table), memoised `(digest, request)` transitions, lazy runner positioning (continue forward if the target extends the current line, else reload + replay). `expand`, `state`, `prefix`, `rollout`; stats count reloads, replayed and played steps, cache hits. Unit tests (fake runner) check equality with straight-line play and that repeated lines cost nothing. Not yet run on the real runner: next is `tools/clone_bench.py`-style gate on 200 saved fights (random lines through FightClone vs straight play, plus clones/s) on the the training PC.
