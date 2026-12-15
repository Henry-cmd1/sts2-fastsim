# Optimization log

## 2026-12-14: stage 1 written (not yet measured)

- Read the hot paths: every game (`full_run.practice`), every fight rollout
  (`fight_search.rollout/evaluate`), every gym label (`gym.value_of`) and every bench fight starts a
  new runner process. `seed_search` replays the whole seed from the start for every branch.
- The runner polls with `Thread.Sleep(1)`/`(5)`/`(10)` after actions and in end-turn. On Windows
  without a 1 ms timer request each of these sleeps ~15.6 ms. The fast runner requests 1 ms.
- Built the fast runner (process reuse, memory checkpoints, batch), the pool hook, and `verify.py`.

## 2026-12-14: batched inference server (infer/)

- `infer/batch_server.py`: one process owns the model (GPU when present), workers send float32
  rows through pipes, the server batches whatever is ready (+1 ms for stragglers), one forward
  pass, scatters replies. Hot-reloads the model when a watched weights file changes.
- Container check (CPU only, 4 clients, no GPU): mechanics work; mean batch ~31 rows from 4
  clients; worker-side CPU for inference drops 20x for a 3-layer entity transformer (2.0 s -> 0.09 s),
  but a single CPU server process is slower than 4 CPU workers, as expected. Real verdict needs the
  RTX 4060: `python infer/bench_infer.py --clients 24 --model transformer`.
- Today's nets (deep_net ensemble, 2x256 MLP, used only at card rewards/shops) cost almost nothing
  per game; serving them would add IPC latency for no gain. The server is for v10-sized nets
  queried at every combat decision.

## 2026-12-14 evening: first the training PC results and fixes

the training PC reports in `docs/reports/rog_20261214/`.
- Reuse diverged: (1) `CardSelectCmd` keeps the previous run's selector ("A card selector is
  already active" on the next start_run); (2) the static `Rng.Chaotic` advances during a game
  (counter 0 -> 7) and is not reset; (3) checkpoint `size` differs by one byte (wall-clock fields
  in saves), a false alarm in the step hashes.
  Fix: the fast runner snapshots `Rng` and `CardSelectCmd` statics (3 levels deep) right after the
  game's model database is initialised and restores them before every later run. Optional
  `STS2_STATIC_RESTORE=1` does the same for every static of the game assembly. `size` is no longer
  hashed (whole saves are compared normalized instead).
- Fresh-process runs also diverged under full training load (one game stayed at Neow while the
  baseline had moved on). Cause: the runner's waits for background game tasks are time-capped
  (100 x 10 ms, then task.Wait(2 s)); a starved thread pool makes the reply depend on timing.
  The old runner has the same race, so training replays are not guaranteed exact under load.
  Fix in the fast runner: those loops get 20x the iteration cap (`STS2_PATIENCE`) and background
  task waits continue until the task finishes or asks for a selection. They still end the moment
  the condition holds, so an idle machine behaves exactly as before.
- verify.py now also replays the baseline against itself (same seed, fresh process) to show
  whether the old runner is deterministic on the machine at that moment.
- Speed seen so far: 4.0 s/game fast vs 13.9 s/game old (first run, moderate load).

## 2026-12-14 night: archive prototype

- `archive/`: SQLite prefix tree (nodes keyed by seed + request prefix, visit/score stats per node),
  trace table (source, policy, replay_level, build_label, score_derived, tags), forks table,
  content-addressed zlib checkpoint store with LRU eviction and pinning, `RecordingRunner`
  (records state-changing requests, optional checkpoint at every/stride map_select) and
  `resume()` (longest stored prefix -> load_save). Unit tests in `tests/test_archive.py`
  (`python -m unittest tests.test_archive`), run against a fake runner.
- `tools/archive_verify.py`: the real-runner test. Resume at sampled map checkpoints, replay the rest,
  compare every state with the original game. This is the gate before search uses the cache.

### Planner check (negative result)
`turn_planner.rank_turn` measured on synthetic turns (hands of 6 to 8 cards, 2 to 3 enemies): about
1 ms (small hands) to 3 to 6 ms (large) per combat decision, 75 ms worst case. A memoised, constructor-based
rewrite returned identical scores but was not faster (0.9x): the beams of different first plays rarely
reach the same states. Planner CPU is a small part of a 10 to 14 s game; the engine (process start,
reload, polling waits) dominates. Dropped; do not revisit unless profiling on real states says otherwise.

- `archive/game.py`: `open_game(archive, runner, seed, prefix)` resumes from the cache and returns a recording
  `Game` (step / play / checkpoint / finish): the API for Summit/Go-Explore, seed search and gym rollouts.
- `archive/shards.py`: columnar decision shards (memory-mapped `.npy` columns, ragged lists as offsets+values,
  append-only `Vocab` for stable ids, prefetching batch iterator with pinned non-blocking GPU upload).
  Measured here (CPU, 300k rows with 30-card decks): write 110k rows/s, batch gather 290k rows/s
  (140 batches/s at 2048 rows) per loader thread, far above what a training step consumes.

## Backlog (coordinator, Dec 14)
- Portability (main repo docs/specs/portability.md): new code follows rules 1 (paths from config), 5 (atomic, resumable checkpoints), 6 (one YAML per experiment). Linux runner build (setup_fast.py already uses the main repo's setup_headless; the cloud container builds with dotnet) is long-term backlog; nothing ported now.

## Student bench harness (Dec 15)
`infer/bench_student.py`: entity transformer 6x256 (tokens 48 x dim 32, 8 heads) = 4.76 M params, matching the AD 4.7 M size. Cloud container, 4 CPU threads (no GPU): fp32 forward 700-830 rows/s, train ~210-240 rows/s; bf16 autocast forward ~2,450 rows/s, train ~290 rows/s at batch 256. Meaning: the inference server only pays off on the GPU (4060 / V100 fp16); run the same script there with `--device cuda --dtype fp16` and batches up to 1024 to size the 48-client server. Data loading is not the limit: `archive/shards.py` gathers ~290k rows/s per thread, ~1000x the trainer on CPU and still ~10-30x a V100 at 8-10k rows/s, so memory-mapped npy shards (no parquet decode) are the loader of choice; parquet only for the interchange with OSC if shards are produced by other tools.

### 4060 numbers for the 6x256 student (the training PC, Dec 15; inflated: 18 labelling workers on the CPU)
| Batch | Forward fp16 | Train |
|---|---|---|
| 64 | 3.6k rows/s | 1.0k rows/s |
| 256 | 16.8k rows/s | 3.9k rows/s |
| 1024 | 18.7k rows/s (54.7 ms) | 5.1k rows/s |
The the training PC student (5.6 M) trains at ~3.2k samples/s; a 75k-decision BC smoke test reached 72% held-out top-1.

Sizing the 48-client server: 48 clients that each wait for one answer make a batch of at most 48 rows, i.e. between the 64 and 256 rows, ~3.6-10k rows/s, ~15 ms per batch. Demand today: a fast-runner game step costs ~30-110 ms of runner+agent time, so 48 clients ask for roughly 400-1,500 rows/s, well below capacity (>=2x headroom even at the batch-64 rate). The server is therefore not a bottleneck for per-decision policy/value calls. It only matters for search (v12): leaf evaluation asks for hundreds of rows per decision, so use client-side batching (send 64-256 leaves per request) to reach the 17-19k rows/s plateau. Rule: server max_batch 256, max_wait 5 ms; clients batch leaves. Re-measure with the batch server end to end (infer/bench_infer.py) on a quiet machine before depending on it.

## Whole-game profile reading (Dec 15)
`profile_game` r6: the "582 engine calls vs 209" for fast vs base was an artifact: the base run recreates its runner per game and the counter resets, so only the last game was counted (582/3 = 194 calls per game, consistent with base 209 incl. get_map). No extra round trips in the fast path. Unloaded fast game = 2.1 s: runner 1.5 s (7.7 ms per call, mean response 7 KB), decode 0.4 s, agent 0.2 s. Under full training load the same game takes ~18 s, i.e. wall is CPU-starvation, not runner cost; the runner's CPU is ~0.1 s per fight. Levers left: more workers per core are useless; a quiet window or fewer labelling workers; trim response size (7 KB of JSON x 194 calls -> decode 0.4 s); skip `get_map` except at map_select. Per-encounter elite bench: `tools/elite_bench.py` (pair_labels.run on gym saves with the warm pool hook).

## State at pause (Dec 15, the maintainer stopped all work) and how to resume
**Done and verified on the the training PC:** warm runner pool (`FASTSIM=1`, `PYTHONPATH=<fastsim>/hook`): fights self-consistent 200/200, 188/200 identical to the old runner (the 12 are an old-runner race at event card choices), bench A-vs-A 405/405 identical, whole games statistically equal (score 2.251 vs 2.259) and ~15x faster wall; Knowledge Demon end-turn fix follows main (ff1d2f2). Mac matched the the training PC on the 50-fight gate (49/50, the miss re-recorded). Training switch to the fast runner needs `fastsim_switch.pth` (see hook docs); it was blocked by a safety prompt on the the training PC, check whether it landed before assuming training uses it.
**Built, tested only with stubs or fabricated states (needs the training PC runs):** `tools/rollout_search.py` (fast replay verified r18; horizon check closed: fails the bar; graded value, dedupe, per-decision gap log), `tools/lookahead.py` two-turn lookahead (bench closed: no gain), `tools/fightspec_run.py`/`archive/fightspec.py` (human-deck specs), `tools/elite_bench.py`, `archive/clone.py` FightClone (room-start load + prefix replay, 16-19 ms), `tools/gym_throughput.py` (request r20 queued, not run), Linux build branch + Apptainer def + `tools/linux_gate.py` (Linux itself untested), `tools/split_seeds.py`, `infer/bench_student.py`, student server sizing (4060: 3.6k/16.8k/18.7k rows/s at batch 64/256/1024).
**Open items:** (1) run `gym_throughput.py` random + planner on a quiet the training PC (sizes PPO fight-net collection); (2) confirm training uses the fast runner (`fastsim_switch.pth`); (3) `archive` resume exactness: `load_save` does not restore Unknown-room odds and map RNG (reload_diff r6), patch LoadSave then set `resume_exact`; (4) 48-client student server on the 4060 with `FASTSIM_INFER_HALF=1` (r16 request); (5) learned fight net: fight net must score all candidates in one row (pointer head), see `docs/FIGHT_GYM.md`; (6) Linux/OSC: runner stays off OSC (no game files there), shards only; (7) the training PC-side rule: label workers at below-normal priority so gates are not starved.
**Tests:** `python -m unittest tests.test_archive tests.test_rollout_smoke tests.test_lookahead` (lookahead needs `MAIN_SIM`).
