# Play archive: design (draft 2, 2026-12-14; schema agreed with the planning thread's PRO_DATA.md section 8)

Status: design only. Nothing here runs yet, and nothing in the main repo changes until a version
boundary (see Migration). The schema section is the part to agree with the planning thread's
pro-play format before any code is written.

## Why

Today every game is thrown away after its snapshots are cut (`snaps` in `train_v6`, 200 generation
files kept). Gym saves, labels and seed-search branches are separate ad-hoc files. That has three costs:

1. We cannot ask a new question of old games. A new model with a different feature encoding cannot
   reuse a single old game, because only the old model's snapshots survive.
2. Search restarts from scratch. `seed_search` replays a seed from the first action for every branch;
   a fight rollout reloads a save from disk and replays a prefix.
3. Training reads JSON lines and re-derives features every epoch.

The game is deterministic: **seed + character/ascension + action list reproduces the game exactly**
(the main README relies on this). So the cheap, lossless, tiny record of a play is the action list,
and everything else (states, features, labels) is derived data that can be rebuilt on demand and
cached.

## What is worth storing (from how we learn)

Learning signals we use or plan to use, and the record each one needs:

| We learn | Needs |
|---|---|
| Deck value: which card pick leads to a better run (v6/v7 value net, matchup, seed search) | every choice point of the non-combat kind with its options (card rewards, shops, removals, upgrades, map nodes, events, rest) plus the run's final outcome |
| Combat quality (planner weights, fight gym, bench, combat Q) | per fight: start checkpoint key, enemy set, HP in/out, death flag; per decision: legal actions, chosen action, outcome of the fight |
| Causal action value (gym labels: same state, same shuffles, different action) | branch groups: same parent state, several children with their outcomes |
| Search (Go-Explore/Summit, per-seed search) | the tree: node = (seed, action prefix), edges = actions, node value stats, best path |
| Pro play / imitation | the same trace format with `source = pro`, plus the pro's real decision context |
| Failure analysis (where do runs die) | outcome record with death floor and killer |

What is **not** worth storing: raw runner JSON per step (about 5 to 15 KB each, mostly localized
text, card descriptions and unchanged deck lists), full 'win' trajectories of identical seeds repeated
unchanged, and per-model features (rebuildable).

Priority of what to keep when space is tight (high to low): outcomes and action lists of all games,
branch groups with their outcome differences, deaths and near-deaths, wins, boss fights, then
the rest. A game is always at least 100 bytes to a few KB as an action list; disk is not the
constraint, parsing is.

## Canonical record: the trace

One game or branch is a **trace**:

```
trace_id        u64 (hash of seed, version, action list)
seed            string
character, ascension
game_build      sts2.dll sha256 prefix + runner patch level  (replays are only valid for the same build)
source          self | gym | summit | seedsearch | pro | human | bench
policy_id       which model/params played it (string; "pro:<handle>" for pro)
parent          (trace_id, step) or null    # a branch shares its parent's action prefix
actions         varint-coded action stream (see below)
outcome         status, acts_cleared, total_floor, final_hp, score (game_score), death (act, floor, room, enemies)
tags            small bitset: died_act1, boss_reached, win, elite_fight_lost ...
```

**Actions** are stored as small integers relative to the decision's legal-action list, not the raw
JSON: `(decision_kind u8, option_index u8 / arg bytes)`. The legal list itself is not stored; it is
rederived by replay. Typical game: 200 to 400 decisions, so well under 1 KB uncompressed.
Branches store only their suffix plus `parent`, so a 500-branch seed search costs the base game plus
500 short suffixes.

Because a trace is only valid with the same game build and runner behaviour, `game_build` is part of the
key. When the game updates, old traces are not deleted: they are replayable on the old build only, and
their derived datasets (below) stay usable for training.

## Derived data: decision tables (columnar)

Replay produces the states; the replayer writes **decision rows** once, into columnar shards
(Parquet or plain `.npy`/Arrow IPC for zero-copy memory mapping; Arrow IPC chosen below). Two tables:

`decisions` (one row per decision point)
`trace_id, step, act, floor, room_type, decision_kind, n_legal, chosen, hp, max_hp, gold, deck_hash, relic_hash, enemy_set_id, value_label(s)`
plus variable-length lists stored as offsets+values: `deck_card_ids`, `relic_ids`, `legal_action_ids`,
`legal_action_features`.

`fights` (one row per fight)
`trace_id, step_start, step_end, enemy_set_id, room_type, hp_in, hp_out, died, turns, potions_used, checkpoint_key`

Rule: **features are never stored in the archive.** Only game facts (card ids, relic ids, HP, counts)
are stored; each model builds its tensors from those. This is what lets a v10 transformer use games
played by v7. Models keep their own feature caches next to a `feature_version` stamp.

## Fast reads for training

- Arrow IPC (or Parquet with row-group per ~64k decisions), memory-mapped, one shard per source and
  per day. Reading = `np.frombuffer`, no parsing.
- Variable-length card/relic lists as `(offsets, values)` int16 arrays so a batch gather is two array
  indexings and goes straight to a pinned GPU tensor.
- Shuffling by shard + row-group order, not by row; sampling weights from a small side table (`trace_id -> weight`)
  so we can oversample failures, bosses and branch groups without rewriting data.
- A `loader` that keeps the next batches in pinned memory and uploads with `non_blocking=True`, so the 4060 is fed
  while training runs (the planning thread's "keep the GPU busy").

## Archive speeds up simulation: checkpoint cache

Key: `(game_build, seed, action_prefix_hash)` -> serialized checkpoint (the runner's `write_continue_save`
JSON, or its compact binary once we have one). Stored as content-addressed blobs, with an index
`prefix_hash -> blob id`. Use:

- **Search resumes from stored states.** Seed search, Summit/Go-Explore branches and gym labels ask
  the cache for the longest stored prefix of their action list, load it with the fast runner's
  in-memory `load_save` (no replay of 100+ decisions), then play only the suffix.
- **What to checkpoint** (cache policy): fight starts (what the gym already saves), every shop/rest/
  card-reward node, and branch points the search is about to fan out from. Evict by LRU with a size
  cap; never evict a node that has live children in an open search.
- **Equal prefixes across traces share one node** (a trie keyed by action prefix), which is exactly the
  structure Go-Explore wants: the archive of interesting states *is* the cache.
- Checkpoint saves round-trip losslessly (the verify tool's whole-run save comparison tests this per
  fight), but saves are rolled back to before the room entered, so fight checkpoints are at the
  pre-room point; this is already how the gym works.

Expected win: replay cost per branch goes from O(prefix) to O(1) plus suffix. For per-seed deck search
(`rewards=8`, about 100 whole-game replays per seed) most of the cost is the shared early prefix.

## Reload semantics (from the summit sprint's finding)

`summit.py` notes that "the live game continuing after a save differs from a reload", so a loaded save is
deterministic but not necessarily equal to continuing live. The archive therefore does not assume that
`(seed, action prefix)` reached through a checkpoint equals the same prefix played live:

- Until `tools/archive_verify.py` proves resume-equals-live on a build (`Archive.set_meta("resume_exact", 1)`),
  `open_game` records a **reload edge** `{"cmd": "load_save", "ckpt": <state key>}` in the trace after the
  resumed prefix. The branch then lives in its own subtree, and `replay()` resolves the marker from the
  stored blob. This matches the summit sprint's "line = hops of (save, actions)".
- Once proven exact, the marker is dropped and branches share the live prefix.
- Checkpoint blobs are keyed by a **state key** (hash of the save without wall-clock fields), so equal
  states share one blob; `memo` stores outcomes keyed by (checkpoint key, policy hash, shuffle seed), so an
  identical fight is never run twice.

## Layout on disk

```
archive/
  traces/YYYYMMDD/<source>-NNNN.arrow     # trace records (action streams are binary columns)
  decisions/<feature-free shards>.arrow    # derived tables, rebuildable from traces
  fights/<shards>.arrow
  ckpt/<build>/<ab>/<prefix_hash>.json.zst # checkpoint blobs (content addressed)
  ckpt/index.sqlite                        # prefix_hash -> blob, seed, step, last_used
  manifest.json                            # build, schema_version, shard list, counts
```

Size estimate (from measured sizes: ~50 KB per whole-run save, ~100 KB per game of runner JSON that we
now discard): 1 million games as traces about 0.5 GB; decision tables about 30 to 60 bytes per row
x 300 rows x 1M = 10 to 20 GB at worst (a few hundred MB per day at current volume); checkpoints are the
big item, so they are capped (default 20 GB, LRU). Tiny compared with the the training PC's disk; the
repo's "keep the folder small" rule is met by keeping all of `archive/` out of git and publishing only
the manifest and counts to the `live` branch.

## Sync and sharing

- `archive/` is local to the the training PC (never in git). Publish: `manifest.json` summary (counts by source/
  version/outcome) to `live`, plus optional small "best traces" bundles (action lists of wins and of
  the best branch per seed, a few KB each) to GitHub so a laptop can replay and inspect them.
- Pro-player runs (planning thread) enter as `source = pro` traces; if only decisions and not seeds are
  known, they are stored as decision rows with `trace_id` null and no replay (imitation data only).

## Schema agreed with the planning thread

Answers to the five questions (main repo `docs/PRO_DATA.md` section 8) and what they add:

1. **Pro replays are full** (seed, each decision's option index, each card play with id, upgrade, target);
   some sources are macro-only summaries. New column `replay_level = full | macro | none`. Pro plays are
   stored as a **symbolic action stream** (card id, upgrade, target; option by text key) and resolved to
   option indices by replaying on the same build; `resolved = false` until then.
2. All characters and ascensions: `character` and `ascension` columns on every trace.
3. `build_label` text (for example `v0.115.0+5b7e59a8`) next to the dll sha prefix. A different build means
   `replayable = false` (the trace stays usable as decision rows).
4. Category-prefixed game ids (`CARD.STRIKE_IRONCLAD`, `RELIC.…`); the pro converter adds the prefix.
5. Outcome: win/loss, floors reached, killed-by, run time. Our `game_score` for pro runs is derived and
   flagged `score_derived`. Extra: tag `no_reload` (run played without save-scumming), and a
   `players` side table (handle, skill tier) joined by `policy_id`.

Additions from the planning thread:

- **`forks` table**: `parent_trace, parent_step, child_a, child_b, outcome_a, outcome_b, delta` for
  contrastive labels (Summit branches, seed-search options, gym label groups). One row per pair, or per
  group id with member rows.
- **Keep every action list forever.** Only the derived tables are tiered (hot / sampled / dropped).
- **Invalid tag**: games played before main-repo commit `c53901e` are tagged `invalid` and excluded from
  training by default (kept for reference).
- **Checkpoint cache branches off pro lines** too: pro traces insert their prefixes into the same trie, so
  search can fork a pro run at any decision.

## Build order (set by planning thread: the first three unblock the Summit sprint and seed ladder)

1. **Tree + recorder.** Prefix trie keyed by `(game_build, seed, action_prefix)`, nodes store the action
   that led there, outcome stats and child pointers; recorder hook appends every played game and branch.
2. **Checkpoint cache** on top of the trie (below), using the fast runner's in-memory `load_save` /
   `write_continue_save`.
3. **Summit/seed-ladder API**: `best_checkpoint(seed, prefix)`, `fork(node, action)`, `record(branch)`.
4. Derived decision/fight/forks shards and the GPU loader.
5. Pro-play import with symbolic resolution.

## Migration (at a version boundary, nothing disruptive)

1. **Shadow write** (no behaviour change): a `recorder` hook, enabled by an env var like the warm pool,
   appends action lists and outcomes of every game the training loop already plays (wrapping
   `full_run.practice`'s `decide`). Zero reads. Runs alongside v9 if the planner agrees.
2. **Backfill**: replay old `records/*/runs` summaries is impossible without action lists, so history
   starts at step 1; old gym saves (`.data/gym/saves`) are imported as checkpoint blobs with their
   fight rows.
3. **Derive**: a converter turns traces into decision/fight shards (replays at the fast runner's speed,
   in the background, low priority).
4. **Switch readers** at the next model version: new trainers and the fight bench read shards; seed
   search and Summit start using the checkpoint cache.
5. Old files (`.data/v6/*.jsonl`, `gym/labels.jsonl`) stay readable until the new path has produced a
   model at least as good as the old one at the standard gate.

## Open design choices (with my recommendation)

- Arrow IPC vs Parquet: IPC for mmap speed (no decode), Parquet only for long-term cold storage. Pick IPC.
- Checkpoint blob format: keep the runner's JSON (+zstd) now; a compact binary is a later optimisation
  (needs runner work; not on the critical path).
- Prefix cache index: sqlite is enough (single writer per machine); revisit if Summit's branch
  rate is more than a few thousand inserts per second.
- Where the recorder lives: a `sitecustomize`-style hook in this repo (same pattern as the pool) so
  the main repo needs no edits until the boundary.

## Next steps

1. Agree the schema with the planning thread (questions above).
2. Prototype `recorder` + `replayer` on the fast runner and confirm trace -> state equality on 200 games
   (reuses `verify.py`'s comparison).
3. Prototype the checkpoint cache against `seed_search` and measure replay savings.
4. Write the Arrow shard writer and the GPU loader; benchmark batches/s against the current JSONL path.
