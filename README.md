# sts2-fastsim

Fast, exact, reusable simulation for training AI agents on **Slay the Spire 2**.

The open-source headless runner ([sts2-cli](https://github.com/wuhao21/sts2-cli) and its fork
[sts2-cli-update](https://github.com/aAltria/sts2-cli-update)) starts a new .NET process for every game and every
fight, so most of a training run's wall time goes to .NET start-up and JIT, not to the game. **sts2-fastsim** keeps
runner processes warm and resets them in place, adds in-memory checkpoints and request batching, and ships the
tooling needed to *prove* the fast runner plays exactly like the original: step-by-step state equality checks, A-vs-A
benchmarks, and a cross-platform gate.

| | Old runner | sts2-fastsim |
|---|---|---|
| One saved-fight rollout, 4 workers, CPU shared with training | 2.1 rollouts/s | 9.5 rollouts/s (4.6x) |
| Whole game, wall time, CPU shared with training | ~300 s | ~19 s (15x) |
| Whole game, unloaded machine | ~3.3 s | ~1.6 s |
| Fight reset (load a saved fight) | 0.9-5 s (new process) | ~6 ms (warm process) |

Measured on a Windows laptop (i7-13650HX, 32 GB) while a training job saturated the CPU; see
[docs/VERIFICATION.md](docs/VERIFICATION.md) for what was checked and how.

> **Unofficial project.** Not affiliated with or endorsed by Mega Crit. **No game files are included.** You need your
> own legal copy of Slay the Spire 2; the build scripts read it from your installation.

## What is in the box

| Path | What it is |
|---|---|
| `runner/FastExt.cs`, `runner/setup_fast.py` | Patches for the headless runner and a build script. One process serves any number of `start_run` / `load_save` calls (leaked game statics are reset), plus `mem:` checkpoints (save/load without disk), a `batch` command (many requests, one round trip), `ping`, `fast_info`. Fixes the Windows 15.6 ms `Thread.Sleep` granularity. |
| `hook/` | `FASTSIM=1` + this folder on `PYTHONPATH`: every `subprocess.Popen([..., "Sts2Headless.dll"])` in every Python process gets a lease on a warm runner instead of a new process. No changes to your training code. |
| `tools/verify.py`, `tools/bench_ab.py`, `tools/game_ab.py` | Exactness and speed checks against the original runner. |
| `tools/rollout_search.py`, `archive/clone.py`, `archive/fightspec.py` | Search tooling: parallel rollout search with common random numbers and successive halving, fight cloning by replay, fights built from a deck/relic/HP spec. |
| `tools/elite_bench.py`, `tools/gym_throughput.py` | Per-encounter benchmarks over saved fights; fight-gym throughput for RL. |
| `archive/` | A play archive: prefix tree of seeded games, content-addressed checkpoint cache, columnar shards for fast training-data loading ([docs/ARCHIVE.md](docs/ARCHIVE.md)). |
| `infer/` | Batched GPU inference server for game workers and benchmarks. |
| `tools/linux_gate.py`, `containers/`, `scripts/build_linux.sh` | Linux build recipe, Apptainer definition and a 50-fight cross-platform equivalence gate (untested on Linux, see limitations). |

## Requirements

* Your own copy of Slay the Spire 2 (Steam) on the build you want to simulate.
* Python 3.10+ (3.12 tested); `numpy` (`pip install -r requirements.txt`); `torch` only for `infer/`.
* A checkout of [slay-the-spire-2-ai](https://github.com/Henry-cmd1/slay-the-spire-2-ai). Its `simulator/setup_headless.py` downloads the
  .NET SDK, vendors the runner source and locates your game; `setup_fast.py` reuses it and applies the fast patches on
  top. The rollout/bench tools also use its agent code (`pair_labels`, `full_run`, `gym`). The hook and the runner
  patches themselves work with any client that speaks JSON lines to `Sts2Headless.dll`.
* Windows (tested), macOS (tested for the cross-platform gate). Linux: see limitations.

## Install

```bash
pip install git+https://github.com/Henry-cmd1/sts2-fastsim          # or: pip install -e . in a clone
sts2-fastsim build --main <path to slay-the-spire-2-ai> --allow-unverified   # builds the fast runner into ~/.sts2-fastsim/build
FASTSIM=1 PYTHONPATH=$(sts2-fastsim hook-path) python your_training_script.py
sts2-fastsim tools                       # list the tools; run one with: sts2-fastsim tool verify --main <path> ...
```

The pip package installs as `sts2fastsim` (`sts2fastsim.archive`: archive, clone and fight-spec helpers). Use `FASTSIM_BUILD=<dir>`
to build and look for the runner elsewhere. Working from a clone (below) behaves the same and keeps everything inside the repo.

## Quick start (from a clone)

```bash
git clone https://github.com/Henry-cmd1/slay-the-spire-2-ai   # the main project, once
git clone https://github.com/Henry-cmd1/sts2-fastsim
cd slay-the-spire-2-ai && python simulator/setup_headless.py   # builds the stock runner, finds your game
cd ../sts2-fastsim
python runner/setup_fast.py --main ../slay-the-spire-2-ai --allow-unverified   # builds .build/ (the stock runner is untouched)
python tools/verify.py --main ../slay-the-spire-2-ai --workers 8 --seconds 60      # must end with EXACT
```

`--allow-unverified` is needed when your `sts2.dll` hash differs from the one the main project verified; the patches
do not depend on the hash.

Switch any command of your training code to the fast runner:

```powershell
$env:FASTSIM = "1"; $env:PYTHONPATH = "<path to sts2-fastsim>\hook"
python your_training_script.py
```

```bash
FASTSIM=1 PYTHONPATH=/path/to/sts2-fastsim/hook python your_training_script.py
```

Unset `FASTSIM` to go back. Options: `FASTSIM_IDLE` (warm runners kept per process, default 2), `FASTSIM_MAX_USES`
(recycle after N leases, default 400), `FASTSIM_REUSE=0` (fresh process per launch, same hook), `FASTSIM_RUNNER=<folder>`
(use another build), `FASTSIM_STATS=<file>` (pool counters at exit). A machine-wide switch is possible with a one-line
`fastsim_switch.pth` file in `site-packages`: `import os, sys; (os.environ.get('FASTSIM', '1') == '1') and (sys.path.append(r'<path to sts2-fastsim>/hook') or __import__('fastsim_pool').install())` (set `FASTSIM=0` to turn it off for one process, delete the file to remove it).

Directly in code, the runner is a JSON-lines process (`start_run`, `load_save`, `action`, `get_state`, `set_player`,
`enter_room`, `set_draw_order`, `batch`, ...), for example:

```python
state = runner.send({"cmd": "batch", "requests": [
    {"cmd": "load_save", "path": "fight_start.json"},
    {"cmd": "action", "action": "play_card", "args": {"card_index": 0, "target_index": 0}}]})
```

## Examples

```bash
# does a code change keep the fast runner exact? (whole games, fight replays, throughput)
python tools/verify.py --main <main> --gym-saves --saves 200 --workers 8

# per-encounter death rates over saved elite/boss fights, with the warm pool
FASTSIM=1 python tools/elite_bench.py --main <main> --workers 16 --per-encounter 20 --shuffles 4

# selective rollout search at hard fights (candidates decided by engine rollouts)
python tools/rollout_search.py --main <main> --specs specs.jsonl --template <act2 save> \
    --target-rate 0.25 --fast-replay --dedupe --workers 8 --fights 2

# how fast can an RL fight gym run on this machine?
FASTSIM=1 python tools/gym_throughput.py --main <main> --workers 16 --seconds 120
```

Unit tests (no game needed): `python -m unittest tests.test_archive tests.test_rollout_smoke`.

## Verified status

Short version (details and methodology in [docs/VERIFICATION.md](docs/VERIFICATION.md)):

* **Saved fights**: the warm runner agrees with itself on 200/200 fights (cold process, warm process, from a memory
  checkpoint, as one batch) and with the original runner on 188/200; the 12 differences are all one case, a card-selection
  answer inside an event, where the original runner replies before the effect has run (a timing race in the original).
* **A-vs-A benchmark**: 128 fights x 4 shuffles, original vs fast runner: 405/405 valid pairs identical, paired difference 0.
* **Whole games**: 64 seeds with the same policy: score 2.251 (original) vs 2.259 (fast), paired difference +0.03 (SD 0.60,
  no difference); only 10/59 games are identical step for step, because of the event race above, so this check is statistical.
* **Cross-platform**: a second machine (Apple silicon) matched the Windows recording on 49/50 saved fights; the miss was re-recorded.

## Limitations

* **Behaviour differs from the stock runner in one place**: the fast runner waits until the effect of a card-selection
  answer has landed before replying (`STS2_SETTLE_SEL=0` restores the old timing, but then warm and cold processes disagree).
* **Mid-combat state cannot be cloned**: a mid-combat save reloads onto the map before the room. Clones are a room-start load
  plus action replay (about 16-19 ms), see [docs/CLONING.md](docs/CLONING.md).
* **Archive resume is not exact yet**: `load_save` does not restore the Unknown-room odds and the map RNG, so resuming from a
  map checkpoint can generate a different room. The archive records such resumes as separate edges.
* **Linux** is written but untested: no one has run the runner build and the 50-fight gate there yet (`docs/LINUX.md`).
* The batched GPU inference server only pays off for large networks (about 5 M parameters and up) on a GPU; for small MLPs local
  CPU inference is faster.
* Tied to the main project's setup scripts and agent code (see Requirements). Game updates may break the source patches; the
  patcher fails loudly instead of building a wrong runner.
* Tested on one Steam build of the game. Check your build with `tools/verify.py` before trusting results.

## Docs

[docs/VERIFICATION.md](docs/VERIFICATION.md) (what was checked), [docs/ARCHIVE.md](docs/ARCHIVE.md) (play archive design),
[docs/CLONING.md](docs/CLONING.md), [docs/FIGHT_GYM.md](docs/FIGHT_GYM.md), [docs/ROLLOUT_COST.md](docs/ROLLOUT_COST.md),
[docs/LINUX.md](docs/LINUX.md); development log and notes: [docs/dev/LOG.md](docs/dev/LOG.md).

## License

MIT, see [LICENSE](LICENSE). Builds on sts2-cli (MIT); see [NOTICE](NOTICE). Slay the Spire is a trademark of Mega Crit Games.
