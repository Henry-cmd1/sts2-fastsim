"""Build the fast headless runner next to the main project's runner (the main build is untouched).

Reuses the main project's vendored sts2-cli source, .NET SDK and installed game, applies the main
project's own patches (its setup_headless.py), then the sts2-fastsim patches, and builds into
<sts2-fastsim>/.build (or $FASTSIM_BUILD; ~/.sts2-fastsim/build when pip-installed). Run it from anywhere:

    python runner/setup_fast.py --main "<main>"

Prints the runner folder at the end (pass it as FASTSIM_RUNNER, see README).
"""
import argparse
import os
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BUILD = (Path(os.environ["FASTSIM_BUILD"]) if os.environ.get("FASTSIM_BUILD") else
         Path.home() / ".sts2-fastsim" / "build" if "site-packages" in HERE.parts else REPO / ".build")


def replace(path, old, new, *, count=None, required=True, log=None):
    text = path.read_text(encoding="utf-8")
    found = text.count(old)
    if found == 0 or (count is not None and found != count):
        if required:
            raise RuntimeError(f"fastsim patch does not fit {path.name}: {old.strip()[:80]!r} found {found}x")
        if log is not None:
            log.append(f"skipped optional patch in {path.name}: {old.strip()[:60]!r}")
        return 0
    path.write_text(text.replace(old, new), encoding="utf-8")
    return found


def patience(path):
    """Scale the iteration caps of the runner's wait-for-condition loops by FastExt.Patience."""
    import re
    text = path.read_text(encoding="utf-8")
    text, n1 = re.subn(r"for \(int i = 0; i < (20|50|100); i\+\+\)", r"for (int i = 0; i < \1 * FastExt.Patience; i++)", text)
    text, n2 = re.subn(r"int (maxPumps|maxIterations) = (\d+);", r"int \1 = \2 * FastExt.Patience;", text)
    path.write_text(text, encoding="utf-8")
    return n1 + n2


def apply_fast_patches(build):
    notes = []
    src = build / "src/Sts2Headless"
    shutil.copy2(HERE / "FastExt.cs", src / "FastExt.cs")
    program, simulator = src / "Program.cs", src / "RunSimulator.cs"

    replace(program, "var sim = new RunSimulator();",
            "FastExt.Init();\n        var sim = new RunSimulator();\n        FastExt.Active = sim;", count=1)
    replace(program, "result = HandleCommand(sim, cmd);",
            "result = FastExt.Dispatch(ref sim, cmd, HandleCommand);", count=1)
    replace(program, "if (saveJson == null && savePath != null)\n",
            "if (saveJson == null && savePath != null && savePath.StartsWith(\"mem:\"))\n"
            "                    saveJson = FastExt.Snapshots.TryGetValue(savePath, out var memJson) ? memJson : null;\n"
            "                if (saveJson == null && savePath != null && savePath.StartsWith(\"mem:\"))\n"
            "                    return new Dictionary<string, object?> { [\"type\"] = \"error\", [\"message\"] = $\"No snapshot {savePath}\" };\n"
            "                if (saveJson == null && savePath != null)\n", count=1)

    replace(simulator, "var dir = System.IO.Path.GetDirectoryName(outputPath);",
            "var dir = outputPath.StartsWith(\"mem:\") ? null : System.IO.Path.GetDirectoryName(outputPath);", count=1)
    replace(simulator, "System.IO.File.WriteAllText(outputPath, saveJson);",
            "if (outputPath.StartsWith(\"mem:\")) FastExt.Snapshots[outputPath] = saveJson;\n"
            "            else System.IO.File.WriteAllText(outputPath, saveJson);", count=1)
    # Combat events live on game singletons: a handler from an earlier simulator in the same
    # process must not fire for the current one.
    n = replace(simulator, "CombatManager.Instance.TurnStarted += _ => _turnStarted.Set();",
                "CombatManager.Instance.TurnStarted += _ => { if (ReferenceEquals(FastExt.Active, this)) _turnStarted.Set(); };")
    m = replace(simulator, "CombatManager.Instance.CombatEnded += _ => _combatEnded.Set();",
                "CombatManager.Instance.CombatEnded += _ => { if (ReferenceEquals(FastExt.Active, this)) _combatEnded.Set(); };")
    notes.append(f"guarded {n}+{m} combat event subscriptions")
    k = replace(simulator, "EnsureModelDbInitialized();\n",
                "EnsureModelDbInitialized();\n            FastExt.SnapshotStaticsOnce();\n", required=False, log=notes)
    notes.append(f"static snapshot hook at {k} model-db init call sites")
    notes.append(f"{patience(simulator)} polling loops given patience")
    import re
    text = simulator.read_text(encoding="utf-8")
    text, tracked = re.subn(r"var task = Task\.Run\((.*)\);", r"var task = FastExt.Track(Task.Run(\1));", text)
    simulator.write_text(text, encoding="utf-8")
    notes.append(f"{tracked} background game tasks tracked")
    settle = "FastExt.SettleBg(() => _cardSelector.HasPending || _cardSelector.HasPendingReward || _pendingBundles != null, () => _syncCtx.Pump());"
    after = 0
    # skip_select (CancelPending) too: without it the reply reads the event's options while the event's
    # continuation is still changing them ("Collection was modified" in a warm process, r10)
    for old_stmt in ("_cardSelector.ResolveReward(idx);", "_cardSelector.SkipReward();",
                     "_cardSelector.ResolvePendingByIndices(indices);", "_cardSelector.CancelPending();"):
        after += replace(simulator, old_stmt, old_stmt + "\n            " + settle.replace("SettleBg", "SettleSel"), count=1)
    # bundle choice (Neow): opt-in only, waiting there runs past the next event page
    after += replace(simulator, "tcs.TrySetResult(selected);", "tcs.TrySetResult(selected);\n            " + settle, count=1)
    notes.append(f"{after} prompt answers wait for their background task to finish")
    # end_turn: a selection asked during the enemy turn (Knowledge Demon) ends the waits (opt-in STS2_ENDTURN_SEL=1)
    text = simulator.read_text(encoding="utf-8")
    start = text.index("private Dictionary<string, object?> DoEndTurn(Player player)")
    end = text.index("private Dictionary<string, object?> DoSelectCardReward", start)
    body = text[start:end]
    pending = "FastExt.EndTurnPrompt(_cardSelector.HasPending || _cardSelector.HasPendingReward || _pendingBundles != null)"
    n_loops = body.count("if (_turnStarted.IsSet || _combatEnded.IsSet) break;")
    body = body.replace("if (_turnStarted.IsSet || _combatEnded.IsSet) break;",
                        f"if (_turnStarted.IsSet || _combatEnded.IsSet || {pending}) break;")
    stuck = "if (CombatManager.Instance.IsInProgress && !IsPlayPhase() && !player.Creature.IsDead)"
    n_stuck = body.count(stuck)
    body = body.replace(stuck, stuck[:-1] + f" && !{pending})")
    main_has_it = "_combatEnded.IsSet || (_cardSelector.HasPending" in text[start:end]
    if main_has_it:
        # the main project's setup_headless.py applies the same fix unconditionally (ff1d2f2): keep it, so the
        # fast runner stays identical to the old one
        notes.append("end_turn: Knowledge Demon fix already applied by the main project (always on)")
    elif n_loops < 3 or n_stuck < 3:
        raise RuntimeError(f"fastsim end_turn patch does not fit: {n_loops} loops, {n_stuck} stuck checks")
    else:
        simulator.write_text(text[:start] + body + text[end:], encoding="utf-8")
        notes.append(f"end_turn: {n_loops} wait loops and {n_stuck} stuck checks stop at a pending selection "
                     "(opt-in STS2_KD_FIX=1)")
    k = replace(simulator, "if (!task.IsCompleted) task.Wait(2000);",
                "if (!task.IsCompleted) FastExt.Settle(task, () => _cardSelector.HasPending || "
                "_cardSelector.HasPendingReward || _pendingBundles != null, () => _syncCtx.Pump());",
                required=False, log=notes)
    notes.append(f"{k} background-task waits settle instead of timing out")
    notes.append(f"{replace(simulator, 'Thread.Sleep(', 'FastExt.Nap(', required=False, log=notes)} sleeps routed")
    notes.append(f"{replace(simulator, 'Console.Error.WriteLine(', 'FastExt.Err(', required=False, log=notes)} log lines routed")
    return notes


def build_runner(sh, configuration):
    """The main project's configure_build, plus the build configuration (Release by default)."""
    import os
    import subprocess
    original_run = subprocess.run

    def run(cmd, *a, **kw):
        if isinstance(cmd, list) and len(cmd) > 1 and str(cmd[1]) == "build":
            cmd = list(cmd) + ["-c", configuration]
        return original_run(cmd, *a, **kw)

    sh.subprocess.run = run
    try:
        sh.configure_build()
    finally:
        sh.subprocess.run = original_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True, help="root of the slay-the-spire-2-ai checkout on this computer")
    parser.add_argument("--allow-unverified", action="store_true")
    parser.add_argument("--debug", action="store_true", help="Debug build like the main runner (default Release)")
    args = parser.parse_args()
    main_root = Path(args.main).expanduser().resolve()
    sys.path.insert(0, str(main_root / "simulator"))
    import setup_headless as sh  # the main project's builder: same source, SDK and game

    if not (sh.SOURCE / "src/Sts2Headless/RunSimulator.cs").is_file():
        raise SystemExit(f"No vendored runner source in {sh.SOURCE}: run the main setup_headless.py first.")
    if sys.platform.startswith("linux"):
        # The main builder only knows Windows and macOS SDK archives. On Linux use the SDK already on
        # the machine (container image) and take the game folder from STS2_GAME (mounted, never bundled).
        import shutil as _sh
        exe = _sh.which("dotnet")
        if not exe and not os.environ.get("DOTNET_ROOT"):
            raise SystemExit("No dotnet on PATH: use the Apptainer image (containers/sts2fast.def).")
        root = Path(os.environ.get("DOTNET_ROOT") or Path(exe).resolve().parent)
        sh.SDK = root
        sh.EXE = "dotnet"
        if os.environ.get("STS2_GAME"):
            sh.GAME = Path(os.environ["STS2_GAME"]).expanduser()
    if not (sh.SDK / sh.EXE).is_file():
        raise SystemExit(f"No .NET SDK in {sh.SDK}: run the main setup_headless.py first.")
    game_hash = hashlib.sha256((sh.GAME / "sts2.dll").read_bytes()).hexdigest()
    if game_hash != sh.GAME_SHA256 and not args.allow_unverified:
        print(f"Note: sts2.dll hash {game_hash[:12]} differs from the main project's verified build; "
              "the main runner was presumably built with --allow-unverified too. Continuing.")

    if BUILD.exists():
        shutil.rmtree(BUILD / "src", ignore_errors=True)
    BUILD.mkdir(exist_ok=True)
    # Point the main builder at our folder, then use its own steps (its patches included).
    sh.BUILD = BUILD
    configuration = "Debug" if args.debug else "Release"
    sh.OUTPUT = BUILD / f"src/Sts2Headless/bin/{configuration}/net10.0"
    sh.DOTNET = sh.OUTPUT / sh.EXE
    sh.stage_runner()
    notes = apply_fast_patches(BUILD)
    build_runner(sh, configuration)
    sh.configure_runtime()
    info = {"runner": str(sh.OUTPUT), "dotnet": str(sh.DOTNET), "main": str(main_root), "notes": notes,
            "game_sha256": game_hash}
    (BUILD / "fastsim.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    for line in notes:
        print(line)
    print(f"Fast runner built: {sh.OUTPUT}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error))
