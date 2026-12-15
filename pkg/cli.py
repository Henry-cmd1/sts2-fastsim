"""`sts2-fastsim` command line.

    sts2-fastsim hook-path                      # folder to put on PYTHONPATH together with FASTSIM=1
    sts2-fastsim build --main <slay-the-spire-2-ai checkout> [--allow-unverified] [--debug]
    sts2-fastsim tool <name> [args...]          # run a tool, e.g. verify, elite_bench, rollout_search, gym_throughput
    sts2-fastsim tools                          # list tools
    sts2-fastsim info                           # versions and where the fast runner build lives
"""
import json
import os
import pathlib
import subprocess
import sys

from . import __version__

HERE = pathlib.Path(__file__).resolve().parent


def build_dir():
    if os.environ.get("FASTSIM_BUILD"):
        return pathlib.Path(os.environ["FASTSIM_BUILD"])
    if "site-packages" in HERE.parts or "dist-packages" in HERE.parts:
        return pathlib.Path.home() / ".sts2-fastsim" / "build"
    return HERE.parent / ".build"          # source checkout (pkg/ sits next to .build)


def tool_dirs():
    for c in (HERE / "tools", HERE.parent / "tools"):
        if c.is_dir():
            return c
    raise SystemExit("tools folder not found")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "hook-path":
        for c in (HERE / "hook", HERE.parent / "hook"):
            if (c / "fastsim_pool.py").exists():
                print(c)
                return 0
        raise SystemExit("hook folder not found")
    if cmd == "info":
        info = build_dir() / "fastsim.json"
        print(json.dumps({"version": __version__, "build_dir": str(build_dir()),
                          "built": info.exists(), "runner": json.loads(info.read_text())["runner"] if info.exists() else None}, indent=1))
        return 0
    if cmd == "build":
        script = HERE / "runner" / "setup_fast.py"
        if not script.exists():
            script = HERE.parent / "runner" / "setup_fast.py"
        env = {**os.environ, "FASTSIM_BUILD": str(build_dir())}
        return subprocess.call([sys.executable, str(script), *rest], env=env)
    if cmd == "tools":
        for p in sorted(tool_dirs().glob("*.py")):
            if p.name != "__init__.py":
                print(p.stem)
        return 0
    if cmd == "tool":
        if not rest:
            raise SystemExit("usage: sts2-fastsim tool <name> [args...]")
        script = tool_dirs() / f"{rest[0]}.py"
        if not script.exists():
            raise SystemExit(f"no tool named {rest[0]}; try `sts2-fastsim tools`")
        root = HERE if (HERE / "archive").is_dir() else HERE.parent       # so `import archive` works in both layouts
        env = {**os.environ, "FASTSIM_BUILD": str(build_dir()),
               "PYTHONPATH": os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH", "")]))}
        return subprocess.call([sys.executable, str(script), *rest[1:]], env=env)
    raise SystemExit(f"unknown command {cmd!r}; see --help")


if __name__ == "__main__":
    sys.exit(main())
