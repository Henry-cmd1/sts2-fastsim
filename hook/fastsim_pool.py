"""Warm runner pool, installed into every Python process of the main project without code changes.

The main project starts a new runner process (`dotnet Sts2Headless.dll`) for every game and every
fight rollout, and pays .NET start-up, assembly loading and JIT each time (0.9 to 5 s). With this
hook, `subprocess.Popen([..., "Sts2Headless.dll"])` returns a lease on a warm fast runner from a
per-process pool instead. Closing stdin, kill(), terminate() or wait() hand it back. The fast runner
resets itself on the next start_run / load_save, so callers see exactly the protocol they expect,
including the initial {"type": "ready"} line.

Enable with environment variables (sitecustomize.py in this folder installs it):
    PYTHONPATH=<sts2-fastsim>/hook
    FASTSIM=1
    FASTSIM_RUNNER=<folder with Sts2Headless.dll of the fast build>   (default: <sts2-fastsim>/.build/...)
FASTSIM_REUSE=0: never reuse a process (each launch is fresh, pre-started in the background).
Optional: FASTSIM_IDLE (warm runners kept idle per Python process, default 2),
FASTSIM_MAX_USES (recycle a runner after this many leases, default 400), FASTSIM_QUIET (default 1),
FASTSIM_STATS=<file> (append one JSON line of pool counters per process at exit).
"""
import atexit
import itertools
import json
import os
import pathlib
import queue
import subprocess
import threading
import time

_RealPopen = subprocess.Popen
_LOCK = threading.Lock()
_IDLE = []
_COUNTER = itertools.count(1)
STATS = {"spawned": 0, "leases": 0, "reused": 0, "fence_failures": 0, "recycled": 0, "spawn_sec": 0.0}
READY = '{"type":"ready","version":"0.2.0","fastsim":true}\n'


def _runner_dir():
    configured = os.environ.get("FASTSIM_RUNNER")
    if configured:
        return pathlib.Path(configured)
    here = pathlib.Path(__file__).resolve()
    if os.environ.get("FASTSIM_BUILD"):
        build = pathlib.Path(os.environ["FASTSIM_BUILD"])
    elif "site-packages" in here.parts:
        build = pathlib.Path.home() / ".sts2-fastsim" / "build"
    else:
        build = here.parents[1] / ".build"
    info = build / "fastsim.json"
    if info.exists():
        return pathlib.Path(json.loads(info.read_text(encoding="utf-8"))["runner"])
    return build / "src/Sts2Headless/bin/Release/net10.0"


def _is_runner(args):
    """The main project's runner only (<main>/.headless/...). Other builds, such as the experimental
    runner (.headless-exp, SPIRE_RUNNER=exp) or an explicitly chosen folder, start as asked."""
    if not (isinstance(args, (list, tuple)) and len(args) >= 2 and str(args[-1]).endswith("Sts2Headless.dll")):
        return False
    if os.environ.get("FASTSIM_ANY_RUNNER") == "1":
        return True
    return ".headless" in pathlib.PurePath(str(args[-1])).parts


class _Runner:
    """One warm fast-runner process with a permanent stdout reader."""

    def __init__(self):
        folder = _runner_dir()
        exe = folder / ("dotnet.exe" if os.name == "nt" else "dotnet")
        if not exe.exists():  # Linux container: the runner folder holds only the dll, use the dotnet on PATH
            import shutil
            exe = pathlib.Path(shutil.which("dotnet") or exe)
        env = dict(os.environ)
        env.setdefault("STS2_QUIET", os.environ.get("FASTSIM_QUIET", "1"))
        env.pop("PYTHONPATH", None)
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        started = time.monotonic()
        self.proc = _RealPopen([str(exe), str(folder / "Sts2Headless.dll")], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                               encoding="utf-8", bufsize=1, env=env, **kwargs)
        try:  # the main project's Windows power-throttling opt-out, when importable
            from paths import unthrottle
            unthrottle(self.proc.pid)
        except Exception:
            pass
        self.sink = queue.Queue()   # where the reader delivers lines; None while idle (dropped)
        self.route_lock = threading.Lock()
        startup = self.sink
        threading.Thread(target=self._pump, daemon=True).start()
        first = startup.get(timeout=120)
        if first is None or '"ready"' not in first:
            self.proc.kill()
            raise RuntimeError(f"fast runner did not start: {first!r}")
        STATS["spawned"] += 1
        STATS["spawn_sec"] += time.monotonic() - started
        self.uses = 0

    def _pump(self):
        for line in self.proc.stdout:
            with self.route_lock:
                sink = self.sink
            if sink is not None:
                sink.put(line)
        with self.route_lock:
            self.closed = True
            sink = self.sink
        if sink is not None:
            sink.put(None)

    closed = False

    def route(self, sink):
        with self.route_lock:
            self.sink = sink
            if self.closed and sink is not None:
                sink.put(None)

    def alive(self):
        return self.proc.poll() is None

    def fence(self, timeout=30.0):
        """Drop any output left from the previous lease; True if the runner answers."""
        token = f"f{next(_COUNTER)}"
        lines = queue.Queue()
        self.route(lines)
        try:
            self.proc.stdin.write(json.dumps({"cmd": "ping", "id": token}) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            return False
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return False
            if line is None:
                return False
            if token in line and '"pong"' in line:
                return True

    def kill(self):
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:
            pass


class _Stdin:
    def __init__(self, lease):
        self._lease = lease

    def write(self, text):
        if self._lease.released:
            raise ValueError("write to a released runner lease")
        return self._lease.runner.proc.stdin.write(text)

    def flush(self):
        if not self._lease.released:
            self._lease.runner.proc.stdin.flush()

    def close(self):
        self._lease.release()

    @property
    def closed(self):
        return self._lease.released


class _Stdout:
    """Iterates the runner's lines for this lease only; ends when the lease is released."""

    def __init__(self, lease):
        self._lease = lease

    def __iter__(self):
        return self

    def __next__(self):
        lease = self._lease
        if lease.pending_ready:
            lease.pending_ready = False
            return READY
        line = lease.lines.get()
        if line is None:
            if not lease.released:
                lease.dead = True
            raise StopIteration
        return line

    def readline(self):
        try:
            return next(self)
        except StopIteration:
            return ""

    def close(self):
        pass


class Lease:
    """Stands in for the subprocess.Popen object of one runner launch."""

    def __init__(self, runner):
        self.runner = runner
        self.released = False
        self.dead = False
        self.pending_ready = True
        self.lines = queue.Queue()
        runner.route(self.lines)
        self.pid = runner.proc.pid
        self.args = runner.proc.args
        self.returncode = None
        self.stdin = _Stdin(self)
        self.stdout = _Stdout(self)
        self.stderr = None

    def release(self):
        with _LOCK:
            if self.released:
                return
            self.released = True
            self.returncode = 0
        self.runner.route(None)
        self.lines.put(None)  # ends the caller's reader thread
        _give_back(self.runner, healthy=not self.dead)

    # Popen API used by the main project
    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.release()
        return 0

    def kill(self):
        self.release()

    def terminate(self):
        self.release()

    def communicate(self, input=None, timeout=None):
        if input:
            self.stdin.write(input)
        self.release()
        return "", None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def _give_back(runner, healthy):
    runner.uses += 1
    # FASTSIM_REUSE=0: every launch gets a fresh process (exact by construction), started ahead of
    # time in the background, so only start-up latency is hidden, not its CPU.
    limit = int(os.environ.get("FASTSIM_MAX_USES", "400")) if os.environ.get("FASTSIM_REUSE", "1") != "0" else 1
    keep = int(os.environ.get("FASTSIM_IDLE", "2"))
    if not healthy or not runner.alive() or runner.uses >= limit:
        STATS["recycled"] += 1
        runner.kill()
        return
    with _LOCK:
        if len(_IDLE) < keep:
            _IDLE.append(runner)
            return
    runner.kill()


_SPARE = []


def _prespawn():
    try:
        runner = _Runner()
    except Exception:
        return
    with _LOCK:
        _SPARE.append(runner)


def acquire():
    if os.environ.get("FASTSIM_REUSE", "1") == "0":
        with _LOCK:
            runner = _SPARE.pop() if _SPARE else None
        if runner is None or not runner.alive():
            runner = _Runner()
        threading.Thread(target=_prespawn, daemon=True).start()
        STATS["leases"] += 1
        return Lease(runner)
    while True:
        with _LOCK:
            runner = _IDLE.pop() if _IDLE else None
        if runner is None:
            runner = _Runner()
            STATS["leases"] += 1
            return Lease(runner)
        if runner.alive() and runner.fence():
            STATS["leases"] += 1
            STATS["reused"] += 1
            return Lease(runner)
        STATS["fence_failures"] += 1
        runner.kill()


class HookedPopen(_RealPopen):
    def __new__(cls, args, *rest, **kwargs):
        if _is_runner(args):
            return acquire()
        return super().__new__(cls)


def _shutdown():
    with _LOCK:
        idle = list(_IDLE) + list(_SPARE)
        _IDLE.clear()
        _SPARE.clear()
    for runner in idle:
        runner.kill()
    path = os.environ.get("FASTSIM_STATS")
    if path and STATS["leases"]:
        try:
            with open(path, "a", encoding="utf-8") as out:
                out.write(json.dumps({"pid": os.getpid(), **STATS}) + "\n")
        except OSError:
            pass


_installed = False


def install():
    global _installed
    if _installed:
        return
    _installed = True
    subprocess.Popen = HookedPopen
    atexit.register(_shutdown)
