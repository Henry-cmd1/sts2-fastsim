"""Batched GPU inference for game workers: one process owns the model on the GPU and serves every
game process's requests in batches.

Why: game workers run on the CPU and each would otherwise run its own forward pass (numpy or
torch-on-CPU). For a large net (v10 entity transformer, combat Q per candidate) that CPU time
competes with the game runners, while the RTX 4060 sits idle between fits. Batching requests from
24+ workers also turns many tiny forward passes into a few large ones, which is what a GPU is fast at.

Design:
- `start_server(spec, n_clients)` launches the server process and returns one `Client` handle per
  worker (pass them to pool workers via initializer args; they are picklable Pipe ends).
- Each request is a float32 array [rows, features]; the reply is [rows, outputs].
- The server waits on all pipes, gathers every request that is ready, waits up to `max_wait_ms`
  more for stragglers when the batch is small, runs ONE forward pass, and scatters the replies.
- The model is built by `spec = "module:function"` (called with **spec_kwargs, returns a
  torch.nn.Module) and reloaded when `watch` (a weights file) changes, so a new champion is picked
  up without restarting games.

    from batch_server import start_server
    server, clients = start_server("my_models:make_q", n_clients=24, spec_kwargs={...}, watch="champion_q.pt")
    # in worker i:  y = clients[i].predict(x)
"""
import importlib
import multiprocessing as mp
import os
import time
from multiprocessing.connection import wait

import numpy as np


class Client:
    def __init__(self, conn):
        self.conn = conn

    def predict(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        self.conn.send_bytes(np.asarray(x.shape, dtype=np.int64).tobytes() + x.tobytes())
        raw = self.conn.recv_bytes()
        rows, cols = np.frombuffer(raw[:16], dtype=np.int64)
        return np.frombuffer(raw[16:], dtype=np.float32).reshape(rows, cols)


def _build(spec, spec_kwargs, device):
    module, function = spec.split(":")
    model = getattr(importlib.import_module(module), function)(**(spec_kwargs or {}))
    return model.to(device).eval()


def _serve(conns, spec, spec_kwargs, watch, max_batch_rows, max_wait_ms, device_name, stats_conn, path_extra):
    import sys
    import torch
    for p in path_extra:
        if p not in sys.path:
            sys.path.insert(0, p)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.benchmark = True
    model = _build(spec, spec_kwargs, device)
    mtime = os.path.getmtime(watch) if watch and os.path.exists(watch) else None
    live = list(conns)
    stats = {"batches": 0, "requests": 0, "rows": 0, "gpu_sec": 0.0, "reloads": 0, "device": str(device)}
    next_check = time.monotonic() + 2.0
    use_half = device.type == "cuda" and bool(int(os.environ.get("FASTSIM_INFER_HALF", "0")))
    if use_half:
        model = model.half()
    while live:
        ready = wait(live + [stats_conn], timeout=1.0)
        if stats_conn in ready:
            try:
                stats_conn.recv()
                stats_conn.send(stats)
            except EOFError:
                pass
            ready = [c for c in ready if c is not stats_conn]
        if not ready:
            continue
        batch = []
        deadline = time.monotonic() + max_wait_ms / 1000.0
        pending = ready
        while True:
            for conn in pending:
                try:
                    raw = conn.recv_bytes()
                except (EOFError, OSError):
                    live.remove(conn)
                    continue
                rows, cols = np.frombuffer(raw[:16], dtype=np.int64)
                batch.append((conn, int(rows), np.frombuffer(raw[16:], dtype=np.float32).reshape(rows, cols)))
            total = sum(b[1] for b in batch)
            remaining = deadline - time.monotonic()
            if total >= max_batch_rows or remaining <= 0 or len(batch) >= len(live):
                break
            waiting = [c for c in live if all(c is not b[0] for b in batch)]
            pending = wait(waiting, timeout=remaining)
            if not pending:
                break
        if not batch:
            continue
        x = np.concatenate([b[2] for b in batch])
        t = time.perf_counter()
        with torch.inference_mode():
            xt = torch.from_numpy(x).to(device, non_blocking=True)
            if use_half:
                xt = xt.half()
            y = model(xt).float().cpu().numpy()
        stats["gpu_sec"] += time.perf_counter() - t
        if y.ndim == 1:
            y = y[:, None]
        y = np.ascontiguousarray(y, dtype=np.float32)
        start = 0
        for conn, rows, _ in batch:
            part = y[start:start + rows]
            start += rows
            try:
                conn.send_bytes(np.asarray(part.shape, dtype=np.int64).tobytes() + part.tobytes())
            except (BrokenPipeError, OSError):
                if conn in live:
                    live.remove(conn)
        stats["batches"] += 1
        stats["requests"] += len(batch)
        stats["rows"] += len(x)
        if watch and time.monotonic() > next_check:
            next_check = time.monotonic() + 2.0
            if os.path.exists(watch) and os.path.getmtime(watch) != mtime:
                try:
                    model = _build(spec, spec_kwargs, device)
                    if use_half:
                        model = model.half()
                    mtime = os.path.getmtime(watch)
                    stats["reloads"] += 1
                except Exception:
                    pass  # keep serving the old model; retry later


class Server:
    def __init__(self, process, stats_conn):
        self.process = process
        self._stats = stats_conn

    def stats(self):
        self._stats.send("stats")
        return self._stats.recv()

    def stop(self):
        self.process.terminate()
        self.process.join(timeout=5)


def start_server(spec, n_clients, spec_kwargs=None, watch=None, max_batch_rows=4096, max_wait_ms=1.0,
                 device=None, path_extra=()):
    ctx = mp.get_context("spawn")
    pairs = [ctx.Pipe() for _ in range(n_clients)]
    stats_parent, stats_child = ctx.Pipe()
    process = ctx.Process(target=_serve, daemon=True,
                          args=([p[1] for p in pairs], spec, spec_kwargs, watch, max_batch_rows, max_wait_ms,
                                device, stats_child, list(path_extra)))
    process.start()
    for _, server_end in pairs:
        server_end.close()
    return Server(process, stats_parent), [Client(p[0]) for p in pairs]
