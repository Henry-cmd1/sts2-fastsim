"""Measure batched GPU serving against per-worker CPU inference.

    python infer/bench_infer.py --clients 24 --requests 300 --rows 8 --model transformer

Reports rows/s, mean request latency, and the CPU seconds the WORKERS spent on inference (the
CPU the game runners get back).
"""
import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def model_kwargs(name):
    return {"mlp": {"features": 600, "hidden": 512, "layers": 3},
            "mlp_small": {"features": 600, "hidden": 256, "layers": 2},
            "mlp4x256": {"features": 600, "hidden": 256, "layers": 4},
            "transformer": {"tokens": 48, "token_dim": 32, "width": 128, "depth": 3},
            "student": {"tokens": 48, "token_dim": 32, "width": 256, "depth": 6, "heads": 8, "outputs": 64}}[name]


def in_dim(name):
    return 48 * 32 if name in ("transformer", "student") else 600


def local_worker(args):
    name, requests, rows, seed = args
    import torch
    torch.set_num_threads(1)
    import bench_models
    torch.manual_seed(0)
    fn = bench_models.transformer if name in ("transformer", "student") else bench_models.mlp
    model = fn(**model_kwargs(name)).eval()
    rng = np.random.default_rng(seed)
    cpu0, t0 = time.process_time(), time.perf_counter()
    with torch.inference_mode():
        for _ in range(requests):
            model(torch.from_numpy(rng.standard_normal((rows, in_dim(name)), dtype=np.float32)))
    return time.process_time() - cpu0, time.perf_counter() - t0


def server_worker(client, name, requests, rows, seed, out):
    rng = np.random.default_rng(seed)
    cpu0, t0 = time.process_time(), time.perf_counter()
    for _ in range(requests):
        client.predict(rng.standard_normal((rows, in_dim(name)), dtype=np.float32))
    out.put((time.process_time() - cpu0, time.perf_counter() - t0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", type=int, default=24)
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--model", default="transformer", choices=["mlp", "mlp_small", "mlp4x256", "transformer", "student"])
    parser.add_argument("--wait-ms", type=float, default=1.0)
    args = parser.parse_args()
    ctx = mp.get_context("spawn")
    total_rows = args.clients * args.requests * args.rows

    t = time.perf_counter()
    with ctx.Pool(args.clients) as pool:
        res = pool.map(local_worker, [(args.model, args.requests, args.rows, i) for i in range(args.clients)])
    local_wall = max(r[1] for r in res)  # slowest worker, excluding pool start-up and imports
    local = {"rows_per_sec": round(total_rows / local_wall), "worker_cpu_sec": round(sum(r[0] for r in res), 2),
             "mean_latency_ms": round(1000 * sum(r[1] for r in res) / (args.clients * args.requests), 3)}

    from batch_server import start_server
    fn = "bench_models:transformer" if args.model in ("transformer", "student") else "bench_models:mlp"
    server, clients = start_server(fn, args.clients, spec_kwargs=model_kwargs(args.model),
                                   max_wait_ms=args.wait_ms, path_extra=[str(HERE)])
    clients[0].predict(np.zeros((1, in_dim(args.model)), dtype=np.float32))  # warm up
    out = ctx.Queue()
    procs = [ctx.Process(target=server_worker, args=(c, args.model, args.requests, args.rows, i, out))
             for i, c in enumerate(clients)]
    t = time.perf_counter()
    for p in procs:
        p.start()
    res = [out.get() for _ in procs]
    served_wall = max(r[1] for r in res)
    for p in procs:
        p.join()
    stats = server.stats()
    server.stop()
    served = {"rows_per_sec": round(total_rows / served_wall), "worker_cpu_sec": round(sum(r[0] for r in res), 2),
              "mean_latency_ms": round(1000 * sum(r[1] for r in res) / (args.clients * args.requests), 3),
              "mean_batch_rows": round(stats["rows"] / max(1, stats["batches"]), 1),
              "server_forward_sec": round(stats["gpu_sec"], 2), "device": stats["device"]}
    print(json.dumps({"model": args.model, "clients": args.clients, "rows_per_request": args.rows,
                      "local_cpu": local, "served": served,
                      "speedup_rows_per_sec": round(served["rows_per_sec"] / local["rows_per_sec"], 2)}, indent=1))


if __name__ == "__main__":
    main()
