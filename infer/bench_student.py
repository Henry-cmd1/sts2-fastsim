"""CPU-side harness for the v11 student (entity transformer, AD 6x256 first): params, forward
(inference-server) and train-step throughput per batch size, fp32 vs autocast. On the GPU box run the
same script with --device cuda --dtype fp16 (V100 has no bf16). Prints rows/s so the numbers can be
compared with archive/shards.py loader speed (the trainer must not wait on data).

  python infer/bench_student.py --width 256 --depth 6 --batches 64,256,1024 --seconds 3
"""
import argparse
import time

import torch

import bench_models as models


def count(model):
    return sum(p.numel() for p in model.parameters())


def timed(fn, seconds):
    fn()  # warm-up
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        n += fn()
    return n / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--token-dim", type=int, default=32)
    ap.add_argument("--batches", default="64,256,1024")
    ap.add_argument("--seconds", type=float, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    model = models.transformer(tokens=a.tokens, token_dim=a.token_dim, width=a.width, depth=a.depth,
                               heads=a.heads, outputs=64).to(a.device)
    amp = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[a.dtype]
    print(f"params {count(model)/1e6:.2f} M  device {a.device}  dtype {a.dtype}  threads {torch.get_num_threads()}")
    opt = torch.optim.AdamW(model.parameters(), 1e-4)
    scaler = torch.amp.GradScaler(enabled=(a.dtype == "fp16" and a.device != "cpu"))
    for b in [int(x) for x in a.batches.split(",")]:
        x = torch.randn(b, a.tokens * a.token_dim, device=a.device)
        y = torch.randn(b, 64, device=a.device)

        def fwd():
            with torch.no_grad():
                if amp:
                    with torch.autocast(a.device, dtype=amp):
                        model(x)
                else:
                    model(x)
            return b

        def step():
            opt.zero_grad(set_to_none=True)
            if amp:
                with torch.autocast(a.device, dtype=amp):
                    loss = torch.nn.functional.mse_loss(model(x).float(), y)
            else:
                loss = torch.nn.functional.mse_loss(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            return b

        model.eval()
        f = timed(fwd, a.seconds)
        model.train()
        t = timed(step, a.seconds)
        print(f"batch {b:5d}: forward {f:9.0f} rows/s ({1000*b/f:7.1f} ms/batch)   train {t:8.0f} rows/s")


if __name__ == "__main__":
    main()
