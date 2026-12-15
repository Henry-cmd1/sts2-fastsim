"""Columnar decision shards: memory-mapped numpy columns, ragged lists as (offsets, values).

A shard is a directory of `.npy` files plus `meta.json`. Reading is `np.load(mmap_mode="r")`: no parsing,
no copying until a batch is gathered. Only game facts live here (ids, HP, counts); features are built
by each model from these, so old games stay usable when the encoding changes.

    writer = ShardWriter("archive/decisions", scalar_cols={"hp": "i2", "floor": "i1"}, ragged_cols={"deck": "i4"})
    writer.add({"hp": 50, "floor": 3}, {"deck": [12, 12, 40]})
    writer.close()
    ds = ShardDataset("archive/decisions")
    batch = ds.batch(np.array([...]))          # dict of numpy arrays; ragged cols as (values, offsets)
"""
import json
import pathlib
import queue
import threading

import numpy as np


class Vocab:
    """Stable string -> int ids, append-only, shared by all shards of an archive (vocab.json)."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.ids = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"": 0}
        self.dirty = False

    def __call__(self, name):
        name = name or ""
        got = self.ids.get(name)
        if got is None:
            got = self.ids[name] = len(self.ids)
            self.dirty = True
        return got

    def save(self):
        if self.dirty:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.ids), encoding="utf-8")
            tmp.replace(self.path)
            self.dirty = False


class ShardWriter:
    def __init__(self, root, scalar_cols, ragged_cols, shard_rows=65536, prefix="s"):
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.scalar_cols, self.ragged_cols = dict(scalar_cols), dict(ragged_cols)
        self.shard_rows, self.prefix = shard_rows, prefix
        self._reset()
        self.count = len(list(self.root.glob(f"{prefix}*/meta.json")))

    def _reset(self):
        self.scalars = {k: [] for k in self.scalar_cols}
        self.ragged = {k: [] for k in self.ragged_cols}
        self.rows = 0

    def add(self, scalars, ragged=None):
        ragged = ragged or {}
        for k in self.scalar_cols:
            self.scalars[k].append(scalars.get(k, 0))
        for k in self.ragged_cols:
            self.ragged[k].append(ragged.get(k, ()))
        self.rows += 1
        if self.rows >= self.shard_rows:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        self.count += 1
        tmp = self.root / f".{self.prefix}{self.count:06d}.tmp"
        tmp.mkdir(exist_ok=True)
        for k, dtype in self.scalar_cols.items():
            np.save(tmp / f"{k}.npy", np.asarray(self.scalars[k], dtype=dtype))
        for k, dtype in self.ragged_cols.items():
            lists = self.ragged[k]
            offsets = np.zeros(len(lists) + 1, dtype=np.int64)
            np.cumsum([len(x) for x in lists], out=offsets[1:])
            values = np.fromiter((v for x in lists for v in x), dtype=dtype, count=int(offsets[-1]))
            np.save(tmp / f"{k}.values.npy", values)
            np.save(tmp / f"{k}.offsets.npy", offsets)
        (tmp / "meta.json").write_text(json.dumps({"rows": self.rows, "scalar": self.scalar_cols,
                                                   "ragged": self.ragged_cols}), encoding="utf-8")
        tmp.rename(self.root / f"{self.prefix}{self.count:06d}")
        self._reset()

    def close(self):
        self.flush()


class ShardDataset:
    """All shards under a directory, as one logical table (memory-mapped)."""

    def __init__(self, root, prefix="s"):
        self.shards = []
        for d in sorted(pathlib.Path(root).glob(f"{prefix}*")):
            meta_path = d / "meta.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cols = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in meta["scalar"]}
            rag = {k: (np.load(d / f"{k}.values.npy", mmap_mode="r"), np.load(d / f"{k}.offsets.npy", mmap_mode="r"))
                   for k in meta["ragged"]}
            self.shards.append((meta["rows"], cols, rag))
        self.starts = np.cumsum([0] + [s[0] for s in self.shards])
        self.rows = int(self.starts[-1])

    def __len__(self):
        return self.rows

    def batch(self, idx):
        """Rows `idx` (global row numbers, any order). Scalars -> arrays; ragged -> (values, offsets)."""
        idx = np.asarray(idx)
        shard_of = np.searchsorted(self.starts, idx, side="right") - 1
        names = list(self.shards[0][1]) if self.shards else []
        rnames = list(self.shards[0][2]) if self.shards else []
        out = {k: np.empty(len(idx), dtype=self.shards[0][1][k].dtype) for k in names}
        ragged_parts = {k: [None] * len(idx) for k in rnames}
        for s in np.unique(shard_of):
            sel = np.flatnonzero(shard_of == s)
            local = idx[sel] - self.starts[s]
            _, cols, rag = self.shards[s]
            for k in names:
                out[k][sel] = cols[k][local]
            for k in rnames:
                values, offsets = rag[k]
                for pos, row in zip(sel, local):
                    ragged_parts[k][pos] = values[offsets[row]:offsets[row + 1]]
        for k in rnames:
            lengths = np.fromiter((len(x) for x in ragged_parts[k]), dtype=np.int64, count=len(idx))
            offsets = np.zeros(len(idx) + 1, dtype=np.int64)
            np.cumsum(lengths, out=offsets[1:])
            values = np.concatenate(ragged_parts[k]) if len(idx) else np.zeros(0)
            out[k] = (values, offsets)
        return out


def prefetch_batches(dataset, batch_size, steps, seed=0, weights=None, device=None, depth=4):
    """Background thread that gathers random batches and (with torch + CUDA) uploads them pinned and non-blocking."""
    q = queue.Queue(depth)
    rng = np.random.default_rng(seed)
    p = None if weights is None else np.asarray(weights, dtype=np.float64) / np.sum(weights)

    def work():
        try:
            for _ in range(steps):
                idx = np.sort(rng.choice(len(dataset), batch_size, p=p))
                batch = dataset.batch(idx)
                if device is not None:
                    import torch
                    moved = {}
                    for k, v in batch.items():
                        if isinstance(v, tuple):
                            moved[k] = tuple(torch.from_numpy(np.ascontiguousarray(a)).pin_memory().to(device, non_blocking=True) for a in v)
                        else:
                            moved[k] = torch.from_numpy(np.ascontiguousarray(v)).pin_memory().to(device, non_blocking=True)
                    batch = moved
                q.put(batch)
        finally:
            q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        yield item
