"""SQLite-backed prefix tree + trace table + content-addressed checkpoint blobs.

Layout under `<root>/<build_label>/`:
    index.sqlite          nodes, traces, forks, ckpts
    ckpt/ab/<sha1>.z      zlib-compressed checkpoint JSON (content addressed)

A node is a position in a game: (seed, character, ascension) plus the list of state-changing
requests played so far. Equal prefixes share nodes, so search trees and many traces cost little.
Several worker processes may write at once (WAL, busy timeout, INSERT OR IGNORE).
"""
import hashlib
import json
import os
import pathlib
import sqlite3
import time
import zlib

# Requests that change the game state (everything else is a read: get_state, get_map, ping...).
STATE_CHANGING = {"start_run", "action", "load_save", "set_draw_order", "set_player", "enter_room"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS roots (
    id INTEGER PRIMARY KEY, seed TEXT NOT NULL, character TEXT NOT NULL, ascension INTEGER NOT NULL,
    node INTEGER NOT NULL DEFAULT 0, UNIQUE (seed, character, ascension));
CREATE TABLE IF NOT EXISTS nodes (
    id INTEGER PRIMARY KEY, parent INTEGER NOT NULL, root INTEGER NOT NULL, depth INTEGER NOT NULL,
    action_h INTEGER NOT NULL, action TEXT NOT NULL,
    visits INTEGER NOT NULL DEFAULT 0, ends INTEGER NOT NULL DEFAULT 0,
    sum_score REAL NOT NULL DEFAULT 0, best_score REAL, worst_score REAL,
    decision TEXT,
    UNIQUE (parent, action_h));
CREATE INDEX IF NOT EXISTS nodes_root ON nodes (root, depth);
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY, root INTEGER NOT NULL, leaf INTEGER NOT NULL, source TEXT NOT NULL,
    policy_id TEXT, parent_trace INTEGER, parent_step INTEGER, n_actions INTEGER NOT NULL,
    replay_level TEXT NOT NULL DEFAULT 'full', resolved INTEGER NOT NULL DEFAULT 1,
    replayable INTEGER NOT NULL DEFAULT 1, score REAL, score_derived INTEGER NOT NULL DEFAULT 0,
    outcome TEXT, tags TEXT NOT NULL DEFAULT '', build_label TEXT, dll_prefix TEXT, created REAL);
CREATE INDEX IF NOT EXISTS traces_leaf ON traces (leaf);
CREATE TABLE IF NOT EXISTS forks (
    id INTEGER PRIMARY KEY, group_id TEXT, parent_node INTEGER NOT NULL, child_a INTEGER NOT NULL,
    child_b INTEGER NOT NULL, score_a REAL, score_b REAL, delta REAL, created REAL);
CREATE TABLE IF NOT EXISTS ckpts (
    node INTEGER PRIMARY KEY, kind TEXT NOT NULL, sha TEXT NOT NULL, size INTEGER NOT NULL,
    raw_size INTEGER NOT NULL, last_used REAL NOT NULL, pinned INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS ckpts_sha ON ckpts (sha);
CREATE TABLE IF NOT EXISTS memo (
    key TEXT PRIMARY KEY, value TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
"""


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if not any(w in k.lower() for w in ("time", "date", "build_id"))}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def state_key(save_json):
    """Hash of a save without wall-clock fields: equal game states give equal keys."""
    try:
        data = json.loads(save_json)
    except ValueError:
        return hashlib.sha1(save_json.encode("utf-8") if isinstance(save_json, str) else save_json).hexdigest()
    return hashlib.sha1(json.dumps(_clean(data), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def canon(request):
    """Canonical text of a request: the same request always gives the same string."""
    return json.dumps(request, sort_keys=True, separators=(",", ":"))


def action_hash(text):
    return int.from_bytes(hashlib.sha1(text.encode("utf-8")).digest()[:7], "big")  # fits sqlite int64


class Archive:
    def __init__(self, root, build_label, dll_prefix="", max_ckpt_bytes=20 * 1024 ** 3):
        self.build_label = build_label
        self.dll_prefix = dll_prefix
        self.max_ckpt_bytes = max_ckpt_bytes
        self.dir = pathlib.Path(root) / _safe(build_label)
        (self.dir / "ckpt").mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.dir / "index.sqlite"), timeout=60, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self._path_cache = {}

    def close(self):
        self.db.close()

    # ----- meta -----

    def get_meta(self, key, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", (key, str(value)))

    @property
    def resume_exact(self):
        """True once tools/archive_verify.py showed that load-save-then-continue equals live play on this
        build. Until then a resumed game is recorded with an explicit reload edge (its own subtree)."""
        return self.get_meta("resume_exact", "0") == "1"

    # ----- memoised outcomes (a fight from an identical checkpoint, policy and shuffle never runs twice) -----

    def memo_get(self, *key):
        k = json.dumps(key, sort_keys=True, default=str)
        row = self.db.execute("SELECT value FROM memo WHERE key=?", (k,)).fetchone()
        if row is None:
            return None
        self.db.execute("UPDATE memo SET hits = hits + 1 WHERE key=?", (k,))
        return json.loads(row[0])

    def memo_put(self, value, *key):
        k = json.dumps(key, sort_keys=True, default=str)
        self.db.execute("INSERT OR REPLACE INTO memo (key, value, created) VALUES (?,?,?)", (k, json.dumps(value), time.time()))

    # ----- tree -----

    def root(self, seed, character="Ironclad", ascension=0):
        """Id of the depth-0 node of a game (created on first use)."""
        row = self.db.execute("SELECT node FROM roots WHERE seed=? AND character=? AND ascension=?",
                              (seed, character, ascension)).fetchone()
        if row:
            return row[0]
        self.db.execute("INSERT OR IGNORE INTO roots (seed, character, ascension, node) VALUES (?,?,?,0)",
                        (seed, character, ascension))
        rid = self.db.execute("SELECT id FROM roots WHERE seed=? AND character=? AND ascension=?",
                              (seed, character, ascension)).fetchone()[0]
        self.db.execute("INSERT OR IGNORE INTO nodes (parent, root, depth, action_h, action) VALUES (0,?,0,?,'{}')", (rid, rid))
        node = self.db.execute("SELECT id FROM nodes WHERE root=? AND depth=0", (rid,)).fetchone()[0]
        self.db.execute("UPDATE roots SET node=? WHERE id=?", (node, rid))
        return node

    def child(self, parent, request, create=True):
        text = canon(request)
        h = action_hash(text)
        row = self.db.execute("SELECT id FROM nodes WHERE parent=? AND action_h=?", (parent, h)).fetchone()
        if row:
            return row[0]
        if not create:
            return None
        root, depth = self.db.execute("SELECT root, depth FROM nodes WHERE id=?", (parent,)).fetchone()
        self.db.execute("INSERT OR IGNORE INTO nodes (parent, root, depth, action_h, action) VALUES (?,?,?,?,?)",
                        (parent, root, depth + 1, h, text))
        return self.db.execute("SELECT id FROM nodes WHERE parent=? AND action_h=?", (parent, h)).fetchone()[0]

    def path(self, seed, requests, character="Ironclad", ascension=0, create=True):
        """Node ids along `requests` (state-changing requests after start_run): [root, n1, n2, ...]."""
        node = self.root(seed, character, ascension) if create else self._root_if_any(seed, character, ascension)
        if node is None:
            return []
        ids = [node]
        for request in requests:
            node = self.child(node, request, create)
            if node is None:
                break
            ids.append(node)
        return ids

    def _root_if_any(self, seed, character, ascension):
        row = self.db.execute("SELECT node FROM roots WHERE seed=? AND character=? AND ascension=?",
                              (seed, character, ascension)).fetchone()
        return row[0] if row else None

    def requests_of(self, node):
        """The request list that leads to `node` (walks parent links up to the root)."""
        out = []
        while node:
            row = self.db.execute("SELECT parent, action, depth FROM nodes WHERE id=?", (node,)).fetchone()
            if row is None or row[2] == 0:
                break
            out.append(json.loads(row[1]))
            node = row[0]
        out.reverse()
        return out

    def note_decision(self, node, decision):
        self.db.execute("UPDATE nodes SET decision=? WHERE id=? AND decision IS NULL", (decision, node))

    # ----- traces -----

    def record_trace(self, seed, requests, score=None, outcome=None, source="self", policy_id=None,
                     character="Ironclad", ascension=0, parent_trace=None, parent_step=None, tags=(),
                     replay_level="full", resolved=True, replayable=True, score_derived=False,
                     decisions=None):
        ids = self.path(seed, requests, character, ascension)
        leaf = ids[-1]
        self.db.execute("BEGIN IMMEDIATE")
        try:
            for node in ids[1:]:
                if score is None:
                    self.db.execute("UPDATE nodes SET visits = visits + 1 WHERE id=?", (node,))
                else:
                    self.db.execute(
                        "UPDATE nodes SET visits = visits + 1, sum_score = sum_score + ?, "
                        "best_score = MAX(COALESCE(best_score, ?), ?), worst_score = MIN(COALESCE(worst_score, ?), ?) "
                        "WHERE id=?", (score, score, score, score, score, node))
            if score is not None:
                self.db.execute("UPDATE nodes SET ends = ends + 1 WHERE id=?", (leaf,))
            cur = self.db.execute(
                "INSERT INTO traces (root, leaf, source, policy_id, parent_trace, parent_step, n_actions, replay_level, "
                "resolved, replayable, score, score_derived, outcome, tags, build_label, dll_prefix, created) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ids[0], leaf, source, policy_id, parent_trace, parent_step, len(requests), replay_level, int(resolved),
                 int(replayable), score, int(score_derived), json.dumps(outcome) if outcome is not None else None,
                 ",".join(tags), self.build_label, self.dll_prefix, time.time()))
            if decisions:
                for node, name in zip(ids[1:], decisions):
                    if name:
                        self.db.execute("UPDATE nodes SET decision=? WHERE id=? AND decision IS NULL", (name, node))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return cur.lastrowid, ids

    def add_fork(self, parent_node, child_a, child_b, score_a, score_b, group_id=None):
        self.db.execute("INSERT INTO forks (group_id, parent_node, child_a, child_b, score_a, score_b, delta, created) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (group_id, parent_node, child_a, child_b, score_a, score_b, score_b - score_a, time.time()))

    def children(self, node):
        """Children with statistics: the search's view of what was tried at `node`."""
        rows = self.db.execute("SELECT id, action, visits, ends, sum_score, best_score, worst_score FROM nodes WHERE parent=?",
                               (node,)).fetchall()
        return [{"node": r[0], "request": json.loads(r[1]), "visits": r[2], "ends": r[3],
                 "mean": (r[4] / r[3]) if r[3] else None, "best": r[5], "worst": r[6]} for r in rows]

    # ----- checkpoints -----

    def _blob_path(self, sha):
        return self.dir / "ckpt" / sha[:2] / f"{sha}.z"

    def put_checkpoint(self, node, save_json, kind="map", pinned=False):
        raw = save_json.encode("utf-8") if isinstance(save_json, str) else save_json
        packed = zlib.compress(raw, 6)
        sha = state_key(raw.decode("utf-8")) if kind == "map" else hashlib.sha1(raw).hexdigest()
        path = self._blob_path(sha)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_bytes(packed)
            os.replace(tmp, path)
        self.db.execute("INSERT OR REPLACE INTO ckpts (node, kind, sha, size, raw_size, last_used, pinned) VALUES (?,?,?,?,?,?,?)",
                        (node, kind, sha, len(packed), len(raw), time.time(), int(pinned)))
        return sha

    def has_checkpoint(self, node):
        return self.db.execute("SELECT 1 FROM ckpts WHERE node=?", (node,)).fetchone() is not None

    def checkpoint_sha(self, node):
        row = self.db.execute("SELECT sha FROM ckpts WHERE node=?", (node,)).fetchone()
        return row[0] if row else None

    def get_blob(self, sha):
        try:
            return zlib.decompress(self._blob_path(sha).read_bytes()).decode("utf-8")
        except (OSError, zlib.error):
            return None

    def get_checkpoint(self, node):
        row = self.db.execute("SELECT sha FROM ckpts WHERE node=?", (node,)).fetchone()
        if row is None:
            return None
        try:
            raw = zlib.decompress(self._blob_path(row[0]).read_bytes())
        except (OSError, zlib.error):
            self.db.execute("DELETE FROM ckpts WHERE node=?", (node,))
            return None
        self.db.execute("UPDATE ckpts SET last_used=? WHERE node=?", (time.time(), node))
        return raw.decode("utf-8")

    def best_checkpoint(self, seed, requests, character="Ironclad", ascension=0):
        """Longest stored prefix of `requests`: (depth, node, save_json, sha) or None."""
        ids = self.path(seed, requests, character, ascension, create=False)
        if len(ids) < 2:
            return None
        marks = ",".join("?" * len(ids))
        rows = {r[0] for r in self.db.execute(f"SELECT node FROM ckpts WHERE node IN ({marks})", ids)}
        for depth in range(len(ids) - 1, 0, -1):
            if ids[depth] in rows:
                save = self.get_checkpoint(ids[depth])
                if save is not None:
                    return depth, ids[depth], save, self.checkpoint_sha(ids[depth])
        return None

    def evict(self):
        """Drop least-recently-used unpinned checkpoints until under the size cap; returns bytes freed."""
        total = self.db.execute("SELECT COALESCE(SUM(size),0) FROM ckpts").fetchone()[0]
        freed = 0
        if total <= self.max_ckpt_bytes:
            return 0
        for node, sha, size in self.db.execute(
                "SELECT node, sha, size FROM ckpts WHERE pinned=0 ORDER BY last_used").fetchall():
            self.db.execute("DELETE FROM ckpts WHERE node=?", (node,))
            if not self.db.execute("SELECT 1 FROM ckpts WHERE sha=?", (sha,)).fetchone():
                try:
                    self._blob_path(sha).unlink()
                except OSError:
                    pass
            freed += size
            total -= size
            if total <= self.max_ckpt_bytes * 0.9:
                break
        return freed

    def stats(self):
        q = lambda sql: self.db.execute(sql).fetchone()[0]
        return {"roots": q("SELECT COUNT(*) FROM roots"), "nodes": q("SELECT COUNT(*) FROM nodes"),
                "traces": q("SELECT COUNT(*) FROM traces"), "ckpts": q("SELECT COUNT(*) FROM ckpts"),
                "ckpt_bytes": q("SELECT COALESCE(SUM(size),0) FROM ckpts"),
                "forks": q("SELECT COUNT(*) FROM forks"), "memo": q("SELECT COUNT(*) FROM memo")}


def _safe(name):
    return "".join(c if c.isalnum() or c in "._+-" else "_" for c in name)
