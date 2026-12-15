"""Why does a reused fast runner play the same saved fight differently the second time?

For each gym save: one fresh fast runner plays the fight twice (same shuffle). Prints where the two
plays first differ, the run-state fields that differ right after the 1st vs 2nd load_save, and the
static fields changed by fight 1. Also compares the end-of-fight whole-run save of a fight loaded
from the save JSON vs one loaded through a mem: checkpoint (each in its own fresh process).

    python tools/fight_diag.py --main <slay-the-spire-2-ai> --saves GQ287215007_2_5.json [...] [--auto 3]
"""
import argparse
import json
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verify  # noqa: E402
from verify import Runner, fast_dir, first_difference, fight_requests  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
_saved_texts = []
_orig_end_save = verify.end_save


def _keeping_end_save(runner, path):
    saved = runner.send({"cmd": "write_continue_save", "path": str(path)})
    if not saved.get("success"):
        _saved_texts.append(None)
        return None
    text = pathlib.Path(path).read_text(encoding="utf-8")
    _saved_texts.append(text)
    pathlib.Path(path).unlink(missing_ok=True)
    return verify.normalized_save(text)


verify.end_save = _keeping_end_save


def json_diff(a, b, path="", out=None, limit=40):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((f"{path}.{k}", a.get(k, "<missing>") if k in a else "<missing>",
                            b.get(k, "<missing>") if k in b else "<missing>"))
            else:
                json_diff(a[k], b[k], f"{path}.{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((f"{path}.len", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            json_diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        out.append((path, a, b))
    return out


def short(v, n=160):
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n] + "..."


def card_listing(prompt):
    """Every card-like list in a prompt response, flattened to index/id/name/upgraded and any id fields."""
    rows = []

    def walk(value, path):
        if isinstance(value, list) and value and all(isinstance(x, dict) for x in value) and \
                any(("name" in x or "id" in x) for x in value):
            for i, x in enumerate(value):
                row = {"list": path, "pos": i}
                for k, v in x.items():
                    if k in ("index", "id", "name", "upgraded", "cost", "type") or "id" in k.lower():
                        row[k] = v
                rows.append(row)
        elif isinstance(value, dict):
            for k, v in value.items():
                if k != "player" or path == "":
                    walk(v, f"{path}.{k}")

    walk({k: v for k, v in prompt.items() if k != "player"}, "")
    return rows


class Recording:
    """Wraps a Runner and keeps every response, so two plays can be compared field by field."""

    def __init__(self, runner):
        self.runner, self.responses = runner, []

    def send(self, request):
        state = self.runner.send(request)
        self.responses.append(state)
        return state


def warm_twice(fast, env, name, save_json, shuffle, work):
    r = Runner(fast, env)
    try:
        s0 = r.send({"cmd": "static_digest"})["fields"]
        r.send({"cmd": "load_save", "json": save_json})
        rs1 = r.send({"cmd": "runstate_digest"})["fields"]
        _saved_texts.clear()
        rec1 = Recording(r)
        h1, req1, _ = fight_requests(rec1, save_json, shuffle, end_path=work / "e1.json")
        s1 = r.send({"cmd": "static_digest"})["fields"]
        r.send({"cmd": "load_save", "json": save_json})
        rs2 = r.send({"cmd": "runstate_digest"})["fields"]
        rec2 = Recording(r)
        h2, req2, _ = fight_requests(rec2, save_json, shuffle, end_path=work / "e2.json")
        s2 = r.send({"cmd": "static_digest"})["fields"]
        ends = list(_saved_texts)
    finally:
        r.close()
    d = first_difference(h1, h2)
    print(f"\n== {name} shuffle {shuffle}: steps {len(h1)}/{len(h2)}, 2nd play first differs at {d}")
    if d is not None and d - 1 < min(len(req1), len(req2)) and d >= 1:
        print("   request before divergence:", short(req1[d - 1]), "|", short(req2[d - 1]))
    prompts = []
    if d is not None and 1 <= d <= min(len(rec1.responses), len(rec2.responses)):
        # the prompt both plays answered with the same request: what list did each show?
        for label, rec in (("play1", rec1), ("play2", rec2)):
            prompt = rec.responses[d - 1]
            listing = card_listing(prompt)
            prompts.append({"play": label, "decision": prompt.get("decision"), "cards": listing,
                            "other_keys": sorted(k for k in prompt if k not in ("player", "cards"))})
            print(f"   {label} prompt before divergence: decision={prompt.get('decision')}, {len(listing)} cards listed")
            for row in listing:
                print("       ", json.dumps(row, ensure_ascii=False)[:200])
    response_diff = []
    if d is not None and d < min(len(rec1.responses), len(rec2.responses)):
        response_diff = json_diff(rec1.responses[d], rec2.responses[d])
        print(f"   response fields differing at step {d}:")
        for p, a, b in response_diff[:25]:
            print("     ", p, short(a, 100), "->", short(b, 100))
    end_diff = []
    if len(ends) == 2 and all(ends):
        end_diff = json_diff(json.loads(ends[0]), json.loads(ends[1]))
        print(f"   end-of-fight whole-run save fields differing (play 1 vs 2): {len(end_diff)}")
        for p, a, b in end_diff[:25]:
            print("     ", p, short(a, 100), "->", short(b, 100))
    rs = {k: (rs1.get(k), rs2.get(k)) for k in sorted(set(rs1) | set(rs2)) if rs1.get(k) != rs2.get(k)}
    print(f"   run-state fields differing right after 1st vs 2nd load_save: {len(rs)}")
    for k, v in list(rs.items())[:40]:
        print("     ", k, short(v[0], 80), "->", short(v[1], 80))
    st = {k: {"before": s0.get(k), "after_fight1": s1.get(k), "after_fight2": s2.get(k)}
          for k in sorted(set(s0) | set(s1) | set(s2)) if not (s0.get(k) == s1.get(k) == s2.get(k))}
    noise = [k for k in st if "RuntimeType{" in json.dumps(st[k])]
    real = {k: v for k, v in st.items() if k not in noise}
    print(f"   static fields changed (excl. RuntimeType cache noise {len(noise)}): {len(real)}")
    for k, v in list(real.items())[:60]:
        print("     ", k, short(v, 220))
    return {"save": name, "shuffle": shuffle, "first_diff": d, "runstate_diff_after_load": rs,
            "prompts_before_divergence": prompts,
            "response_diff": [[p, a, b] for p, a, b in response_diff],
            "end_save_diff": [[p, a, b] for p, a, b in end_diff],
            "statics_changed": real, "statics_noise": len(noise)}


def mem_vs_file(fast, env, name, save_json, shuffle, work):
    _saved_texts.clear()
    r = Runner(fast, env)
    try:
        ha, _, _ = fight_requests(r, save_json, shuffle, end_path=work / "fa.json")
    finally:
        r.close()
    r = Runner(fast, env)
    try:
        r.send({"cmd": "load_save", "json": save_json})
        r.send({"cmd": "write_continue_save", "path": "mem:v"})
        hb, _, _ = fight_requests(r, None, shuffle, path="mem:v", end_path=work / "fb.json")
    finally:
        r.close()
    d = first_difference(ha, hb)
    texts = list(_saved_texts)
    print(f"\n== mem vs file {name}: steps {len(ha)}/{len(hb)}, first differs at {d}; end saves {len(texts)}")
    diffs = []
    if len(texts) == 2 and all(texts):
        diffs = json_diff(json.loads(texts[0]), json.loads(texts[1]))
        for p, a, b in diffs[:30]:
            print("     ", p, short(a, 90), "->", short(b, 90))
    return {"save": name, "first_diff": d, "end_save_diff": [[p, a, b] for p, a, b in diffs]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", required=True)
    ap.add_argument("--saves", nargs="*", default=[])
    ap.add_argument("--auto", type=int, default=0, help="also take N failing saves from the newest verify report")
    ap.add_argument("--shuffle", type=int, default=11)
    args = ap.parse_args()
    main_root = pathlib.Path(args.main).expanduser().resolve()
    sys.path.insert(0, str(main_root / "simulator"))
    gym = main_root / ".data/gym/saves"
    names = list(args.saves)
    if args.auto:
        reports = sorted((REPO / ".reports").glob("verify_*.json"))
        for rep in reversed(reports):
            data = json.loads(rep.read_text(encoding="utf-8"))
            rows = (data.get("fights") or {}).get("results") or []
            for row in rows:
                if row.get("warm_twice") is not None and (gym / row["save"]).is_file() and row["save"] not in names:
                    names.append(row["save"])
                if len(names) >= len(args.saves) + args.auto:
                    break
            if rows:
                break
    fast = fast_dir()
    env = {"STS2_QUIET": "1"}
    work = pathlib.Path(tempfile.mkdtemp(prefix="fastsim_fightdiag_"))
    out = {"warm_twice": [], "mem_vs_file": []}
    for n in names:
        p = gym / n
        if not p.is_file():
            print(f"skip {n}: not in {gym}")
            continue
        save_json = p.read_text(encoding="utf-8")
        out["warm_twice"].append(warm_twice(fast, env, n, save_json, args.shuffle, work))
        out["mem_vs_file"].append(mem_vs_file(fast, env, n, save_json, args.shuffle, work))
    (REPO / ".reports").mkdir(exist_ok=True)
    path = REPO / ".reports" / f"fight_diag_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"\nreport: {path}")


if __name__ == "__main__":
    main()
