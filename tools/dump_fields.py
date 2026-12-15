"""Dump instance-field names/types (depth 3) under SaveManager._instance and every static whose name
mentions Progress/SaveManager/Discover/Unlock, after one gym fight in a fresh fast runner.

    python tools/dump_fields.py --main <slay-the-spire-2-ai> [--save GQ....json] [--depth 3]
"""
import argparse
import json
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from verify import Runner, fast_dir, fight_requests  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
KEYWORDS = ("progress", "savemanager", "discover", "unlock", "profile")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", required=True)
    ap.add_argument("--save", default=None)
    ap.add_argument("--depth", type=int, default=3)
    args = ap.parse_args()
    main_root = pathlib.Path(args.main).expanduser().resolve()
    sys.path.insert(0, str(main_root / "simulator"))
    gym = main_root / ".data/gym/saves"
    save = gym / args.save if args.save else sorted(gym.glob("*.json"))[0]
    work = pathlib.Path(tempfile.mkdtemp(prefix="fastsim_dump_"))
    r = Runner(fast_dir(), {"STS2_QUIET": "1"})
    out = {"save": save.name, "targets": {}}
    try:
        fight_requests(r, save.read_text(encoding="utf-8"), 11, end_path=work / "e.json")
        statics = r.send({"cmd": "static_digest"})["fields"]
        targets = [k for k in statics if any(w in k.lower() for w in KEYWORDS) and "+<>" not in k]
        if not any(k.endswith("SaveManager::_instance") for k in targets):
            targets.insert(0, "MegaCrit.Sts2.Core.Saves.SaveManager::_instance")
        for key in targets:
            type_name, field = key.split("::", 1)
            field = field.split(":", 1)[0]
            resp = r.send({"cmd": "field_types", "type": type_name, "field": field, "depth": args.depth})
            out["targets"][key] = resp.get("rows") or resp.get("message")
            rows = resp.get("rows")
            print(f"\n== {key}: {len(rows) if rows else resp.get('message')}")
            for row in (rows or [])[:150]:
                print("  ", row)
    finally:
        r.close()
    path = REPO / ".reports" / f"dump_fields_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nreport: {path}")


if __name__ == "__main__":
    main()
