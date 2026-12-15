"""Probe the human-deck transplant path on the real runner: build fights from specs in a JSONL file
(one spec per line, see archive/fightspec.py) and report whether each reaches combat_play, plus what
the runner thinks the deck/relics/HP are. Without --specs it builds a tiny built-in spec to test the commands.

  python tools/fightspec_probe.py --main <main repo> [--specs specs.jsonl] [--template <act2 gym save>]
Writes .reports/fightspec_probe.json."""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import verify  # noqa: E402
from archive.fightspec import build_fight  # noqa: E402

BUILTIN = {"seed": "TXPROBE1", "deck": ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH"],
           "relics": ["BURNING_BLOOD"], "hp": 70, "max_hp": 80, "encounter": "SHRINKER_BEETLE_WEAK"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", required=True)
    ap.add_argument("--specs")
    ap.add_argument("--template")
    a = ap.parse_args()
    sys.path.insert(0, str(pathlib.Path(a.main) / "simulator"))
    specs = [json.loads(l) for l in pathlib.Path(a.specs).read_text(encoding="utf-8").splitlines() if l.strip()] \
        if a.specs else [BUILTIN]
    template = pathlib.Path(a.template).read_text(encoding="utf-8") if a.template else None
    runner = verify.Runner(verify.fast_dir(), env={"STS2_QUIET": "1"})
    out = []
    for spec in specs:
        state = build_fight(runner, spec, template_json=template)
        out.append({"spec": {k: spec[k] for k in ("seed", "encounter") if k in spec},
                    "decision": state.get("decision"), "type": state.get("type"),
                    "message": state.get("message"), "player": state.get("player"),
                    "hand": [c.get("id") or c.get("name") for c in state.get("hand", [])][:12]})
        print(out[-1]["spec"], "->", out[-1]["decision"] or out[-1]["message"])
    runner.close()
    pathlib.Path(".reports").mkdir(exist_ok=True)
    pathlib.Path(".reports/fightspec_probe.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
