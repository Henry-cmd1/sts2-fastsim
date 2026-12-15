"""Fight starts from a spec (human-deck transplant test): deck, relics, HP, potions, encounter -> combat_play.

    spec = {"seed": "TX0001", "ascension": 0, "character": "Ironclad",
            "deck": ["STRIKE_IRONCLAD", ...], "relics": ["BURNING_BLOOD", ...], "potions": [...],
            "hp": 60, "max_hp": 80, "gold": 100, "encounter": "KNOWLEDGE_DEMON_BOSS", "room": "combat",
            "template": "<path to an act-2 gym save json>"}      # template optional, see below
    state = build_fight(runner, spec)          # runner = fast runner (FASTSIM pool or Runner)
    save  = build_fight(runner, spec, save_path="x.json")   # also writes a checkpoint (room start is not saveable!)

How: start_run (or load_save of `template`, which sets the act, e.g. an Act-2 save so enemies get act-2
scaling and the Act-2 boss pool applies), then `set_player` (hp, max_hp, gold, relics, deck, potions) and
`enter_room` (type + encounter). All three commands exist in the runner already. A fight start cannot be
saved (loads land on the map before the room), so keep the *spec* as the checkpoint: building a fight
from a spec costs one start_run/load_save + 2 requests (~10-20 ms warm) and is deterministic in the seed.

Known gaps (to check on the the training PC with tools/fightspec_probe.py): card upgrades and enchantments are not part
of set_player's `deck` (ids only); ids must match ModelDb ids (Codex names need a mapping table);
the act index comes from the template save, not from the spec.
"""
import json
import pathlib


def build_requests(spec, template_json=None):
    reqs = []
    if template_json is not None:
        reqs.append({"cmd": "load_save", "json": template_json})
    else:
        reqs.append({"cmd": "start_run", "character": spec.get("character", "Ironclad"),
                     "ascension": spec.get("ascension", 0), "seed": spec["seed"]})
    # deck_upgraded (0/1 per deck entry) is passed through; a runner patched with upgrade support uses it,
    # the current one ignores unknown fields (so decks are built un-upgraded until that patch exists).
    player = {k: spec[k] for k in ("hp", "max_hp", "gold", "relics", "deck", "potions", "deck_upgraded") if k in spec}
    if player:
        reqs.append({"cmd": "set_player", **player})
    reqs.append({"cmd": "enter_room", "type": spec.get("room", "combat"), "encounter": spec["encounter"]})
    if spec.get("draw_order"):
        reqs.append({"cmd": "set_draw_order", "cards": spec["draw_order"]})
    return reqs


def build_fight(runner, spec, template_json=None, batch=False):
    """Returns the combat state, or the first error response."""
    if template_json is None and spec.get("template"):
        template_json = pathlib.Path(spec["template"]).read_text(encoding="utf-8")
    reqs = build_requests(spec, template_json)
    if batch:
        return runner.send({"cmd": "batch", "requests": reqs})
    state = None
    for request in reqs:
        state = runner.send(request)
        if state.get("type") == "error":
            return state
    return state
