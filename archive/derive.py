"""Derive decision rows from replayed games (game facts only, no model features).

`extract_row(state, request, vocab)` turns one decision (the state the policy saw and the request it
answered with) into scalar columns plus three ragged id lists: deck, relics and options. Ids come from
the shared append-only `Vocab`, so shards written today stay valid for any later encoding.

`derive_game(...)` replays a recorded request list on a runner (resuming from the checkpoint cache when
possible) and writes one row per decision.
"""
from .shards import ShardWriter, Vocab

SCALARS = {"trace": "i4", "step": "i4", "act": "i1", "floor": "i1", "decision": "i2", "room": "i2", "hp": "i2",
           "max_hp": "i2", "gold": "i2", "energy": "i1", "potions": "i1", "n_options": "i2", "chosen": "i2",
           "action": "i2", "enemy_set": "i4"}
RAGGED = {"deck": "i4", "relics": "i2", "options": "i4"}


def card_id(card, vocab):
    name = card.get("id") or card.get("name") or ""
    return vocab(name.rstrip("+")) * 2 + int(bool(card.get("upgraded")) or (card.get("name") or "").endswith("+"))


def options_of(state):
    """(list of option dicts, key of the request argument that picks one)."""
    decision = state.get("decision")
    if decision == "combat_play":
        return state.get("hand") or [], "card_index"
    if decision in ("card_reward", "shop"):
        return state.get("cards") or [], "card_index"
    if decision == "map_select":
        return state.get("choices") or [], "map"
    if decision in ("event_choice", "rest_site"):
        return state.get("options") or [], "option_index"
    if decision in ("card_select", "bundle_select"):
        return state.get("cards") or state.get("bundles") or [], "indices"
    return [], None


def chosen_index(options, key, request):
    args = (request or {}).get("args") or {}
    if key == "map":
        for i, o in enumerate(options):
            if o.get("col") == args.get("col") and o.get("row") == args.get("row"):
                return i
        return -1
    if key == "indices":
        first = str(args.get("indices", "")).split(",")[0]
        return int(first) if first.isdigit() else -1
    if key in args:
        for i, o in enumerate(options):
            if o.get("index", i) == args[key]:
                return i
    return -1


def extract_row(state, request, vocab, trace=0, step=0):
    player = state.get("player") or {}
    ctx = state.get("context") or {}
    options, key = options_of(state)
    enemies = sorted(e.get("name", "") for e in state.get("enemies") or [])
    scalars = {"trace": trace, "step": step, "act": ctx.get("act") or 0, "floor": ctx.get("floor") or 0,
               "decision": vocab(state.get("decision")), "room": vocab(ctx.get("room_type")),
               "hp": player.get("hp", 0), "max_hp": player.get("max_hp", 0), "gold": player.get("gold", 0),
               "energy": state.get("energy") or 0, "potions": len(player.get("potions") or []),
               "n_options": len(options), "chosen": chosen_index(options, key, request),
               "action": vocab((request or {}).get("action") or (request or {}).get("cmd")),
               "enemy_set": vocab("+".join(enemies)) if enemies else 0}
    ragged = {"deck": [card_id(c, vocab) for c in player.get("deck") or []],
              "relics": [vocab("RELIC:" + (r.get("id") or r.get("name") or "")) for r in player.get("relics") or []],
              "options": [vocab((o.get("id") or o.get("name") or o.get("title") or o.get("type") or "")) * 2
                          + int(bool(o.get("upgraded"))) for o in options]}
    return scalars, ragged


def new_writer(root, vocab_path=None, **kw):
    import pathlib
    root = pathlib.Path(root)
    return ShardWriter(root, SCALARS, RAGGED, **kw), Vocab(vocab_path or root / "vocab.json")


def derive_game(runner, archive, seed, requests, writer, vocab, trace_id=0, character="Ironclad", ascension=0,
                from_step=0):
    """Replay `requests` and write a row for every decision (state before each state-changing request).

    A whole game is replayed from the start (every decision needs its state). `from_step > 0` resumes
    from the checkpoint cache and only writes rows from the stored depth on: used to extend a branch whose
    parent trace was already derived.
    """
    from .session import resume
    if from_step:
        state, depth = resume(archive, runner, seed, requests[:from_step], character, ascension)
        if depth < from_step:
            for request in requests[depth:from_step]:
                state = runner.send(request)
            depth = from_step
    else:
        state = runner.send({"cmd": "start_run", "character": character, "ascension": ascension, "seed": seed})
        depth = 0
    rows = 0
    for step in range(depth, len(requests)):
        request = requests[step]
        scalars, ragged = extract_row(state, request, vocab, trace_id, step)
        writer.add(scalars, ragged)
        rows += 1
        state = runner.send(request)
    return rows
