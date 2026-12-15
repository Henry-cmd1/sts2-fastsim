"""Two-turn lookahead with an expected draw pile (v12_search.md "Layer 1", bench-only mode).

Wraps turn_planner.rank_turn. For the top-3 first plays of this turn: build the planner's best end-of-turn line
(T*), subtract the planner's own "rest of the fight" term for it, apply the enemies' displayed attack to get HP after
the enemy turn, then average over K sampled next hands (hypergeometric draws from the known draw-pile composition,
reshuffling the rest of the deck when the pile is short) the planner's value of the best next-turn line (which does
include the rest-of-fight term). Value(a) = V_now(T*) + mean_k V_next(hand_k). The other plays keep their one-ply
score but never outrank the three refined ones; the refined three are rescaled to rank_turn's units
((value - best) / ESTIMATE_SCALE). Uses ONLY information a player has: composition of the pile, displayed intents
(assumed to repeat next turn), no draw order, no enemy RNG.

    import lookahead; lookahead.install(k=16, seed=1)      # patches turn_planner.rank_turn in this process
    lookahead.bind(agent)                                   # (optional) agent whose pile tracker gives the discard

Falls back to the one-ply scores on any error (counted in lookahead.STATS['errors'])."""
import random
import threading
from collections import Counter

STATS = {"calls": 0, "refined": 0, "errors": 0, "incomplete_cards": 0, "last_error": None}
_tls = threading.local()


def bind(agent):
    """Make `agent`'s pile tracker (discard estimate) available to rank_turn calls made from this thread."""
    _tls.agent = agent


def wrap_decide(agent, enabled=True):
    """Bind the agent around its decide() so every rank_turn call sees the right tracker; `enabled=False` makes
    the (installed) lookahead a no-op for this agent, so one process can run the one-ply baseline and the lookahead."""
    original = agent.decide

    def decide(state, rng):
        bind(agent)
        _tls.enabled = enabled
        return original(state, rng)
    agent.decide = decide
    return agent


def install(k=16, seed=1, top=3, depth_next=6):
    import turn_planner as tp
    if getattr(tp, "_lookahead_installed", False):
        return
    original = tp.rank_turn
    rng = random.Random(seed)

    def rank_turn(state, actions, p=tp.DEFAULTS):
        base = original(state, actions, p)
        if not getattr(_tls, "enabled", True):
            return base
        STATS["calls"] += 1
        try:
            return refine(tp, state, actions, base, p, k, rng, top, depth_next)
        except Exception as error:      # never break play: fall back to one-ply
            STATS["errors"] += 1
            STATS["last_error"] = repr(error)[:200]
            return base

    tp.rank_turn = rank_turn
    tp._lookahead_installed = True


# ----- pieces -----

def plays(tp, hand, enemies, used=frozenset()):
    out = []
    for card in hand:
        if card["index"] in used or not card.get("can_play", True):
            continue
        if card.get("target_type") == "AnyEnemy":
            out += [(card, e["index"]) for e in enemies]
        else:
            out.append((card, None))
    return out


def best_line(tp, start, hand, enemies, hp, p, iterations=5, width=10, first=None):
    """The planner's own beam over plays; returns (value, Turn) of the best reachable end-of-turn state."""
    indices = {e["index"]: i for i, e in enumerate(enemies)}
    pl = plays(tp, hand, enemies)
    beam = [first if first is not None else start]
    best_turn = beam[0]
    best = tp.outcome(best_turn, start, enemies, hp, p)
    seen = {best_turn}
    for _ in range(iterations):
        expanded = []
        for turn in beam:
            if not any(turn.health):
                continue
            for card, target in pl:
                t = indices.get(target) if target is not None else None
                nxt = tp.advance(turn, card, t, enemies, p)
                if nxt is not None and nxt not in seen:
                    seen.add(nxt)
                    value = tp.outcome(nxt, start, enemies, hp, p)
                    expanded.append((value, nxt))
                    if value > best:
                        best, best_turn = value, nxt
        if not expanded:
            break
        beam = [t for _, t in sorted(expanded, key=lambda x: x[0], reverse=True)[:width]]
    return best, best_turn


def start_turn(tp, state):
    enemies = state["enemies"]
    n = len(enemies)
    return tp.Turn(state["energy"], state["player"]["block"], tuple(e["hp"] for e in enemies),
                   tuple(e["block"] for e in enemies), (False,) * n, (False,) * n, frozenset())


def incoming(tp, turn, enemies):
    return sum(int(tp.incoming_damage(e) * (0.75 if turn.weak[i] else 1))
               for i, e in enumerate(enemies) if turn.health[i] > 0)


def templates(state):
    """name -> card dict usable by advance(): hand cards (complete) first, then deck entries."""
    out = {}
    for card in list(state.get("hand") or []) + list((state.get("player") or {}).get("deck") or []):
        name = card.get("name")
        if name and name not in out:
            out[name] = card
    return out


def draw_pile_cards(state, hand_names, rng_unused=None):
    """Names believed to be in the draw pile: deck - hand - discard estimate (tracker), else the pool."""
    deck = [c.get("name") for c in (state.get("player") or {}).get("deck") or [] if c.get("name")]
    pool = Counter(deck) - Counter(hand_names)
    agent = getattr(_tls, "agent", None)
    tracker = getattr(agent, "_pt", None) if agent is not None else None
    draw_n = state.get("draw_pile_count")
    if tracker is not None and getattr(tracker, "discard", None) is not None:
        pile = pool - Counter(tracker.discard)
        if draw_n is None or sum(pile.values()) == draw_n:
            return list(pile.elements()), list((pool - pile).elements())
    # no usable tracker: the pile is a size-draw_n subset of the pool; treat the pool as the sampling universe
    return list(pool.elements()), []


def sample_hand(pile, rest, size, rng):
    pile = list(pile)
    rng.shuffle(pile)
    hand = pile[:size]
    if len(hand) < size:                     # reshuffle: the discard (and the rest) refills the pile
        extra = list(rest)
        rng.shuffle(extra)
        hand += extra[:size - len(hand)]
    return hand


def next_hand_cards(names, tpl):
    cards = []
    for i, name in enumerate(names):
        card = dict(tpl.get(name) or {"name": name})
        if "cost" not in card or "type" not in card:
            STATS["incomplete_cards"] += 1
            card.setdefault("cost", 99)         # cannot be played: no information about it
            card.setdefault("type", "Skill")
        card["index"], card["can_play"] = i, True
        cards.append(card)
    return cards


def refine(tp, state, actions, base, p, k, rng, top, depth_next):
    if state.get("decision", "combat_play") != "combat_play" or not state.get("enemies") or len(actions) < 3:
        return base
    ranked = sorted((i for i, s in enumerate(base) if s is not None), key=lambda i: -base[i])[:top]
    if len(ranked) < 2:
        return base
    p0 = {**p, "future_weight": 0.0}                       # this turn only: loss, kills, bonuses
    p_next = {k_: v for k_, v in p.items() if k_ not in ("_combat_model", "_state")}
    enemies = state["enemies"]
    hp = state["player"]["hp"]
    start = start_turn(tp, state)
    hand = state["hand"]
    indices = {e["index"]: i for i, e in enumerate(enemies)}
    max_energy = state["player"].get("max_energy") or state.get("max_energy") or 3
    tpl = templates(state)
    pile, rest = draw_pile_cards(state, [c.get("name") for c in hand])
    size = 5                                  # Ironclad draws 5 (relic/power draw changes are ignored)
    values = {}
    for i in ranked:
        req = actions[i]
        if req["action"] == "end_turn":
            first = start
        else:
            args = req["args"]
            card = next(c for c in hand if c["index"] == args["card_index"])
            first = tp.advance(start, card, indices.get(args.get("target_index")), enemies, p)
            if first is None:
                return base
        _, end = best_line(tp, start, hand, enemies, hp, p, first=first)
        v_now = tp.outcome(end, start, enemies, hp, p0)
        taken = end.self_loss + max(0, incoming(tp, end, enemies) - end.block)
        hp_after = hp - taken
        if not any(end.health):
            values[i] = v_now
            continue
        if hp_after <= 0:
            values[i] = v_now - 100.0
            continue
        nxt_start = tp.Turn(max_energy, 0, end.health, (0,) * len(enemies), end.vulnerable, end.weak, frozenset())
        total = 0.0
        for _ in range(k):
            cards = next_hand_cards(sample_hand(pile, rest, size, rng), tpl)
            value, _ = best_line(tp, nxt_start, cards, enemies, hp_after, p_next, iterations=depth_next - 1)
            total += value
        values[i] = v_now + total / k
    best = max(values.values())
    out = list(base)
    refined = {i: max(-12.0, (v - best) / tp.ESTIMATE_SCALE) for i, v in values.items()}
    floor = min(refined.values())
    for i, s in enumerate(base):
        if i in refined:
            out[i] = refined[i]
        elif s is not None:
            out[i] = min(s, floor - 0.01)
    STATS["refined"] += 1
    return out
