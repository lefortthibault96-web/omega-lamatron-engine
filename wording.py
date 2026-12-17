# wording.py — the words the game writes into characters' prompts about the battle map: the
# "Around you" list, what a move would come to (goals), the bad-ground warning. Each has a default
# here; a ruleset can change any of them: "battlemap": {"words": {"probably": "{squares}, likely"}}.
# {…} in a text are filled in; one that isn't given is left as it is.

DEFAULTS = {
    # "Around you" (the decide prompt, and custom prompts' surroundings)
    "around_heading": "Around you (battle map: 1 square ≈ one step; north is up)",
    "around_heading_short": "Around you (battle map; north is up)",
    "around_empty": "nothing else is on the map",
    "around_line": "{name} ({label}): {where}",
    "around_line_plain": "{name}: {where}",
    "friend": "friend",
    "foe": "foe",
    "nearest_enemy": "{label}, nearest enemy",
    "you_are_in": "You are in: {places}",
    "held_by": "held by {side}",
    "trait_impassable": "impassable",
    "trait_blocks_sight": "blocks sight",
    "trait_difficult": "difficult terrain",
    "trait_dangerous": "dangerous",
    # what a move would come to (goals)
    "there_already": "you're there already",
    "get_there": "{squares}, you get there",
    "probably": "{squares}, you probably get there",
    "lucky": "{squares}, only with a lucky roll",
    "goes": "{squares}, about {goes} goes",
    "away": "up to {squares}",
    "yours": "yours",
    "held_by_enemy": "held by the enemy",
    "then_far": "then {distance} from the nearest enemy",
    "then_shoot": "then you shoot {it} at {distance}{about}",
    "then_shoot_closest": "then you shoot {foe} at {distance}, the closest target{about}: you can't shoot {thing}",
    "nobody_in_range": "then nobody in range (nearest enemy at {distance})",
    "nobody_in_sight": "then nobody in sight to shoot",
    "in_cover": "in cover",
    "crosses": "WARNING: crosses {objects} ({trait})",
    "avoid_longer": "avoiding it makes it {squares}",
    "avoid_can": "it can be avoided",
}

GROUPS = [   # for the editor: (heading, keys)
    ("Around you", ["around_heading", "around_heading_short", "around_line", "around_line_plain", "friend", "foe",
                    "nearest_enemy", "you_are_in", "held_by", "around_empty",
                    "trait_impassable", "trait_blocks_sight", "trait_difficult", "trait_dangerous"]),
    ("What a move would come to", ["there_already", "get_there", "probably", "lucky", "goes", "away", "yours",
                                   "held_by_enemy", "then_far", "then_shoot", "then_shoot_closest", "nobody_in_range",
                                   "nobody_in_sight", "in_cover", "crosses", "avoid_longer", "avoid_can"]),
]


def words(rs) -> dict:
    bm = rs.data.get("battlemap") if rs is not None and isinstance(rs.data.get("battlemap"), dict) else {}
    w = bm.get("words") if isinstance(bm.get("words"), dict) else {}
    return {**DEFAULTS, **{k: v for k, v in w.items() if isinstance(v, str) and k in DEFAULTS}}


AROUND_KEYS = {"around_heading": "title", "around_heading_short": "short_title", "around_empty": "empty"}


def say(rs, key, **vals) -> str:
    t = words(rs).get(key, DEFAULTS.get(key, ""))
    bm = rs.data.get("battlemap") if rs is not None and isinstance(rs.data.get("battlemap"), dict) else {}
    own = bm.get("around") if isinstance(bm.get("around"), dict) else {}
    if key in AROUND_KEYS and isinstance(own.get(AROUND_KEYS[key]), str) and own[AROUND_KEYS[key]].strip():
        t = own[AROUND_KEYS[key]]                 # (the ruleset's own "Around you" block)
    for k, v in vals.items():
        t = t.replace("{" + k + "}", str(v))
    return t


def validate(rs) -> list[str]:
    bm = rs.data.get("battlemap")
    out = []
    a = bm.get("around") if isinstance(bm, dict) else None
    if a is not None:
        if not isinstance(a, dict):
            out.append('battlemap: around must be {"title": …, "short_title": …, "empty": …, "steps": […]}')
        else:
            out += [f"battlemap: around: unknown entry {k!r}" for k in a if k not in ("title", "short_title", "empty", "steps")]
            out += [f"battlemap: around: {k} must be a text" for k in ("title", "short_title", "empty") if a.get(k) is not None and not isinstance(a[k], str)]
            if a.get("steps") is not None:
                rs._validate_spec({"type": "sequence", "steps": a["steps"]} if isinstance(a["steps"], list) else a["steps"], "battlemap: around", out)
    w = bm.get("words") if isinstance(bm, dict) else None
    if w is None:
        return out
    if not isinstance(w, dict):
        return out + ["battlemap: words must be an object: id → text"]
    out += [f"battlemap: words: unknown entry {k!r}" for k in w if k not in DEFAULTS]
    out += [f"battlemap: words: {k} must be a text" for k, v in w.items() if k in DEFAULTS and not isinstance(v, str)]
    return out


def default_around(rs=None) -> dict:
    """Today's "Around you" list written as steps (with this ruleset's words): a ruleset's starting
    point for its own ("battlemap": {"around": …}). Its "formulas" go into the ruleset's formulas."""
    w = words(rs)
    V = lambda n: {"type": "var", "name": n}                                                     # noqa: E731
    C = lambda op, l, r: {"type": "condition", "op": op, "left": l, "right": r}                   # noqa: E731
    T = lambda t: {"type": "text", "template": t}                                                # noqa: E731
    IF = lambda c, t, e=None: {"type": "if", "condition": c, "then": t, **({"else": e} if e is not None else {})}   # noqa: E731
    SET = lambda n, v: {"type": "set_var", "name": n, "value": v}                                 # noqa: E731
    line = lambda label: T(w["around_line"].replace("{label}", label))                           # noqa: E731
    character = IF(C("==", V("relation"), ""), T(w["around_line_plain"]), {"type": "sequence", "steps": [
        SET("label", IF(C("==", V("relation"), "friend"), w["friend"], IF(C("==", V("relation"), "foe"), w["foe"], T("{relation}")))),
        IF({"type": "logic", "op": "and", "args": [V("nearest_foe"), C("==", V("relation"), "foe")]},
           SET("label", T(w["nearest_enemy"]))),
        line("{label}")]})
    thing = {"type": "sequence", "steps": [
        SET("label", T("{kind}")),
        IF(C("!=", V("size"), ""), SET("label", T("{label}, {size}"))),
        IF(C("!=", V("trait_names"), ""), SET("label", T("{label}, {trait_names}"))),
        IF(C("!=", V("owner_name"), ""), SET("label", T("{label}, " + w["held_by"].replace("{side}", "{owner_name}")))),
        SET("where", IF(C("!=", V("note"), ""), T("{where} — {note}"), T("{where}"))),
        line("{label}")]}
    return {"title": w["around_heading"], "short_title": w["around_heading_short"], "empty": w["around_empty"], "formulas": {
        "around_character": {"description": "Around you: the line for a character (in the list: their {name}, {relation}, {where}, {nearest_foe}).",
                             "shared_variables": True, "body": character},
        "around_object": {"description": "Around you: the line for a map object (in the list: its {name}, {kind}, {size}, {trait_names}, {owner_name}, {note}, {where}).",
                          "shared_variables": True, "body": thing}}, "steps": [
        SET("inside", {"type": "list", "of": "objects", "sort": "map", "if": V("you_are_in"), "text": "{name}"}),
        IF(C("!=", V("inside"), ""), {"type": "say", "text": w["you_are_in"].replace("{places}", "{inside}")}),
        {"type": "say", "text": {"type": "list", "of": "everything", "seen": True, "sort": "distance", "sep": "\n",
                                  "text": IF(C("==", V("kind"), "character"), {"type": "formula", "name": "around_character"},
                                             {"type": "formula", "name": "around_object"})}}]}
