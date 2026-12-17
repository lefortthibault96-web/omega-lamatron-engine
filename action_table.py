# action_table.py — what a character can do right now, and the weighted action table.
#
# "Available now": every action of the character's kind whose conditions hold right now
# (its "requires" check, and a target to aim at when it needs one). The decide call
# (reasoning) is offered exactly this list.
#
# Targets: an action that needs one lists the targets it works on right now: its "requires"
# holds for them, and its "target_weight" (a value over actor and target; none = 1) is above 0.
# The actor itself is a possible target only for actions that have a target weight or are
# aimed at friends.
# Friend or foe: characters in the same group (the ruleset's kind) are friends, others foes.
# An action's "aim" — "foes", "friends" (oneself included) or "any" (default) — keeps only those.
# Battle map: an action's "range" (squares) keeps only targets that close; weights and target
# weights can use target.distance. Characters without reasoning also get a "Move" row (toward
# a foe, tagged "move"), weighted by "weights": {"move": 10}.
# E.g. Heal: target_weight = target.max_hp - target.hp, so healthy allies aren't targets at all.
# Characters who reason see those targets sorted by target weight (most wanted first), each
# with the action's "target_info" line ("{target.hp}/{target.max_hp} hp").
#
# Without reasoning, the game rolls twice instead of asking the LLM: first the action, weighted
# by its "weight" (a value over the actor, e.g. 5 * abs(actor.aggressivity); none = the
# ruleset's default, "weights": {"default": 10, "talk": 10}), then its target, weighted by the
# target weights. A weight of 0 or less leaves the action out; "talk" is just talking. Actions
# with an argument the table can't pick are left out. The LLM still speaks the line.
#
# Whether a character reasons: its sheet (`reasoning: false`), else its group
# (the ruleset's kind, "reasoning": false), else its folder (Characters/folders.json),
# else yes.

import json
import random

from rich.console import Console

from player_turn import NO_ACTION
from rules_engine import check_requirement, value_of

console = Console()

DEFAULT_WEIGHT = 10
TALK_WEIGHT = 10


# ----------------------------------------------------------------------
# Reasoning on / off
# ----------------------------------------------------------------------
def folder_settings(characters_root) -> dict:
    """Characters/folders.json: {"Mobs": {"reasoning": false}}."""
    try:
        data = json.loads((characters_root / "folders.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def set_folder_setting(characters_root, folder: str, key: str, value):
    data = folder_settings(characters_root)
    entry = dict(data.get(folder) or {})
    if value is None:
        entry.pop(key, None)
    else:
        entry[key] = value
    if entry:
        data[folder] = entry
    else:
        data.pop(folder, None)
    path = characters_root / "folders.json"
    if data:
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    elif path.exists():
        path.unlink()


def reasoning_of(gm, name) -> tuple[bool, str]:
    """(uses reasoning?, where that comes from) for a character at the table."""
    if not gm.fast_decisions():                  # the default: everyone reasons
        return True, "everyone reasons"
    sheet = gm.sheet_for(name)
    if sheet is None:
        return True, "default"
    if isinstance(sheet.frontmatter.get("reasoning"), bool):
        return sheet.frontmatter["reasoning"], "this character"
    return inherited_reasoning(gm.ruleset, gm.agent.characters_dir.parent, sheet.path,
                               sheet.frontmatter, gm.state_for(name))


def inherited_reasoning(ruleset, characters_root, path, fm, state) -> tuple[bool, str]:
    """What a sheet gets when it doesn't say: its group in this ruleset, else its folder, else on."""
    from character_store import folder_of
    folder = folder_of(characters_root, path, fm)
    if ruleset.categories:
        kind = ruleset.category_of(state) if isinstance(state, dict) and state.get("category") \
            else ruleset.starting_kind(folder)
        entry = ruleset.categories.get(kind) or {}
        if isinstance(entry.get("reasoning"), bool):
            return entry["reasoning"], f"group {ruleset.category_name(kind)}"
    f = folder_settings(characters_root).get(folder) or {}
    if isinstance(f.get("reasoning"), bool):
        return f["reasoning"], f"folder {folder}"
    return True, "default"


# ----------------------------------------------------------------------
# Available now
# ----------------------------------------------------------------------
def target_pool(gm, speaker):
    """Who/what can be aimed at: the scene state's people and things when it lists them,
    else whoever else is at the table."""
    names = gm.allowed_targets()
    if names is not None:
        return [n for n in names if n != speaker], True
    return [n for n in gm.agent.character_names if n != speaker], False


AIMS = ("any", "foes", "friends")


def relation(gm, speaker, who) -> str | None:
    """'friend' (same group, or oneself), 'foe' (another group), or None (the ruleset has no
    groups, or `who` isn't a character at the table)."""
    if who == speaker:
        return "friend"
    rs = gm.ruleset
    if not rs.categories or who not in gm.agent.character_names:
        return None
    mine, theirs = rs.category_of(gm.state_for(speaker)), rs.category_of(gm.state_for(who))
    return "friend" if rs.same_side(mine, theirs) else "foe"


def aim_of(action):
    """"any", "foes", "friends", or a list of group ids (only characters of those groups)."""
    raw = action.raw.get("aim")
    if isinstance(raw, list):
        return [str(g) for g in raw] or "any"
    a = str(raw or "any").lower()
    return a if a in AIMS else "any"


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def target_info(gm, speaker, action, target) -> str:
    """The action's "target_info" line for this target ("3/10 hp"), or ""."""
    tpl = action.raw.get("target_info")
    if not tpl or (isinstance(tpl, str) and not tpl.strip()):
        return ""
    from rules_engine import ActionContext, value_of
    state = gm.state_for(speaker)
    tstate = gm.state_for(target) if target in gm.agent.character_names else None
    if hasattr(gm, "battle_where") and isinstance(tstate, dict) and "distance" not in tstate:
        where = gm.battle_where(speaker, target)
        if where:
            tstate = dict(tstate, distance=where[0])
    if not isinstance(tpl, str):               # a formula that gives the text
        return str(value_of(gm.ruleset, action, tpl, speaker, state, target, tstate) or "").strip()
    ctx = ActionContext(gm.ruleset, action, speaker, state, target, tstate)
    try:
        return str(ctx.render(tpl)).strip()
    except Exception:
        return ""


def available(gm, speaker, choices=None) -> list[dict]:
    """Actions the character can take right now:
    [{id, name, target ("none"|"optional"|"required"), targets: [names, most wanted first],
      target_weights: {name: weight}, params: {p: choices}}].
    `choices`: from gm.choices_by_action (which already drops actions whose requirement
    fails for everyone); computed when not given."""
    rs = gm.ruleset
    state = gm.state_for(speaker)
    if choices is None:
        choices = gm.choices_by_action(speaker, state)
    pool, _ = target_pool(gm, speaker)
    if hasattr(gm, "is_out"):                  # a group with nobody left
        pool = [n for n in pool if n not in gm.agent.character_names or not gm.is_out(n)]
    bm = gm.battle_for(speaker) if hasattr(gm, "battle_for") else None
    if bm:                                     # on a battle map: whoever is on it, not people who are elsewhere
        pool = [n for n in pool if n not in gm.agent.character_names or n in bm["tokens"]]
    out = []
    for aid, params in choices.items():
        a = rs.actions[aid]
        mode = a.target or "none"
        tw = {}
        rng = a.raw.get("range")
        rng = _num(value_of(rs, a, rng, speaker, state)) if isinstance(rng, dict) else _num(rng)
        near = a.raw.get("nearest")            # only the closest foes in sight
        near = bool(value_of(rs, a, near, speaker, state)) if isinstance(near, dict) else bool(near)
        found = {}
        if mode != "none":
            spec = a.raw.get("target_weight")
            aim = aim_of(a) if rs.categories else "any"
            # oneself: only for actions with a target weight or aimed at friends (Heal can, a headbutt can't)
            mine = rs.category_of(state) if rs.categories else None
            for t in pool + ([speaker] if spec is not None or aim == "friends" or isinstance(aim, list) and mine in aim else []):
                rel = relation(gm, speaker, t)
                if aim == "foes" and rel == "friend" or aim == "friends" and rel != "friend":
                    continue                   # not who this action is for
                if isinstance(aim, list) and (t not in gm.agent.character_names and t != speaker
                                              or rs.category_of(state if t == speaker else gm.state_for(t)) not in aim):
                    continue                   # only characters of those groups
                st = state if t == speaker else (gm.state_for(t) if t in gm.agent.character_names else None)
                if t != speaker and hasattr(gm, "battle_sees") and not gm.battle_sees(speaker, t):
                    continue                   # behind something that blocks sight
                where = gm.battle_where(speaker, t) if t != speaker and hasattr(gm, "battle_where") else None
                if near and where is not None:
                    found[t] = where[0]
                if rng is not None and where is not None and where[0] > rng:
                    continue                   # out of reach on the battle map
                if a.requires is not None and check_requirement(rs, a, speaker, state, t, st) is False:
                    continue
                if spec is not None and where is not None and isinstance(st, dict) and "distance" not in st:
                    st = dict(st, distance=where[0])          # target.distance, for the weight
                w = 1 if spec is None else _num(value_of(rs, a, spec, speaker, state, t, st))
                if w is None:
                    w = 1                      # can't tell (a thing with no sheet): kept, plain weight
                if w > 0:
                    tw[t] = float(w)
            if near and found:
                tw = {t: w for t, w in tw.items() if found.get(t) == min(found.values())}
            if mode == "required" and not tw:
                continue                       # nothing here to aim it at
        targets = sorted(tw, key=lambda t: -tw[t])
        out.append({"id": aid, "name": a.name, "target": mode, "targets": targets,
                    "target_weights": tw, "params": params})
    return only_musts(gm, speaker, out)


def only_musts(gm, speaker, avail) -> list[dict]:
    """Actions with "must" (true, or a value that is) come before everything: while one is possible,
    only those and the ones with "anyway" are offered."""
    rs, state = gm.ruleset, gm.state_for(speaker)

    def on(e, key):
        a = rs.actions[e["id"]]
        v = a.raw.get(key)
        return bool(value_of(rs, a, v, speaker, state)) if isinstance(v, dict) else bool(v)
    if not any(on(e, "must") for e in avail):
        return avail
    return [e for e in avail if on(e, "must") or on(e, "anyway")]


# ----------------------------------------------------------------------
# The weighted tables: the action, then its target
# ----------------------------------------------------------------------
def weights_of(ruleset) -> tuple[float, float]:
    w = ruleset.data.get("weights") if isinstance(ruleset.data.get("weights"), dict) else {}

    def num(v, d):
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else d
    return num(w.get("default"), DEFAULT_WEIGHT), num(w.get("talk"), TALK_WEIGHT)


def _chances(rows):
    total = sum(r["weight"] for r in rows) or 1
    for r in rows:
        r["chance"] = round(100 * r["weight"] / total, 1)


def table(gm, speaker, avail=None, package=...) -> tuple[list[dict], list[str]]:
    """Action rows [{action, name, weight, chance, base, why, targets: [{target, weight,
    chance, base, why}]}] (talking included), and notes about actions left out because their
    weight can't be worked out. `package`: the character's AI package (default), a package
    dict, or None for none."""
    rs = gm.ruleset
    state = gm.state_for(speaker)
    default, talk = weights_of(rs)
    avail = available(gm, speaker) if avail is None else avail
    rows, notes = [], []
    for e in avail:
        a = rs.actions[e["id"]]
        if any(not ch and "default" not in (a.params.get(p) or {}) for p, ch in (e["params"] or {}).items()):
            continue                           # an argument the table can't pick
        spec = a.raw.get("weight")
        if spec is None:
            w = default
        else:
            w = _num(value_of(rs, a, spec, speaker, state, None, None))
            if w is None and e["targets"]:     # a weight that looks at the target: its best target
                ws = [_num(value_of(rs, a, spec, speaker, state, t,
                                    gm.state_for(t) if t in gm.agent.character_names else None))
                      for t in e["targets"]]
                ws = [x for x in ws if x is not None]
                w = max(ws) if ws else None
            if w is None:
                notes.append(f"{a.name}: its weight can't be worked out here")
                continue
        targets = [{"target": t, "weight": e["target_weights"][t], "rel": relation(gm, speaker, t)}
                   for t in e["targets"]]
        if e["target"] == "optional":
            targets.append({"target": "", "weight": 1.0})
        rows.append({"action": a.id, "name": a.name, "weight": float(w), "targets": targets})
    if talk > 0 and not (rows and hasattr(gm, "has_to_act") and gm.has_to_act(speaker)):
        rows.append({"action": NO_ACTION, "name": "Just talk", "weight": float(talk), "targets": []})
    mv = move_row(gm, speaker)
    if mv:
        rows.append(mv)
    for r in rows:
        r["base"], r["why"] = r["weight"], []
        for t in r["targets"]:
            t["base"], t["why"] = t["weight"], []
    if package is ...:
        import ai_packages
        package, _ = ai_packages.package_of(gm, speaker)
    if package:
        import ai_packages
        notes += ai_packages.apply(gm, speaker, package, rows)
    for r in rows:
        r["weight"] = round(r["weight"], 2)
        r["targets"] = [t for t in r["targets"] if t["weight"] > 0]
        for t in r["targets"]:
            t["weight"] = round(t["weight"], 2)
        _chances(r["targets"])
    rows = [r for r in rows if r["weight"] > 0 and (r["targets"] or not _needs_target(rs, r["action"]))]
    _chances(rows)
    for r in rows:
        r["overall"] = r["chance"]
    if package and package.get("roll_kind_first") and package.get("kinds"):
        rows = by_kind(rs, rows, package["kinds"])
    return rows, notes


def by_kind(rs, rows, kinds) -> list[dict]:
    """Broader strokes: rows of kinds [{kind, name, weight, chance, actions: [action rows]}].
    A kind is an action tag; "other" holds the actions with none of the listed tags and
    "talk" just talking. A kind with no action left is not in the roll. Each action row
    gets its chance within its kind, and "overall" (its chance once both rolls are made)."""
    import copy
    tags_of = {r["action"]: {str(t).lower() for t in (rs.actions[r["action"]].raw.get("tags") or [])}
               for r in rows if r["action"] in rs.actions}
    tags_of.update({r["action"]: set(r["tags"]) for r in rows if r.get("tags")})   # built-in Move
    named = {k for k in kinds if k not in ("other", "talk")}
    out = []
    for k, w in kinds.items():
        if w <= 0:
            continue
        if k == "talk":
            members = [r for r in rows if r["action"] == NO_ACTION]
        elif k == "other":
            members = [r for r in rows if r["action"] != NO_ACTION and not (tags_of.get(r["action"], set()) & named)]
        else:
            members = [r for r in rows if k in tags_of.get(r["action"], set())]
        if not members:
            continue                       # nothing of that kind can be done right now
        members = copy.deepcopy(members)
        _chances(members)
        out.append({"kind": k, "name": "Just talk" if k == "talk" else k.capitalize(), "action": None,
                    "weight": float(w), "base": float(w), "why": [], "targets": [], "actions": members})
    _chances(out)
    overall = {}
    for kr in out:
        for a in kr["actions"]:
            overall[a["action"]] = overall.get(a["action"], 0) + kr["chance"] * a["chance"] / 100
    for kr in out:
        for a in kr["actions"]:
            a["overall"] = round(overall[a["action"]], 1)
    return out


def move_row(gm, speaker):
    """On a battle map: 'Move' toward a foe who isn't next to you yet (target weight 1 each,
    so packages pick the strongest / weakest), weighted by "weights": {"move": 10}."""
    if not hasattr(gm, "battle_for") or not gm.battle_for(speaker):
        return None
    if hasattr(gm, "phase_allows") and not gm.phase_allows("move"):
        return None                          # the phase doesn't allow moving
    w = gm.ruleset.data.get("weights") if isinstance(gm.ruleset.data.get("weights"), dict) else {}
    weight = _num(w.get("move"))
    weight = DEFAULT_WEIGHT if weight is None else weight
    if weight <= 0:
        return None
    foes = []
    for n in gm.agent.character_names:
        if n == speaker or (hasattr(gm, "is_out") and gm.is_out(n)):
            continue
        where = gm.battle_where(speaker, n)
        if where and where[0] > 1 and relation(gm, speaker, n) != "friend":
            foes.append({"target": n, "weight": 1.0, "rel": relation(gm, speaker, n)})
    if not foes:
        return None
    return {"action": "move", "name": "Move toward", "weight": float(weight), "targets": foes, "tags": ["move"]}


def _needs_target(rs, aid) -> bool:
    if aid == "move":
        return True
    a = rs.actions.get(aid)
    return bool(a and a.target == "required")


def roll(gm, speaker, rng=random) -> dict:
    """A decision (same shape as the decide call's): the action rolled on the action table,
    then its target rolled on that action's target table."""
    avail = available(gm, speaker)
    rows, _ = table(gm, speaker, avail)
    if not rows:
        return {"intent": "", "action": NO_ACTION, "target": "", "args": {}, "question": "", "destination": ""}
    row = rng.choices(rows, weights=[r["weight"] for r in rows])[0]
    kind = None
    if "actions" in row:                   # broader strokes: the kind first, then an action of it
        kind = row
        row = rng.choices(kind["actions"], weights=[r["weight"] for r in kind["actions"]])[0]
    tgt = rng.choices(row["targets"], weights=[t["weight"] for t in row["targets"]])[0] if row["targets"] else None
    target = tgt["target"] if tgt else ""
    args = {}
    if row["action"] == "move" and "move" not in gm.ruleset.actions:
        console.print(f"[green]{speaker} rolls on the action table: "
                      + (f"{kind['name'].lower()} ({kind['chance']:g}%), then " if kind else "")
                      + f"move ({row['chance']:g}%) toward {target} ({tgt['chance']:g}%).[/green]")
        return {"intent": f"Move toward {target}", "action": "move", "target": target, "args": {},
                "question": "", "destination": "", "move": f"toward {target}", "rolled": True}
    if row["action"] != NO_ACTION:
        a = gm.ruleset.actions[row["action"]]
        params = next(e["params"] for e in avail if e["id"] == row["action"]) or {}
        for p, ch in params.items():
            if ch:
                args[p] = rng.choice(list(ch))
            elif "default" in (a.params.get(p) or {}):
                args[p] = a.params[p]["default"]
    import ai_packages
    pkg, _ = ai_packages.package_of(gm, speaker)
    console.print(f"[green]{speaker}{' (' + pkg['name'] + ')' if pkg else ''} rolls on the action table: "
                  + (f"{kind['name'].lower()} ({kind['chance']:g}%), then " if kind and kind["kind"] != "talk" else "")
                  + f"{row['name']} ({row['chance']:g}%)"
                  + (f", then {target} ({tgt['chance']:g}%)" if target else "") + ".[/green]")
    intent = "" if row["action"] == NO_ACTION else f"{row['name']}{' ' + target if target else ''}"
    return {"intent": intent, "action": row["action"], "target": target, "args": args,
            "question": "", "destination": "", "rolled": True}


def table_text(rows, notes) -> str:
    if rows and "actions" in rows[0]:      # kinds first
        lines = []
        for k in rows:
            lines.append(f"- {k['name']} (kind): weight {k['weight']:g} ({k['chance']:g}%)")
            for line in table_text(k["actions"], []).splitlines():
                lines.append("    " + line)
        lines += [f"- left out: {n}" for n in notes]
        return "\n".join(lines)
    lines = []
    for r in rows:
        lines.append(f"- {r['name']}: weight {r['weight']:g} ({r['chance']:g}%)"
                     + (f"  = {r['base']:g} {' '.join(r['why'])}" if r.get("why") else ""))
        for t in r["targets"]:
            lines.append(f"    → {t['target'] or '(no target)'}{' (' + t['rel'] + ')' if t.get('rel') else ''}: {t['weight']:g} ({t['chance']:g}%)"
                         + (f"  = {t['base']:g} {' '.join(t['why'])}" if t.get("why") else ""))
    lines = lines or ["(nothing to roll)"]
    lines += [f"- left out: {n}" for n in notes]
    return "\n".join(lines)
