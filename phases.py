# phases.py — custom phases (combat rounds, day and night, downtime…), defined per ruleset.
#
# ruleset.json:
#   "phases": {
#     "combat": {
#       "name": "Combat",
#       "description": "How this phase is played (goes into the characters' prompts).",
#       "mode": "combat",                       # optional: switch to this mode while it lasts
#       "order": "initiative",                  # free | initiative | groups
#       "initiative": {...spec...},             # order "initiative": worked out for each character (actor.dex + roll(1d20))
#       "reroll": false,                        #   true: rolled again every round
#       "groups": ["party", "mob"],             # order "groups": these groups in this order;
#                                               # order "alternate": the sides, one activation each in turn
#       "first": "roll",                        # alternate: who starts (a group, "roll": a roll-off, "same": as in the phase before)
#       "stages": [{"name": "Snobs", "if": {...spec...}}, {"name": "The rest"}],
#                                               # alternate: everyone a stage fits acts before the next stage;
#                                               # the side that finishes a stage first starts the next one
#                                               # a stage's "through": "give_order" = or one of them has someone
#                                               # else act, with that action (an order)
#       "chooser": {"who": {...spec...}, "prompt": "who_next"},
#                                               # alternate: each time, the side's chooser (highest) decides who
#                                               # goes, with that prompt (custom_prompts.py);
#                                               # "actions": true: and what they do
#       "hints": [{"if": {...spec...}, "text": "…"}],  # said to whoever's turn it is, when it's true
#       "must_act": true,                       # on their go everyone picks an action: no just talking
#       "comment": true,                        # …and may first say something about what just happened, once (or: the text of that option)
#       "pick": {...spec...},                   # alternate: who of the side goes first (highest; you can pick another)
#       "victory": {"score": {...}, "lost": {...}},   # per side: compared at the end / that side has lost
#       "checkpoint": "round",                  # the scene gets a new checkpoint after every round (and when the
#                                               # phase ends), or "end": only when it ends. Nothing: only by hand
#       "rounds": null,                         # after this many rounds the phase ends (null: until you end it)
#       "next": "aftermath",                    # the phase that starts when this one ends
#       "actions": {"allow": [], "deny": []},   # action ids, "#tag", or move / go / ask_gm (empty allow: all)
#       "hooks": {"phase_start": [...], "round_start": [...], "turn_start": [...],
#                 "turn_end": [...], "round_end": [...], "phase_end": [...]}
#     }
#   }
#
# A hook: {"type": "do", "lines": ["/mod {who} gold +2d6", "The sun sets."]}
#         {"type": "action", "action": "charm_check", "against": "main"}
#         {"type": "ask_gm", "text": "Anyone changes equipment?", "choices": [{"label": "Yes", "lines": [...]}]}
#         {"type": "ask_character", "text": "Do you rest or keep watch?", "choices": [{"label": ..., "lines": [...]}]}
#         {"type": "change", "on": "place" | "world" | "who", "path": "alert", "op": "add" | "sub" | "set", "value": spec}
#         {"type": "trait", "on": "place" | "world" | "who", "trait": "cleared", "add": true}   (who: a condition)
#         {"type": "spawn", "what": "Prison mobs" (a roll table or a sheet), "count": spec}      (into the place)
#   + "who": "once" | "each" | "each_place" (phase / round hooks: once, for each character in the
#     scene, or for each map place; turn hooks are always for the character whose turn it is),
#     "kinds": [groups], "if": {...spec...} (reads actor.* = the character, place.*, world.*)
#   Lines: /mod /set /cond /trait /r /spawn, or plain text (written to the scene). {who} {place} {round} {phase}.
#   The same steps run for place events (places.py).
#
# The running phase lives in Scenes/Active/phase.json; every change is part of an undo step.

import json
import random
import re

from rich.console import Console
from rich.markup import escape

console = Console()

PHASE_FILE = "phase.json"
EVENTS = ("phase_start", "round_start", "turn_start", "turn_end", "round_end", "phase_end")
EVENT_NAMES = {"phase_start": "when the phase starts", "round_start": "at the start of each round",
               "turn_start": "at the start of each character's turn", "turn_end": "at the end of each character's turn",
               "round_end": "at the end of each round", "phase_end": "when the phase ends"}
ORDERS = ("free", "initiative", "groups", "alternate")
CHECKPOINTS = ("end", "round")             # when the scene gets a new checkpoint on its own
HOOK_TYPES = ("do", "action", "ask_gm", "ask_character", "change", "trait", "spawn")
WHO = ("once", "each", "each_place")
ON = ("place", "world", "who")             # what a change / trait step changes
BUILTIN_ACTIONS = ("move", "go", "ask_gm")
HOOK_COMMANDS = ("/mod", "/set", "/cond", "/trait", "/r", "/spawn")


class PhaseError(ValueError):
    pass


# ----------------------------------------------------------------------
# Definitions
# ----------------------------------------------------------------------
def normalize_hook(h) -> dict | None:
    if not isinstance(h, dict) or h.get("type") not in HOOK_TYPES:
        return None
    out = {"type": h["type"], "who": h.get("who") if h.get("who") in WHO else "once"}
    if isinstance(h.get("kinds"), list):
        out["kinds"] = [str(k) for k in h["kinds"]]
    if h.get("if") is not None:
        out["if"] = h["if"]
    if h["type"] == "do":
        out["lines"] = [str(x) for x in h.get("lines") or [] if str(x).strip()]
    elif h["type"] == "action":
        out["action"] = str(h.get("action") or "")
        if h.get("against"):
            out["against"] = str(h["against"])
    elif h["type"] == "change":                 # place / world / the character: a stat
        out["on"] = h.get("on") if h.get("on") in ON else "place"
        out["path"] = str(h.get("path") or "")
        out["op"] = h.get("op") if h.get("op") in ("add", "sub", "set") else "add"
        out["value"] = h.get("value", 0)
        for k in ("min", "max"):
            if h.get(k) is not None:
                out[k] = h[k]
    elif h["type"] == "trait":                  # a place / world trait, or the character's condition
        out["on"] = h.get("on") if h.get("on") in ON else "place"
        out["trait"] = str(h.get("trait") or "")
        out["add"] = h.get("add", True) is not False
    elif h["type"] == "spawn":                  # characters from a roll table or a sheet, into the place
        out["what"] = str(h.get("what") or "")
        out["count"] = h.get("count", 1)
    else:
        out["text"] = str(h.get("text") or "")
        out["choices"] = [{"label": str(c.get("label") or "").strip(),
                           "lines": [str(x) for x in c.get("lines") or [] if str(x).strip()]}
                          for c in h.get("choices") or [] if isinstance(c, dict) and str(c.get("label") or "").strip()]
    return out


SIDES = ("groups", "allies")


def _sides(d, rs=None) -> tuple[list, dict]:
    """The sides of a group order: ([side ids, in order], {side id: [its groups]}).
    "groups": ["red", "blue"] (each group a side), or ["red", "red_reserve"] grouped by hand:
    [["red", "red_reserve"], ["blue"]]. With "sides": "allies", allied groups (the ruleset's
    "allies") are one side. A side of several groups has their ids joined with "+"."""
    raw = d.get("groups") if isinstance(d.get("groups"), list) else []
    merge = d.get("sides") == "allies" and rs is not None
    order, members = [], {}
    by_alliance = {}
    for g in raw:
        if isinstance(g, list):
            gs = [str(x) for x in g if str(x)]
            if gs:
                sid = "+".join(gs)
                order.append(sid)
                members[sid] = gs
            continue
        g = str(g)
        if merge:
            key = rs.side_of_group(g)
            if key in by_alliance:
                old = by_alliance[key]
                new = old + "+" + g
                order[order.index(old)] = new
                members[new] = members.pop(old) + [g]
                by_alliance[key] = new
                continue
            by_alliance[key] = g
        order.append(g)
        members[g] = [g]
    return order, members


TALK_ONLY, COMMENT_FIRST = "just_talk", "comment"     # built-in "actions" a phase denies / allows


def legacy_turns(t) -> dict:
    """A "turns" entry (catalog.TURNS) as the fields the turn loop reads (order, groups, stages…)."""
    if not isinstance(t, dict):
        return {}
    yes = lambda v: str(v).lower() == "true"          # noqa: E731
    k = t.get("type")
    if k == "initiative":
        return {"order": "initiative", "initiative": t.get("value"), "reroll": yes(t.get("reroll"))}
    if k == "groups":
        return {"order": "groups", "groups": t.get("groups")}
    if k == "sides":
        out = {"order": "alternate", "groups": t.get("sides"), "first": t.get("first", "roll"),
               "stages": t.get("stages"), "pick": t.get("pick"), "sides": "allies" if yes(t.get("allies")) else "groups"}
        if t.get("decider_prompt"):
            out["chooser"] = {"who": t["decider"] if t.get("decider") is not None else 1,
                              "prompt": t["decider_prompt"], "actions": yes(t.get("decider_actions"))}
        return out
    return {"order": "free"}


def _steps_of(v) -> list:
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def normalize(pid, d, rs=None) -> dict:
    d = d if isinstance(d, dict) else {}
    if isinstance(d.get("turns"), dict):                # the new form wins over the old fields
        d = {**{k: v for k, v in d.items() if k not in ("order", "initiative", "reroll", "groups", "first", "stages",
                                                        "pick", "chooser", "sides")}, **legacy_turns(d["turns"])}
    sides, members = _sides(d, rs)
    first = d.get("first") if isinstance(d.get("first"), str) else "roll"
    if first not in ("roll", "same") and first not in sides:      # a group of a side that has several
        first = next((sid for sid, gs in members.items() if first in gs), first)
    acts = d.get("actions") if isinstance(d.get("actions"), dict) else {}
    allow = [str(x) for x in acts["allow"]] if isinstance(acts.get("allow"), list) else None
    deny = [str(x) for x in acts.get("deny") or []]
    comment = d["comment"].strip() if isinstance(d.get("comment"), str) else d.get("comment") is True
    if allow is not None and COMMENT_FIRST in allow:     # offered, not a limit on the actions
        comment = comment or True
        allow = [x for x in allow if x != COMMENT_FIRST] or (None if allow == [COMMENT_FIRST] else [])
    must_act = d.get("must_act") is True or TALK_ONLY in deny
    deny = [x for x in deny if x not in (TALK_ONLY, COMMENT_FIRST)]
    if allow is not None:
        allow = [x for x in allow if x != TALK_ONLY]
    hooks = d.get("hooks") if isinstance(d.get("hooks"), dict) else {}
    events = d.get("events") if isinstance(d.get("events"), dict) else {}
    rounds = d.get("rounds")
    return {
        "id": pid,
        "name": str(d.get("name") or pid),
        "description": str(d.get("description") or ""),
        "mode": d.get("mode") if isinstance(d.get("mode"), str) and d.get("mode") else None,
        "order": d.get("order") if d.get("order") in ORDERS else "free",
        "initiative": d.get("initiative"),
        "reroll": bool(d.get("reroll")),
        "groups": sides,                 # the sides, in order (a group's id, or several joined with "+")
        "members": members,              # side → its groups
        "sides": d.get("sides") if d.get("sides") in SIDES else "groups",
        "first": first,
        "stages": [x for x in d.get("stages") or [] if isinstance(x, dict)] if isinstance(d.get("stages"), list) else [],
        "pick": d.get("pick"),
        "chooser": d.get("chooser") if isinstance(d.get("chooser"), dict) else None,
        "hints": [h for h in d.get("hints") or [] if isinstance(h, dict)] if isinstance(d.get("hints"), list) else [],
        "prompt": d.get("prompt") if isinstance(d.get("prompt"), str) and d.get("prompt") else None,   # builds its turns
        "must_act": must_act,
        "plays": d.get("plays") if d.get("plays") in ("characters", "groups", "everyone") else "characters",   # who takes turns
        "comment": comment,
        "checkpoint": d.get("checkpoint") if d.get("checkpoint") in CHECKPOINTS else None,
        "victory": d.get("victory") if isinstance(d.get("victory"), dict) else {},
        "rounds": rounds if isinstance(rounds, int) and not isinstance(rounds, bool) and rounds > 0 else None,
        "next": d.get("next") if isinstance(d.get("next"), str) and d.get("next") else None,
        "allow": allow,                  # [] : no actions at all
        "deny": deny,
        "hooks": {ev: [x for x in (normalize_hook(h) for h in hooks.get(ev) or []) if x] for ev in EVENTS},
        "events": {ev: _steps_of(events.get(ev)) for ev in EVENTS},   # steps (rules_engine), the new form of hooks
        "block": _steps_of(d.get("block")),                            # steps that "say" lines for the turn's prompt
    }


def phases_of(ruleset) -> dict:
    raw = ruleset.data.get("phases")
    return {pid: normalize(pid, d, ruleset) for pid, d in raw.items()} if isinstance(raw, dict) else {}


def validate(data) -> list[str]:
    """Problems with "phases" in a ruleset (for Ruleset.validate)."""
    raw = data.get("phases")
    if raw is None:
        return []
    if not isinstance(raw, dict):
        return ["phases must be an object: id → {name, order, hooks…}"]
    problems = []
    actions = data.get("actions") or {}
    cats = data.get("categories") or {}
    for pid, d in raw.items():
        where = f"phase {pid}"
        if not isinstance(d, dict):
            problems.append(f"{where} must be an object")
            continue
        if d.get("turns") is not None:
            problems += _validate_turns(d["turns"], where, data)
            d = {**d, **legacy_turns(d["turns"])}
            d.pop("turns")
        ev = d.get("events")
        if ev is not None:
            if not isinstance(ev, dict):
                problems.append(f"{where}: events must be {{moment: [steps]}}")
            else:
                for k, steps in ev.items():
                    if k not in EVENTS:
                        problems.append(f"{where}: no moment {k!r} (one of {', '.join(EVENTS)})")
                    elif not isinstance(steps, list):
                        problems.append(f"{where}, {k}: must be a list of steps")
                    else:
                        problems += _phase_steps_problems(steps, f"{where}, {EVENT_NAMES[k]}", data)
        if d.get("block") is not None:
            if not isinstance(d["block"], list):
                problems.append(f"{where}: block must be a list of steps")
            else:
                problems += _phase_steps_problems(d["block"], f"{where}, turn block", data, in_event=False)
        if d.get("order", "free") not in ORDERS:
            problems.append(f"{where}: order must be one of {', '.join(ORDERS)}")
        if d.get("order") == "initiative" and d.get("initiative") is None:
            problems.append(f"{where}: an initiative order needs an initiative formula")
        flat = [x for g in (d.get("groups") if isinstance(d.get("groups"), list) else [])
                for x in (g if isinstance(g, list) else [g])]
        if d.get("order") in ("groups", "alternate"):
            gs = d.get("groups")
            if not isinstance(gs, list) or not gs:
                problems.append(f"{where}: a group order needs a list of groups")
            else:
                problems += [f"{where}: no group {g}" for g in flat if g not in cats]
                if len(set(map(str, flat))) != len(flat):
                    problems.append(f"{where}: a group is in more than one side")
        if d.get("sides") is not None and d["sides"] not in SIDES:
            problems.append(f"{where}: sides must be \"groups\" (each group takes its own turns) or \"allies\" (allied groups play as one side)")
        if d.get("first") not in (None, "roll", "same") and d["first"] not in flat:
            problems.append(f"{where}: first must be \"roll\", \"same\" or one of its groups")
        if d.get("stages") is not None and (not isinstance(d["stages"], list) or not all(isinstance(x, dict) for x in d["stages"])):
            problems.append(f"{where}: stages must be a list of {{name, if}}")
        if d.get("comment") is not None and not isinstance(d["comment"], (bool, str)):
            problems.append(f"{where}: comment must be true, or the text of that option")
        if d.get("checkpoint") is not None and d["checkpoint"] not in CHECKPOINTS:
            problems.append(f"{where}: checkpoint must be \"end\" (when the phase ends) or \"round\" (after every round)")
        h = d.get("hints")
        if h is not None and (not isinstance(h, list) or not all(isinstance(x, dict) and isinstance(x.get("text"), str) for x in h)):
            problems.append(f"{where}: hints must be a list of {{if, text}}")
        for s in d.get("stages") if isinstance(d.get("stages"), list) else []:
            if isinstance(s, dict) and s.get("through") and s["through"] not in actions:
                problems.append(f"{where}: no action {s['through']!r} to give orders with")
        if d.get("prompt") is not None and d["prompt"] not in (data.get("prompts") or {}):
            problems.append(f"{where}: no prompt {d['prompt']!r} to build its turns")
        c = d.get("chooser")
        if c is not None and not isinstance(c, dict):
            problems.append(f"{where}: chooser must be {{who: formula, prompt: id}}")
        elif c and c.get("prompt") and c["prompt"] not in (data.get("prompts") or {}):
            problems.append(f"{where}: no prompt {c['prompt']!r}")
        v = d.get("victory")
        if v is not None and (not isinstance(v, dict) or any(k not in ("score", "lost") for k in v)):
            problems.append(f"{where}: victory must be {{score: formula, lost: formula}}")
        r = d.get("rounds")
        if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 1):
            problems.append(f"{where}: rounds must be a whole number (1 or more) or null")
        if d.get("next") is not None and d.get("next") not in raw:
            problems.append(f"{where}: next phase {d.get('next')} doesn't exist")

        def nexts(n):
            if isinstance(n, dict):
                if n.get("type") == "next_phase" and isinstance(n.get("phase"), str) and n["phase"] and "{" not in n["phase"]:
                    yield n["phase"]
                for v in n.values():
                    yield from nexts(v)
            elif isinstance(n, list):
                for v in n:
                    yield from nexts(v)
        names = {str((x or {}).get("name") or "").lower() for x in raw.values() if isinstance(x, dict)}
        problems += [f"{where}: then start: no phase {x!r}" for x in nexts(d.get("events"))
                     if x not in raw and x.lower() not in names]
        acts = d.get("actions")
        if acts is not None:
            if not isinstance(acts, dict):
                problems.append(f"{where}: actions must be {{allow: [...], deny: [...]}}")
            else:
                for key in ("allow", "deny"):
                    for x in acts.get(key) or []:
                        if not isinstance(x, str) or not (x.startswith("#") or x in actions or x in BUILTIN_ACTIONS
                                                          or x in (TALK_ONLY, COMMENT_FIRST)):
                            problems.append(f"{where}: {key} names an unknown action {x!r}")
        hooks = d.get("hooks")
        if hooks is not None:
            if not isinstance(hooks, dict):
                problems.append(f"{where}: hooks must be an object: event → list")
                continue
            for ev, hs in hooks.items():
                if ev not in EVENTS:
                    problems.append(f"{where}: unknown hook event {ev} (use {', '.join(EVENTS)})")
                    continue
                problems += validate_steps(hs, f"{where}, {ev}", data, per_character=ev in ("turn_start", "turn_end"))
    return problems


def _validate_turns(t, where, data) -> list[str]:
    import catalog
    if not isinstance(t, dict) or t.get("type") not in catalog.TURNS:
        return [f"{where}: turns must be {{type: {' | '.join(catalog.TURNS)}, …}}"]
    e, out = catalog.TURNS[t["type"]], []
    known = {"type"} | {p["name"] for p in e["params"]}
    out += [f"{where}: '{e['label']}' has no {k!r}" for k in t if k not in known]
    for p in e["params"]:
        v = t.get(p["name"])
        if p.get("required") and (v is None or v == "" or v == []):
            out.append(f"{where}: '{e['label']}' needs {p['label']}")
        elif p["kind"] == "choice" and v is not None and str(v).lower() not in [c[0] for c in p["choices"]]:
            out.append(f"{where}: '{e['label']}': {p['label']} is one of {', '.join(c[0] for c in p['choices'])}")
        elif p["kind"] == "prompt" and v and v not in (data.get("prompts") or {}):
            out.append(f"{where}: no prompt {v!r}")
    return out


def _phase_steps_problems(steps, where, data, in_event=True) -> list[str]:
    """Phase-only steps where they can't work: "For each" below the top of an event, phase steps in the turn block."""
    import rules_engine
    out = []

    def walk(n, top):
        if isinstance(n, list):
            for x in n:
                walk(x, top)
        elif isinstance(n, dict):
            t = n.get("type")
            if t == "for_each" and not (in_event and top):
                out.append(f"{where}: “For each” goes at the top of an event")
            elif t in rules_engine.PHASE_STEPS and t != "for_each" and not in_event:
                out.append(f"{where}: {t} only works in the phase's events")
            if t == "for_each" and n.get("of", "characters") not in ("characters", "places"):
                out.append(f"{where}: “For each” is of characters or places")
            if t == "use_action" and n.get("action") not in (data.get("actions") or {}):
                out.append(f"{where}: no action {n.get('action')!r}")
            for k, v in n.items():
                if k != "type":
                    walk(v, False)
    for x in steps:
        walk(x, True)
    return out


def validate_steps(hs, where, data, per_character=False, place=False) -> list[str]:
    """Problems with a list of steps (phase hooks, place events). per_character: the steps are
    about one character ({who}); place: about one place ("place" means it)."""
    problems = []
    actions = data.get("actions") or {}
    pfields = ((data.get("place_sheet") or {}).get("fields") or {}) if isinstance(data.get("place_sheet"), dict) else {}
    wfields = ((data.get("world_sheet") or {}).get("fields") or {}) if isinstance(data.get("world_sheet"), dict) else {}
    for i, h in enumerate(hs if isinstance(hs, list) else [None], 1):
        w = f"{where}, step {i}"
        if not isinstance(h, dict) or h.get("type") not in HOOK_TYPES:
            problems.append(f"{w}: type must be one of {', '.join(HOOK_TYPES)}")
            continue
        who = h.get("who", "once")
        if who not in WHO:
            problems.append(f"{w}: who must be one of {', '.join(WHO)}")
        about_who = per_character or who == "each"
        about_place = place or who == "each_place"
        if per_character and who == "each_place":
            problems.append(f"{w}: “for each place” doesn't go with a character's turn")
        if h["type"] == "action" and h.get("action") not in actions:
            problems.append(f"{w}: no action {h.get('action')!r}")
        if h["type"] == "action" and not about_who:
            problems.append(f"{w}: rolling an action needs a character (a turn, or “for each character”)")
        if h["type"] in ("ask_gm", "ask_character") and not str(h.get("text") or "").strip():
            problems.append(f"{w}: the question is empty")
        if h["type"] == "ask_character" and not h.get("choices"):
            problems.append(f"{w}: a question to the character needs choices")
        if h["type"] == "ask_character" and not about_who:
            problems.append(f"{w}: a question to the character needs a character (a turn, or “for each character”)")
        if h["type"] in ("change", "trait"):
            on = h.get("on", "place")
            if on not in ON:
                problems.append(f"{w}: on must be one of {', '.join(ON)}")
            elif on == "who" and not about_who:
                problems.append(f"{w}: changing “the character” needs a character (a turn, or “for each character”)")
            elif on == "place" and not about_place and not about_who:
                problems.append(f"{w}: changing “the place” needs a place (a place event, “for each place”, or a character's place)")
        if h["type"] == "change":
            path = str(h.get("path") or "")
            if not path:
                problems.append(f"{w}: which stat?")
            elif h.get("on", "place") == "place" and pfields and path.split(".")[0] not in pfields:
                problems.append(f"{w}: the place sheet has no stat {path}")
            elif h.get("on") == "world" and wfields and path.split(".")[0] not in wfields:
                problems.append(f"{w}: the world sheet has no stat {path}")
            if h.get("op", "add") not in ("add", "sub", "set"):
                problems.append(f"{w}: op must be add, sub or set")
        if h["type"] == "trait" and not str(h.get("trait") or "").strip():
            problems.append(f"{w}: which trait?")
        if h["type"] == "spawn" and not str(h.get("what") or "").strip():
            problems.append(f"{w}: spawn what (a roll table or a sheet)?")
        lines = list(h.get("lines") or []) + [x for c in h.get("choices") or [] if isinstance(c, dict)
                                             for x in c.get("lines") or []]
        for line in lines:
            line = str(line).strip()
            if line.startswith("/") and line.split()[0].lower() not in HOOK_COMMANDS:
                problems.append(f"{w}: {line.split()[0]} can't be used here (use {', '.join(HOOK_COMMANDS)})")
            if "{who}" in line and not about_who:
                problems.append(f"{w}: {{who}} needs a character (a turn, or “for each character”)")
            if "{place}" in line and not about_place and not about_who:
                problems.append(f"{w}: {{place}} needs a place (a place event, or “for each place”)")
    return problems


def allows(phase, action) -> bool:
    """May `action` (an Action, or a built-in id) be used in `phase`?"""
    if not phase:
        return True
    aid = action if isinstance(action, str) else action.id
    tags = [] if isinstance(action, str) else [str(t).lower() for t in (action.raw.get("tags") or [])]
    names = {aid} | {"#" + t for t in tags}
    if names & set(phase["deny"]):
        return False
    return phase["allow"] is None or bool(names & set(phase["allow"]))


# ----------------------------------------------------------------------
# Mixin for GMInterface
# ----------------------------------------------------------------------
class PhaseMixin:
    @property
    def phase_path(self):
        return self.agent.scenes_active_dir / PHASE_FILE

    def phase_defs(self) -> dict:
        return phases_of(self.ruleset)

    def load_phase(self) -> dict | None:
        try:
            st = json.loads(self.phase_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return st if isinstance(st, dict) and st.get("id") else None

    def save_phase(self, st):
        txn = self.journal.current
        if txn:
            txn.snapshot_sheet(self.phase_path)
        if st is None:
            self.phase_path.unlink(missing_ok=True)
        else:
            self.phase_path.write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")

    def phase_now(self):
        """(definition, state) of the running phase, or (None, None)."""
        st = self.load_phase()
        if not st:
            return None, None
        d = self.phase_defs().get(st["id"])
        return (d, st) if d else (None, None)

    def phase_allows(self, action) -> bool:
        d = self.phase_now()[0]
        if d and d["chooser"] and not getattr(self, "_ordering", False) and not isinstance(action, str) \
                and any(s.get("through") == action.id for s in d["stages"]):
            return False                       # orders go through the chooser's decision
        told = self.phase_told()
        if told and (action if isinstance(action, str) else action.id) != told:
            return False                       # they were told what to do
        return allows(d, action)

    def has_to_act(self, name) -> bool:
        """It's their go, in a phase where just talking isn't a go ("must_act")."""
        d, st = self.phase_now()
        if self.is_out(name):                  # a go given while out of play (last words): talking is the go
            return False
        return bool(d and d["must_act"] and (d["order"] == "free" or name == self._phase_current_name(st)))

    def may_comment(self, name) -> str:
        """The text of the "comment" option, when `name` can say something before choosing ("" : no):
        once a turn, on their go, when there's something to comment on."""
        from player_turn import COMMENT, COMMENT_TEXT
        d, st = self.phase_now()
        if not d or not d["comment"] or getattr(self, "_commented", None) == name or COMMENT in self.ruleset.actions \
                or self.phase_told(name) or (d["order"] != "free" and name != self._phase_current_name(st)) or not self.last_action(name):
            return ""
        return d["comment"] if isinstance(d["comment"], str) else COMMENT_TEXT

    def with_orders(self, name, gm_input) -> str:
        """What you said, plus why the chooser sent `name`: they should act on it; and the phase's hints.
        With the option story_results, it starts with what happened since their last turn."""
        import utils
        happened = utils.what_happened(self.agent.read_active_scene(), name) \
            if utils.STORY_RESULTS and self.turn_part("happened", name) else ""
        if happened:
            gm_input = f"What just happened: {happened}\n\n{gm_input}".strip()
        d, st = self.phase_now()
        pid = self.turn_prompt_id(name)
        own = []
        if d and name == self._phase_current_name(st) and not st.get("choosing") and not st.get("decided"):
            from threats import Threats
            board = self.board_for(name)
            warn = Threats(self.ruleset, name, self.state_for).now(board) if board else ""
            for text in ([warn] if warn else []) + self.phase_hints(d, name):
                gm_input = f"{gm_input}\n\n({text})".strip()
            own = self.phase_blocks(d, name)                   # the turn prompt's own blocks
        elif pid != "turn" and (not d or pid != d.get("prompt")):
            own = self.phase_blocks({"prompt": pid}, name)     # a card's prompt ("Use another prompt"): its blocks too
        for text in self.prompt_lines(name, pid, own):         # with the cards' lines, in the prompt's order
            gm_input = f"{gm_input}\n\n{text}".strip()
        w = st.get("why") if d else None
        if not w or name != self._phase_current_name(st) or st.get("choosing"):
            return gm_input
        line = (f"(You chose to go yourself now, because: “{w['why']}” Do that.)" if w["by"] == name else
                f"(Your orders from {w['by']}: “{w['why']}” Choose the action, and what to do with it, that carry this out.)")
        return f"{gm_input}\n\n{line}".strip()

    def phase_blocks(self, d, name) -> list[str]:
        """The blocks of the phase's turn prompt ("prompt"), for `name` now: those whose "if" holds, values worked out."""
        pid = self.turn_prompt_id(name) if name in self.agent.character_names else d.get("prompt")
        pid = pid if pid != "turn" else d.get("prompt")
        p = (self.ruleset.data.get("prompts") or {}).get(pid) if pid else None
        blocks = p.get("blocks") if isinstance(p, dict) and isinstance(p.get("blocks"), list) else []
        return self._blocks_text(blocks, name)

    def _blocks_text(self, blocks, name) -> list[str]:
        from rules_engine import ActionContext, RuleError, _Missing, evaluate
        from ruleset import Action
        out, state, a = [], self.state_for(name) or {}, Action("block", {})
        for b in blocks:
            if not isinstance(b, dict):
                continue
            ctx = ActionContext(self.ruleset, a, name, state)
            try:
                if b.get("if") is not None and not evaluate(b["if"], ctx):
                    continue
                vals = b.get("values") if isinstance(b.get("values"), dict) else {}
                for k, spec in vals.items():
                    v = evaluate(spec, ctx)
                    ctx.vars[k] = "" if v is None or v is False else v
                if any(m.strip() in vals and ctx.vars.get(m.strip()) in ("", 0) for m in re.findall(r"\{([^{}]+)\}", str(b.get("text") or ""))):
                    continue                       # a value it shows is empty: nothing to say
                text = str(ctx.render(str(b.get("text") or ""))).strip()
            except (RuleError, _Missing, ValueError, TypeError, KeyError, ZeroDivisionError) as e:
                console.print(f"[yellow]Prompt block for {escape(name)}: {escape(str(e))}[/yellow]")
                continue
            if text:
                out.append(text)
        return out

    def phase_values(self) -> dict | None:
        """The running phase as formulas read it (phase.*), or None. turn / turns: this round's turns, counted
        so far / in all (as far as can be told now; 0 in a free order); last_round, last_turn: true or false."""
        d, st = self.phase_now()
        if not d or getattr(self, "_phase_valuing", False):
            return None
        self._phase_valuing = True
        try:
            rnd, rounds = st.get("round", 1), self._rounds(d, st)
            turn = turns = 0
            if d["order"] == "alternate":
                from rules_engine import value_of
                from ruleset import Action
                done = list(st.get("done") or [])
                cur = self._phase_current_name(st)
                ifs = [s.get("if") for s in d["stages"]] or [None]
                fits = lambda n: any(c is None or value_of(self.ruleset, Action("order", {}), c, n, self.state_for(n) or {}) for c in ifs)   # noqa: E731
                left = [n for n in self.in_play() if n not in done and any(self._on_side(d, self.state_for(n), s) for s in d["groups"]) and fits(n)]
                turn = len(done) + (1 if cur and cur not in done else 0)
                turns = len(done) + len(left)
            elif st.get("order"):
                turn, turns = st.get("index", 0) + 1, len(st["order"])
            last_round = bool(rounds) and rnd >= rounds
            return {"id": d["id"], "name": d["name"], "round": rnd, "rounds": rounds or 0, "last_round": last_round,
                    "turn": turn, "turns": turns, "last_turn": last_round and turns > 0 and turn >= turns}
        finally:
            self._phase_valuing = False

    def phase_hints(self, d, name) -> list[str]:
        """The phase's hints that hold for `name` now."""
        from rules_engine import ActionContext, RuleError, _Missing, value_of
        from ruleset import Action
        out, state, a = [], self.state_for(name) or {}, Action("hint", {})
        for h in d["hints"]:
            if h.get("if") is not None and not value_of(self.ruleset, a, h["if"], name, state):
                continue
            try:
                out.append(str(ActionContext(self.ruleset, a, name, state).render(str(h.get("text") or ""))).strip())
            except (RuleError, _Missing):
                continue
        if d.get("block"):                         # the new form: steps that "say" lines
            import copy
            from rules_engine import evaluate
            ctx = ActionContext(self.ruleset, Action("block", {"name": d["name"]}), name, copy.deepcopy(state))
            ctx.preview = True
            board = self.board_for(name) if hasattr(self, "board_for") else None
            if board is not None:
                ctx._board = board
            try:
                evaluate({"type": "sequence", "steps": d["block"]}, ctx)
                out += [str(x).strip() for x in ctx.said]
            except (RuleError, _Missing, TypeError, KeyError, ZeroDivisionError) as e:
                console.print(f"[yellow]{escape(d['name'])}, turn block: {escape(str(e))}[/yellow]")
        return [x for x in out if x]

    def phase_told(self, name=None) -> str | None:
        """The action the chooser gave the one whose turn it is (`name`, when given), or None."""
        d, st = self.phase_now()
        if not d or not st.get("told") or (name and name != self._phase_current_name(st)):
            return None
        return st["told"]

    # -- turn order -------------------------------------------------------
    def _phase_order(self, d, st, roll=True) -> list[str]:
        present = [n for n in self.agent.character_names if n in set(self.present_names())]
        if d["order"] == "initiative":
            from rules_engine import value_of
            from ruleset import Action
            init = dict(st.get("init") or {})
            for n in present:
                if roll or n not in init:
                    v = value_of(self.ruleset, Action("initiative", {}), d["initiative"], n, self.state_for(n) or {})
                    init[n] = v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0
            st["init"] = init
            return sorted(present, key=lambda n: (-init[n], present.index(n)))
        if d["order"] == "groups":
            rank = {g: i for i, sid in enumerate(d["groups"]) for g in d["members"].get(sid, [sid])}
            kind = lambda n: self.ruleset.category_of(self.state_for(n))   # noqa: E731
            return sorted(present, key=lambda n: (rank.get(kind(n), len(rank)), present.index(n)))
        return []

    # -- order "alternate": sides take turns, one character each ------------------
    def _on_side(self, d, state, side) -> bool:
        """Does this character's group belong to that side of the phase?"""
        return self.ruleset.category_of(state) in d.get("members", {}).get(side, [side])

    def in_play(self) -> list[str]:
        """Who can take a turn: in the scene and not out; the running phase says whether
        characters, groups (factions) or everyone play."""
        here = set(self.present_names())
        turns = getattr(self.ruleset, "takes_turns", lambda s: True)
        isg = getattr(self.ruleset, "is_group", lambda s: False)
        ents = getattr(self.ruleset, "entities", None) or {}
        if not any(isinstance(e, dict) and e.get("is_group") for e in ents.values()):   # no factions: as before
            return [n for n in self.agent.character_names if n in here and not self.is_out(n) and turns(self.state_for(n))]
        try:
            stamp = self.phase_path.stat().st_mtime_ns
        except OSError:
            stamp = None
        cached = getattr(self, "_plays_cache", None)
        if cached and cached[0] == stamp and cached[1] is self.ruleset:
            plays = cached[2]
        else:                                  # (read once per phase change: in_play is called often)
            d, _ = self.phase_now()
            plays = (d or {}).get("plays", "characters")
            self._plays_cache = (stamp, self.ruleset, plays)
        out = []
        for n in self.agent.character_names:
            st = self.state_for(n)
            g = isg(st)
            if g and plays == "characters" or not g and plays == "groups":
                continue
            if (g or n in here) and not self.is_out(n) and (g or turns(st)):
                out.append(n)
        return out

    def phase_candidates(self, d, st, side=None) -> list[str]:
        """Who of `side` (the one whose turn it is) can act now, most wanted first."""
        from rules_engine import value_of
        from ruleset import Action
        side = side or st.get("side")
        done, stages = set(st.get("done") or []), d["stages"] or [{}]
        stage = stages[min(st.get("stage", 0), len(stages) - 1)]
        ask = lambda spec, n: value_of(self.ruleset, Action("order", {}), spec, n, self.state_for(n) or {})   # noqa: E731
        out = [n for n in self.in_play() if n not in done and self._on_side(d, self.state_for(n), side)
               and (stage.get("if") is None or ask(stage["if"], n))]
        if d["pick"] is not None:
            rank = {n: ask(d["pick"], n) for n in out}
            num = lambda v: v if isinstance(v, (int, float)) else 0                   # noqa: E731
            out.sort(key=lambda n: -num(rank[n]))
        return out

    # -- "chooser": someone decides who goes next -------------------------------
    def phase_chooser(self, d, side) -> str | None:
        """Who decides for this side: the highest of the formula (0 or less: not them), acted or not."""
        from rules_engine import value_of
        from ruleset import Action
        if not d["chooser"]:
            return None
        best = None
        for n in self.in_play():
            st = self.state_for(n) or {}
            if not self._on_side(d, st, side):
                continue
            v = value_of(self.ruleset, Action("order", {}), d["chooser"].get("who", 1), n, st)
            v = v if isinstance(v, (int, float)) else 0
            if v > 0 and (best is None or v > best[0]):
                best = (v, n)
        return best[1] if best else None

    def phase_options(self, d, st) -> tuple[list[dict], list[dict]]:
        """(who can go now, who hasn't acted but can't go yet): [{"label", "name", "via", "action"}].
        via: who orders them, with the stage's "through" action (None: they act on their own).
        action: what they'd do, when the chooser decides that too ("actions": one option for each)."""
        import action_table
        stages = d["stages"] or [{}]
        through = stages[min(st.get("stage", 0), len(stages) - 1)].get("through")
        cands = self.phase_candidates(d, st)
        opts = {n: {"name": n, "via": None} for n in cands}
        if through:
            reach, self._ordering = {}, True
            try:
                for s in cands:
                    e = next((x for x in action_table.available(self, s) if x["id"] == through), None)
                    reach[s] = [t for t in (e["targets"] if e else []) if t not in opts and t not in (st.get("done") or [])]
            finally:
                self._ordering = False
            for s in sorted(reach, key=lambda s: len(reach[s])):      # the one with the fewest others to order
                for t in reach[s]:
                    opts.setdefault(t, {"name": t, "via": s})
        from rules_engine import value_of
        from ruleset import Action
        later = [s.get("if") for s in stages[st.get("stage", 0):]]       # no turn at all in this phase: not listed
        fits = lambda n: any(c is None or value_of(self.ruleset, Action("order", {}), c, n, self.state_for(n) or {}) for c in later)   # noqa: E731
        side, done = st.get("side"), set(st.get("done") or [])
        wait = [{"name": n, "via": None} for n in self.in_play() if n not in opts and n not in done
                and self._on_side(d, self.state_for(n), side) and fits(n)]
        for o in [*opts.values(), *wait]:
            o.update(label=o["name"], action=None)
        out = list(opts.values())
        if d["chooser"] and d["chooser"].get("actions"):
            each = []
            for o in out:
                acts = [e for e in action_table.available(self, o["name"]) if e["id"] != through]
                each += [{**o, "label": f"{o['name']}: {e['name']}", "action": e["id"], "targets": e["targets"]} for e in acts] or [o]
            out = each
        return out, wait

    def phase_choosing(self):
        """(definition, state) while someone is to decide who goes next, else (None, None)."""
        d, st = self.phase_now()
        return (d, st) if d and st.get("choosing") else (None, None)

    def phase_choice(self) -> dict:
        """The decision at hand, with the prompt's lines about everyone: {who, prompt, options, waiting}."""
        d, st = self.phase_choosing()
        who, p = self._phase_current_name(st), self.custom_prompt(d["chooser"].get("prompt"))
        opts, wait = self.phase_options(d, st)
        stage = (d["stages"] or [{}])[min(st.get("stage", 0), len(d["stages"] or [{}]) - 1)]
        can_order, reach = self._who_can_order(opts)
        for o in opts:
            o["note"] = f"ordered by {o['via']}" if o["via"] else "" if o["action"] else "acts on their own"
            if o["name"] in can_order:
                o["note"] = f"can give an order to: {', '.join(can_order[o['name']])}" if can_order[o["name"]] else "nobody to give an order to right now: acts alone"
            o["lines"] = self.option_lines(p, o["name"], who, o["note"],
                                           o["action"], o.get("targets") or ())
            for t in can_order.get(o["name"], ()):      # what they could have each one do
                o["lines"] += self.option_lines(p, t, who, lines=p["each"].get("ordered") or [])
        for o in wait:
            o["lines"] = self.option_lines(p, o["name"], who, f"could be ordered by: {', '.join(reach[o['name']])}" if o["name"] in reach
                                           else "nobody can order them right now: they go later" if stage.get("through") or can_order else "goes later")
        return {"who": who, "prompt": p, "options": opts, "waiting": wait}

    def _who_can_order(self, opts) -> tuple[dict, dict]:
        """({officer: [who they could give an order to]}, the same the other way round), for those of
        `opts` who have an action that gives orders (orders.py)."""
        import action_table
        from orders import order_param
        giving = [i for i, a in self.ruleset.actions.items() if order_param(a) and self.phase_allows(a)]
        can, back = {}, {}
        if giving:
            was, self._goals_off = getattr(self, "_goals_off", False), True
            try:
                for o in opts:
                    if o["action"] or o["via"]:
                        continue
                    hit = [e for e in action_table.available(self, o["name"]) if e["id"] in giving]
                    if hit or any(self.ruleset.category_of(self.state_for(o["name"])) and self._gives_orders(o["name"], i) for i in giving):
                        can[o["name"]] = [t for e in hit for t in e["targets"]]
                        for t in can[o["name"]]:
                            back.setdefault(t, []).append(o["name"])
            finally:
                self._goals_off = was
        return can, back

    def _gives_orders(self, name, aid) -> bool:
        """Is giving orders something they ever do? (the action's "who", when it has one)"""
        from rules_engine import value_of
        a = self.ruleset.actions[aid]
        spec = a.raw.get("who")
        return spec is not None and bool(value_of(self.ruleset, a, spec, name, self.state_for(name) or {}))

    def phase_pick(self, label, act=True, why="") -> bool:
        """Inside an undo step: this option goes next (ordered by someone, when that's how). When the
        chooser also said what to do, they can do only that; with nothing left to choose or aim at
        (Stand by) it's done at once. act=False: only who, they decide the rest."""
        d, st = self.phase_choosing()
        o = next((x for x in self.phase_options(d, st)[0] if x["label"] == label), None) if d else None
        if not o:
            return False
        name, boss = o["name"], self._phase_current_name(st)
        st["choosing"] = False
        if o["via"]:
            through = d["stages"][min(st.get("stage", 0), len(d["stages"]) - 1)]["through"]
            st["order"][st["index"]] = o["via"]
            self.save_phase(st)
            if self.resolve_and_record(o["via"], {"intent": "", "action": through, "target": name, "args": {}}) is None:
                return False
            d, st = self.phase_now()
            st["done"].append(o["via"])
            st["queue"] = [n for n in st.get("queue") or [] if n != name]
            st["order"].append(name)
            st["index"], st["ordered"] = len(st["order"]) - 1, True
        else:
            st["order"][st["index"]] = name
        if o["action"] and act:
            st["told"], st["ordered"] = o["action"], True
        st["why"] = {"by": boss, "why": why} if why else None
        self.save_phase(st)
        self._set_active(name)
        a = self.ruleset.actions.get(st.get("told"))
        if a is not None and (a.target or "none") == "none" and not a.llm_params():
            self.battle_stay_effects(name)
            self.phase_turn_start(name)
            if self.resolve_and_record(name, {"intent": "", "action": a.id, "target": "", "args": {}}) is None:
                return False
            self.place_turn_done(name)
            self.phase_turn_done(name)
            return True
        console.print(f"[cyan]Next: {escape(name)}[/cyan]")
        return True

    def chooser_turn(self, gm_input="") -> bool:
        """The chooser's model decides who goes next (one call, nothing else). One undo step."""
        import action_table
        c = self.phase_choice()
        who = c["who"]
        if action_table.reasoning_of(self, who)[0]:
            pick, why = self.ask_prompt(c["prompt"]["id"], who, [(o["label"], o["lines"]) for o in c["options"]],
                                        [(o["label"], o["lines"]) for o in c["waiting"]], "Who goes next?", gm_input)
        else:
            pick, why = random.choice(c["options"])["label"], ""
        line = self.result_line(c["prompt"], who, pick, why)
        self._write(f"*{line}*")
        console.print(f"[cyan]{escape(line)}[/cyan]")
        return self.phase_pick(pick, why=why)

    def _alt_next(self, d, st) -> str | None:
        """The next one to act (or to choose who does), or None: the round is over."""
        st["choosing"], st["told"], st["why"], st["decided"] = False, None, None, None
        while st.get("queue"):                     # someone was given an order: they act right away
            n = st["queue"].pop(0)
            if n in (st.get("again") or []):       # one more go, whatever (their last words)
                st["again"] = [x for x in st["again"] if x != n]
                st["ordered"] = True
                return n
            if n in self.in_play() and n not in st["done"]:
                st["ordered"] = True
                o = (st.get("orders") or {}).pop(n, None)
                if o:                              # told exactly what to do (orders.py)
                    st["told"], st["decided"] = o["action"], o
                return n
        st["ordered"] = False
        sides = d["groups"]
        while st["stage"] < max(1, len(d["stages"])):
            i = sides.index(st["side"]) if st["side"] in sides else 0
            for s in sides[i:] + sides[:i]:
                who = self.phase_candidates(d, st, s)
                if who:
                    st["side"] = s
                    boss = self.phase_chooser(d, s)
                    if boss:
                        self.save_phase(st)        # (what's possible is read from the phase as it is now)
                    if boss and len(self.phase_options(d, st)[0]) > 1:
                        st["choosing"] = True
                        return boss
                    return who[0]
                st["finished"] = st.get("finished") or s
            st["stage"] += 1
            st["side"], st["finished"] = st.get("finished") or st["first"], None
        return None

    def _alt_begin(self, d, st, first):
        if first:
            was = st.pop("was_first", None)         # "same": whoever started the phase before this one
            st["first"] = d["first"] if d["first"] in d["groups"] else \
                was if d["first"] == "same" and was in d["groups"] else self._roll_off(d["groups"])
        st.update(done=[], queue=[], orders={}, stage=0, side=st["first"], finished=None, index=0)
        n = self._alt_next(d, st)
        st["order"] = [n] if n else []

    def _roll_off(self, groups) -> str:
        left = list(groups)
        while len(left) > 1:
            r = {g: random.randint(1, 6) for g in left}
            left = [g for g in left if r[g] == max(r.values())]
            line = "Roll-off: " + ", ".join(f"{self.ruleset.category_name(g)} {v}" for g, v in r.items()) \
                + (f". {self.ruleset.category_name(left[0])} goes first" if len(left) == 1 else ". Again")
            self._write(f"*{line}.*")
            console.print(f"[cyan]{escape(line)}.[/cyan]")
        return left[0]

    def phase_choose(self, name) -> bool:
        """`name` acts instead of the one picked, when their side could pick them."""
        d, st = self.phase_now()
        if not d or d["order"] != "alternate" or not st.get("order") or self._phase_current_name(st) == name:
            return bool(d) and self._phase_current_name(st) == name
        if st.get("choosing"):
            return False
        if st.get("ordered") or name not in self.phase_candidates(d, st):
            return False
        st["order"][st["index"]] = name
        self.save_phase(st)
        self._set_active(name)
        return True

    def phase_order_next(self, names, orders=None, by=None, again=None):
        """An action told these characters to act next ("activate"); orders: {name: what to do}.
        again: those who act next even if they've acted this round or are out of play (last words)."""
        again = set(again or ())
        d, st = self.phase_now()
        if d and d["order"] == "alternate":
            for n, label in (orders or {}).items():
                o = self.order_from(n, label) if label else None
                if o and n not in st["done"]:
                    st["orders"] = {**(st.get("orders") or {}), n: {**o, "by": by}}
            st["queue"] = (st.get("queue") or []) + [n for n in names if n not in st["done"] or n in again]
            if again:
                st["again"] = list(dict.fromkeys([*(st.get("again") or []), *again]))
            self.save_phase(st)
        elif names:
            self._set_active(names[0])

    # -- winning -----------------------------------------------------------------
    def _side_value(self, spec, side):
        from rules_engine import value_of
        from ruleset import Action
        return value_of(self.ruleset, Action("victory", {}), spec, "", {}, side=side)

    def _write(self, text, d=None):
        """A line of the phase machinery into the scene, marked with the phase that wrote it (web UI: right-click → its rule)."""
        pid = (d or {}).get("id") if isinstance(d, dict) else None
        if not pid:
            st = self.load_phase()
            pid = st.get("id") if isinstance(st, dict) else None
        self.agent.append_to_active_scene(text, src=f"phase:{pid}" if pid else None)

    def _announce(self, line):
        self._write(f"**{line}**")
        console.print(f"[bold green]{escape(line)}[/bold green]")

    def _check_lost(self, d, st, spec=None, mark=None) -> bool:
        """A side has lost: the phase ends. True when it did. spec / mark: from the step "A side has lost"."""
        spec = d["victory"].get("lost") if spec is None else spec
        mark = bool(d["checkpoint"]) if mark is None else mark
        if spec is None or d["order"] not in ("groups", "alternate"):
            return False
        lost = [g for g in d["groups"] if self._side_value(spec, g) is True]
        left = [g for g in d["groups"] if g not in lost]
        if not lost or len(left) > 1:
            return False
        if mark:                             # who won opens the next checkpoint: never lost in a summary
            self._checkpoint_once()
        self._announce(f"{self.ruleset.category_name(left[0])} wins: {', '.join(map(self.ruleset.category_name, lost))} "
                       f"{'has' if len(lost) == 1 else 'have'} lost." if left else "Everyone has lost: a draw.")
        self._phase_end(d, st, marked=True)
        return True

    def _score_spec(self, d):
        """What a side scores: the old "victory", or the first "Declare the winner" step in the events."""
        if d["victory"].get("score") is not None:
            return d["victory"]["score"]

        def find(n):
            if isinstance(n, list):
                return next((x for x in map(find, n) if x is not None), None)
            if isinstance(n, dict):
                if n.get("type") == "declare_winner":
                    return n.get("score")
                return next((x for x in map(find, n.values()) if x is not None), None)
            return None
        return find(list(d["events"].values()))

    def _checkpoint_once(self):
        """A new checkpoint, unless this undo step already started one."""
        txn = self.journal.current
        if txn is not None and txn.meta.get("checkpoint"):
            return
        self.mark_checkpoint()

    def _score(self, d, spec=None):
        spec = d["victory"].get("score") if spec is None else spec
        if spec is None or d["order"] not in ("groups", "alternate"):
            return
        pts = {g: self._side_value(spec, g) for g in d["groups"]}
        pts = {g: v if isinstance(v, (int, float)) else 0 for g, v in pts.items()}
        best = [g for g in pts if pts[g] == max(pts.values())]
        name = self.ruleset.category_name
        tally = ", ".join(f"{name(g)} {v:g}" for g, v in pts.items())
        self._announce(f"{name(best[0])} wins ({tally})." if len(best) == 1 else f"A draw ({tally}).")

    def _set_active(self, name):
        names = self.agent.character_names
        if name in names:
            self.agent.active_character_index = names.index(name)

    def _phase_current_name(self, st):
        order = st.get("order") or []
        i = st.get("index", 0)
        return order[i] if 0 <= i < len(order) else None

    # -- starting, ending ------------------------------------------------
    def phase_start(self, pid) -> bool:
        defs = self.phase_defs()
        d = defs.get(pid) or next((x for x in defs.values() if x["name"].lower() == str(pid).lower()), None)
        if not d:
            console.print(f"[red]No phase {escape(str(pid))} in {escape(self.ruleset.name)}.[/red]")
            return False
        self.journal.begin(f"Phase: {d['name']}")
        try:
            old_d, old_st = self.phase_now()
            if old_d:
                self._phase_end(old_d, old_st, go_next=False)
            self._phase_begin(d, prev_mode=(old_st or {}).get("prev_mode"))
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        return True

    def _phase_begin(self, d, prev_mode=None, was_first=None):
        st = {**({"was_first": was_first} if was_first else {}), "id": d["id"], "round": 1, "order": [], "index": 0, "init": {},
              "prev_mode": prev_mode if prev_mode is not None else self.current_submode}
        if d["mode"] and d["mode"] != self.current_submode:
            self.set_submode(d["mode"])
        self.save_phase(st)
        self._write(f"*— {d['name']} —*", d)
        console.print(f"[bold cyan]Phase: {escape(d['name'])}[/bold cyan]")
        if self._run_hooks(d, st, "phase_start"):
            return
        self._round_begin(d, st, first=True)

    def _round_begin(self, d, st, first=False):
        if d["order"] == "alternate":
            self._alt_begin(d, st, first)
        elif d["order"] != "free":
            st["order"] = self._phase_order(d, st, roll=first or d["reroll"])
            st["index"] = 0
            if d["order"] == "initiative":
                console.print("[cyan]Initiative: " + ", ".join(f"{escape(n)} {st['init'][n]:g}" for n in st["order"]) + "[/cyan]")
        self.save_phase(st)
        if self._run_hooks(d, st, "round_start"):
            return
        self.card_events("round_start")              # conditions' and traits' own steps (modifiers.py)
        if st["order"]:
            self._set_active(st["order"][0])

    def phase_end(self, go_next=True) -> bool:
        """End the running phase (its end hooks); then its next phase starts, if it has one."""
        d, st = self.phase_now()
        if not d:
            console.print("[yellow]No phase is running.[/yellow]")
            return False
        self.journal.begin(f"End of {d['name']}")
        try:
            self._phase_end(d, st, go_next=go_next)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        return True

    def _phase_end(self, d, st, go_next=True, marked=False):
        st["ending"] = True                  # ("A side has lost" does nothing now)
        self._run_hooks(d, st, "phase_end")
        if d["checkpoint"] and not marked:   # ("round": the last one ends with the phase)
            self.mark_checkpoint()
        nid = self._next_of(d, st)
        nxt = self.phase_defs().get(nid) if go_next and nid else None
        self.save_phase(None)
        console.print(f"[cyan]{escape(d['name'])} ends.[/cyan]")
        if st.get("prev_mode") and d["mode"] and self.current_submode == d["mode"]:
            self.set_submode(st["prev_mode"])    # the mode from before the phase (the next one may set its own)
        if nxt:
            self._phase_begin(nxt, prev_mode=st.get("prev_mode"), was_first=st.get("first"))

    def phase_round_end(self) -> bool:
        """End the round now (button / command): end-of-round hooks, then the next round."""
        d, st = self.phase_now()
        if not d:
            console.print("[yellow]No phase is running.[/yellow]")
            return False
        self.journal.begin(f"{d['name']}: end of round {st['round']}")
        try:
            self._round_end(d, st)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        return True

    def _round_end(self, d, st):
        if self._run_hooks(d, st, "round_end"):
            return
        self.card_events("round_end")
        rounds = self._rounds(d, st)
        last = rounds and st["round"] >= rounds
        if d["checkpoint"] == "round" or (d["checkpoint"] and last):
            self.mark_checkpoint()
        if last:
            self._score(d)
            self._phase_end(d, st, marked=True)
            return
        st["round"] += 1
        self._write(f"*— {d['name']}, round {st['round']}" + (f" of {rounds}" if rounds else "") + " —*", d)
        console.print(f"[cyan]{escape(d['name'])}: round {st['round']}[/cyan]")
        self._round_begin(d, st)

    # -- turns -------------------------------------------------------------
    def phase_turn_start(self, speaker):
        """Inside the turn's undo step, before the character decides."""
        self.phase_choose(speaker)           # sides take turns: you picked this one of your side
        d, st = self.phase_now()
        if d:
            self._run_hooks(d, st, "turn_start", who=speaker)

    def phase_turn_done(self, speaker):
        """Inside the turn's undo step, after it's resolved: end-of-turn hooks, then the next in order."""
        d, st = self.phase_now()
        if not d:
            return
        if self._run_hooks(d, st, "turn_end", who=speaker):
            return
        d, st = self.phase_now()             # a hook may have changed it
        if d and self._check_lost(d, st):
            return
        if d and st.get("order") and self._phase_current_name(st) == speaker:
            self._phase_advance(d, st)

    def _phase_advance(self, d, st):
        if d["order"] == "alternate":
            cur = self._phase_current_name(st)
            if cur and cur not in st["done"] and cur not in (st.get("queue") or []):   # (or they act once more)
                st["done"].append(cur)
            if not st.get("queue"):          # the other side's go (an order given is part of the same go)
                side = st["side"]
                if not st.get("finished") and not self.phase_candidates(d, st, side):
                    st["finished"] = side
                sides = d["groups"]
                st["side"] = sides[(sides.index(side) + 1) % len(sides)]
            nxt = self._alt_next(d, st)
            if not nxt:
                self._round_end(d, st)
                return
            st["order"].append(nxt)
            st["index"] = len(st["order"]) - 1
            self.save_phase(st)
            self._set_active(nxt)
            console.print(f"[cyan]{escape(nxt)} decides[/cyan]" if st.get("choosing") else f"[cyan]Next: {escape(nxt)}[/cyan]")
            return
        here = set(self.in_play())
        order = st["order"]
        i = st.get("index", 0) + 1
        while i < len(order) and order[i] not in here:
            i += 1                           # left the scene meanwhile: skipped
        if i >= len(order):
            self._round_end(d, st)
            return
        st["index"] = i
        self.save_phase(st)
        self._set_active(order[i])
        console.print(f"[cyan]Next: {escape(order[i])}[/cyan]")

    def phase_skip(self) -> bool:
        """Next, in an ordered phase: the current character's turn is skipped."""
        d, st = self.phase_now()
        if not d or not st.get("order"):
            return False
        cur = self._phase_current_name(st)
        self.journal.begin(f"{d['name']}: {cur or 'turn'} skipped")
        try:
            if st.get("choosing"):           # no decision: the first one they could pick
                self.phase_pick(self.phase_options(d, st)[0][0]["label"], act=False)
                self.journal.commit()
                return True
            self._phase_advance(d, st)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        return True

    def phase_resume(self):
        """When the game starts with a phase running: its mode, and whose turn it is."""
        d, _ = self.phase_now()
        if d and d["mode"] and d["mode"] != self.current_submode:
            self.set_submode(d["mode"])
        self.phase_sync_active()

    def phase_sync_active(self):
        """After an undo: the active character is the one whose turn it is."""
        d, st = self.phase_now()
        if d and st.get("order"):
            cur = self._phase_current_name(st)
            if cur:
                self._set_active(cur)

    # -- hooks ---------------------------------------------------------------
    def _run_hooks(self, d, st, event, who=None) -> bool:
        """The old hooks, then the event's steps. True: a step ended the phase."""
        self.run_steps(d, st, d["hooks"].get(event) or [], who=who, event=event)
        return self._run_events(d, st, event, who)

    # -- a phase's events, built from steps ("events": {moment: [steps]}) ---------------
    def _run_events(self, d, st, event, who=None) -> bool:
        steps = d["events"].get(event) or []
        actor = who if event in ("turn_start", "turn_end") else None
        batch = []
        for step in steps + [None]:
            if step is not None and step.get("type") != "for_each":
                batch.append(step)
                continue
            if batch and self._run_rule_steps(d, st, batch, actor):
                return True
            batch = []
            if step is None:
                break
            for name, place in self._each_of(step, actor):
                if self._run_rule_steps(d, st, step.get("steps") or [], name, place):
                    return True
        return False

    def _each_of(self, step, actor):
        """(actor, place) for each run of a "For each" step."""
        from rules_engine import value_of
        from ruleset import Action
        fits = lambda name: step.get("if") is None or bool(value_of(   # noqa: E731
            self.ruleset, Action("for_each", {}), step["if"], name or "", (self.state_for(name) or {}) if name else {}))
        if step.get("of") == "places":
            out = []
            for pid in (self.place_ids() if hasattr(self, "place_ids") else []):
                saved, self._hook_place = getattr(self, "_hook_place", None), pid
                try:
                    if fits(actor):
                        out.append((actor, pid))
                finally:
                    self._hook_place = saved
            return out
        here = set(self.present_names())
        group = step.get("group")
        return [(n, None) for n in self.agent.character_names if n in here
                and (not group or self.ruleset.category_of(self.state_for(n)) == group) and fits(n)]

    def _run_rule_steps(self, d, st, steps, name, place=None) -> bool:
        """Steps run like an action's (name: the actor, or nobody), then the phase's own steps they asked for."""
        from ruleset import Action
        act = Action(f"phase:{d['id']}", {"name": d["name"], "target": "none", "resolve": {"type": "sequence", "steps": steps}})
        act._ruleset = self.ruleset
        saved = getattr(self, "_hook_place", None)
        if place:
            self._hook_place = place
        try:
            result = self.resolve_and_record(name or "", {"_action": act, "action": act.id, "target": "", "args": {}, "_quiet": True})
            for e in (result.effects if result else []):
                if e.get("kind") == "phase" and self._phase_step(d, st, e):
                    return True
        finally:
            self._hook_place = saved
        return False

    def _rounds(self, d, st) -> int | None:
        """How many rounds the phase lasts: what its "lasts N rounds" step said, else its old "rounds", else None."""
        r = st.get("rounds") if st and "rounds" in st else d["rounds"]
        return r if isinstance(r, int) and not isinstance(r, bool) and r > 0 else None

    def _next_of(self, d, st) -> str | None:
        """The phase that starts when this one ends: its "then start" step's, else its old "next"."""
        return (st.get("next") or None) if st and "next" in st else d["next"]

    def _next_hint(self, d, st) -> str | None:
        """The next phase as far as it's known now (for the phase bar): set already, the old "next", or
        a plain "then start" among the phase's end steps."""
        if st and st.get("next"):
            return st["next"]
        if d["next"]:
            return d["next"]
        return next((s["phase"] for s in d["events"].get("phase_end") or []
                     if isinstance(s, dict) and s.get("type") == "next_phase" and isinstance(s.get("phase"), str)), None)

    def _phase_step(self, d, st, e) -> bool:
        """One of the phase's own steps (rules_engine.PHASE_STEPS). True: it ended the phase."""
        t = e["step"]
        if t == "set_rounds":
            try:
                n = int(e["value"]) if e["value"] not in (None, "", False) else None
            except (TypeError, ValueError):
                raise PhaseError(f"lasts … rounds: not a number ({e['value']!r})")
            st["rounds"] = n if n and n > 0 else None
            self.save_phase(st)
            return False
        if t == "next_phase":
            defs, p = self.phase_defs(), e.get("phase") or ""
            pid = p if p in defs or not p else next((k for k, x in defs.items() if x["name"].lower() == p.lower()), None)
            if p and pid is None:
                raise PhaseError(f"then start: no phase {p!r}")
            st["next"] = pid or ""
            if not st.get("ending"):
                self.save_phase(st)
            return False
        if t == "write" and e.get("text"):
            self._write(f"*{e['text']}*", d)
            console.print(f"[cyan]{escape(e['text'])}[/cyan]")
        elif t == "checkpoint":
            self._checkpoint_once()
        elif t == "declare_winner" and d["order"] in ("groups", "alternate"):
            self._score(d, e["score"])
        elif t == "end_if_lost" and not st.get("ending"):
            return self._check_lost(d, st, e["lost"], e["checkpoint"])
        elif t == "spawn":
            try:
                n = int(e["count"])
            except (TypeError, ValueError):
                raise PhaseError(f"spawn: how many? ({e['count']!r})")
            where = getattr(self, "_hook_place", None) or (self.load_map().get("positions") or {}).get(e["actor"]) \
                or self.focus_place(self.load_map())
            if e["what"].strip():
                self.spawn_at(e["what"], n, where)
        elif t == "use_action":
            self._hook_action({"action": e["action"], "against": e.get("against")}, e["actor"])
        elif t == "end_phase" and not st.get("ending"):      # "End this phase now": its next one starts
            self._phase_end(d, st)
            return True
        return False

    def run_steps(self, d, st, steps, who=None, event="", place=None):
        """Run steps (a phase's hooks, a place's events). `who`: the character they're about
        (a turn); `place`: the place they're about (a place event)."""
        per_turn = event in ("turn_start", "turn_end", "turn")
        for h in steps:
            if per_turn:
                runs = [(who, place)] if who else []
            elif h["who"] == "each":
                if place:                              # a place event: everyone standing there
                    pos = self.load_map().get("positions") or {}
                    people = [n for n in self.agent.character_names if pos.get(n) == place]
                else:
                    people = [n for n in self.agent.character_names if n in set(self.present_names())]
                runs = [(n, place) for n in people]
            elif h["who"] == "each_place":
                runs = [(None, pid) for pid in (self.place_ids() if hasattr(self, "place_ids") else [])]
            else:
                runs = [(None, place)]
            for name, pid in runs:
                saved = getattr(self, "_hook_place", None)
                if pid:
                    self._hook_place = pid
                try:
                    self._run_hook(d, st, h, name)
                except PhaseError as e:
                    console.print(f"[yellow]{escape(d['name'])}: {escape(str(e))}[/yellow]")
                finally:
                    self._hook_place = saved

    def _hook_applies(self, h, name) -> bool:
        if name and h.get("kinds"):
            if self.ruleset.category_of(self.state_for(name)) not in h["kinds"]:
                return False
        if h.get("if") is not None:
            from rules_engine import value_of
            from ruleset import Action
            v = value_of(self.ruleset, Action("hook", {}), h["if"], name or "", (self.state_for(name) or {}) if name else {})
            return bool(v)
        return True

    def _step_number(self, spec, name):
        from rules_engine import value_of
        from ruleset import Action
        v = value_of(self.ruleset, Action("step", {}), spec, name or "", (self.state_for(name) or {}) if name else {})
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise PhaseError(f"a formula gave no number ({v!r})")
        return v

    def _step_target(self, h, name):
        """'@world' / '@place:<id>' / a character name, for change and trait steps."""
        if h["on"] == "who":
            if not name:
                raise PhaseError("this step changes “the character”, but it isn't about one")
            return name
        if h["on"] == "world":
            return "@world"
        pid = getattr(self, "_hook_place", None)
        if not pid and name:
            pid = (self.load_map().get("positions") or {}).get(name)
        if not pid:
            raise PhaseError("this step changes “the place”, but it isn't about one")
        return f"@place:{pid}"

    def _step_change(self, h, name):
        from sheets import get_path, set_path
        ref = self._step_target(h, name)
        literal = h["op"] == "set" and isinstance(h["value"], (str, bool))
        value = h["value"] if literal else self._step_number(h["value"], name)
        lo = self._step_number(h["min"], name) if "min" in h else None
        hi = self._step_number(h["max"], name) if "max" in h else None

        def apply(st):
            try:
                before = get_path(st, h["path"])
            except KeyError:
                before = None
            if h["op"] == "set":
                after = value
            else:
                base = before if isinstance(before, (int, float)) and not isinstance(before, bool) else 0
                after = base + value if h["op"] == "add" else base - value
            if isinstance(after, (int, float)) and not isinstance(after, bool):
                if lo is not None:
                    after = max(lo, after)
                if hi is not None:
                    after = min(hi, after)
                if isinstance(after, float) and after.is_integer():
                    after = int(after)
            set_path(st, h["path"], after)

        sym = {"add": "+", "sub": "-", "set": "="}[h["op"]]
        if ref.startswith("@"):
            return self.edit_space(ref, f"{self.space_name(ref)}: {h['path']} {sym}{value}", apply)
        return self._edit_state(ref, f"{ref}: {h['path']} {sym}{value}", apply)

    def _step_trait(self, h, name):
        ref = self._step_target(h, name)
        key = "traits" if ref.startswith("@") else "conditions"
        trait = h["trait"]

        def apply(st):
            items = st.setdefault(key, [])
            if h["add"] and trait not in items:
                items.append(trait)
            elif not h["add"] and trait in items:
                items.remove(trait)

        sign = "+" if h["add"] else "-"
        if ref.startswith("@"):
            st = self.world_state() if ref == "@world" else self.place_state(ref[7:])
            if (trait in st.get("traits", [])) == h["add"]:
                return True                         # already so: nothing to change (no extra undo noise)
            return self.edit_space(ref, f"{self.space_name(ref)}: {sign}{trait}", apply)
        return self._edit_state(ref, f"{ref}: {sign}{trait}", apply)

    def _run_hook(self, d, st, h, name):
        if not self._hook_applies(h, name):
            return
        pid = getattr(self, "_hook_place", None)
        pname = ((self.load_map().get("places") or {}).get(pid, {}).get("name", pid)) if pid else ""
        subst = lambda line: (line.replace("{who}", name or "").replace("{round}", str(st.get("round", 1)))  # noqa: E731
                              .replace("{phase}", d["name"]).replace("{place}", pname or ""))
        if h["type"] == "change":
            self._step_change(h, name)
        elif h["type"] == "trait":
            self._step_trait(h, name)
        elif h["type"] == "spawn":
            n = int(self._step_number(h["count"], name))
            where = pid or (self.load_map().get("positions") or {}).get(name or "") or self.focus_place(self.load_map())
            what = h["what"]
            if "{" in what:                     # {place.table}, {world.x}: a stat names the table / sheet
                sts = {"place": self.place_state(where) if where else {}, "world": self.world_state()}
                what = re.sub(r"\{(place|world)\.(\w+)\}", lambda mm: str(sts[mm.group(1)].get(mm.group(2), "")), what)
            if not what.strip():
                raise PhaseError("spawn: no table or sheet named")
            self.spawn_at(what, n, where)
        elif h["type"] == "do":
            self._run_lines(d, [subst(x) for x in h["lines"]], name)
        elif h["type"] == "action":
            self._hook_action(h, name)
        elif h["type"] == "ask_gm":
            labels = [c["label"] for c in h["choices"]]
            from rules_engine import RuleError
            q = subst(h["text"])
            try:
                ans = self.ask_dm(q, kind="choice" if labels else "text", choices=labels or None)
            except RuleError:
                console.print(f"[yellow]Skipped: {escape(q)}[/yellow]")
                return
            if labels:
                pick = next((c for c in h["choices"] if c["label"] == ans), None)
                if pick:
                    self._run_lines(d, [subst(x) for x in pick["lines"]], name)
            elif str(ans or "").strip():
                self.agent.append_to_active_scene(f"GM : {str(ans).strip()}")
        elif h["type"] == "ask_character":
            if not name:
                raise PhaseError("a question to the character needs a character (turn hooks, or “for each”)")
            labels = [c["label"] for c in h["choices"]]
            pick, why = self._ask_character(name, subst(h["text"]), labels)
            line = f"*{name} chooses: {pick}.*" + (f" ({why})" if why else "")
            self._write(line)
            console.print(f"[cyan]{escape(name)} chooses: {escape(pick)}[/cyan]")
            c = next(c for c in h["choices"] if c["label"] == pick)
            self._run_lines(d, [subst(x) for x in c["lines"]], name)

    def _run_lines(self, d, lines, name):
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                if line.split()[0].lower() not in HOOK_COMMANDS:
                    console.print(f"[yellow]{escape(d['name'])}: {escape(line.split()[0])} can't be used in a phase.[/yellow]")
                    continue
                handler, arg = self.parser.parse(line)
                if handler:
                    handler.execute(self, arg)
            else:
                self._write(f"*{line}*", d)

    def _hook_action(self, h, name):
        rs = self.ruleset
        action = rs.actions.get(h["action"])
        if action is None or not name:
            raise PhaseError(f"the action {h['action']} needs a character" if action else f"no action {h['action']}")
        target = ""
        against = h.get("against")
        if against and against != "none":
            others = [n for n in self.agent.character_names
                      if n != name and rs.category_of(self.state_for(n)) == against]
            if not others:
                return
            target = others[0]
        from rules_engine import check_requirement
        if action.requires is not None and check_requirement(
                rs, action, name, self.state_for(name), target or None,
                self.state_for(target) if target else None) is False:
            return
        self.resolve_and_record(name, {"intent": "", "action": action.id, "target": target, "args": {}}, None)

    def _ask_character(self, name, text, labels):
        """The character's model picks one of `labels` (with a short reason)."""
        from answers import pick_from, read_json
        system = (f"You play {name} in a tabletop role-playing game. Answer for {name}, in character, "
                  "by picking one of the choices. Reply in JSON.")
        sheet, question = f"### {name}\n{self.character_prompt_text(name)}", (
                f"### Question for {name}\n{text}\n\nChoices: " + " | ".join(labels) +
                "\n\nPick exactly one choice; in 'why', a few words from your character's point of view.")
        user = f"{sheet}\n\n### The scene so far\n{self.scene_within(name, [system, sheet, question])}\n\n{question}"
        schema = {"type": "object", "properties": {"choice": {"type": "string", "enum": labels},
                                                   "why": {"type": "string"}}, "required": ["choice"]}
        def read(raw):
            data = read_json(raw)
            return pick_from(data.get("choice"), labels, "choice"), " ".join(str(data.get("why") or "").split())[:160]
        return self.ask_model(name, "a question", [{"role": "system", "content": system}, {"role": "user", "content": user}], schema, read)

    # -- prompts ---------------------------------------------------------------
    def phase_instructions(self) -> str:
        d, _ = self.phase_now()
        if not d or not d["description"].strip():
            return ""
        return f"\n\n### Phase: {d['name']}\n{d['description'].strip()}"

    def phase_status_text(self, speaker=None) -> str:
        d, st = self.phase_now()
        if not d:
            return ""
        rounds = self._rounds(d, st)
        bits = [f"Phase: {d['name']}, round {st.get('round', 1)}" + (f" of {rounds}" if rounds else "")]
        order = st.get("order") or []
        if order:
            cur = self._phase_current_name(st)
            if d["order"] == "alternate":
                bits.append(f"The sides take turns; now: {self.ruleset.category_name(st.get('side'))}, {cur}"
                            + (" (deciding)" if st.get("choosing") else ""))
            else:
                bits.append("Turn order: " + ", ".join(f"{n} (now)" if n == cur else n for n in order))
            if speaker and speaker == cur and not st.get("choosing"):
                bits.append(f"It is {speaker}'s turn.")
        score = self._score_spec(d)
        if score is not None and d["order"] in ("groups", "alternate"):
            pts = {g: self._side_value(score, g) for g in d["groups"]}
            bits.append("Score so far: " + ", ".join(f"{self.ruleset.category_name(g)} {v if isinstance(v, (int, float)) else 0:g}" for g, v in pts.items()))
        return "\n" + "\n".join(bits) + "\n"

    def phase_payload(self) -> dict:
        defs = self.phase_defs()
        d, st = self.phase_now()
        out = {"defs": [{"id": x["id"], "name": x["name"]} for x in defs.values()], "current": None}
        if d:
            cur = self._phase_current_name(st)
            order = st.get("order") or []
            idx = st.get("index", 0)
            out["current"] = {
                "id": d["id"], "name": d["name"], "round": st.get("round", 1), "rounds": self._rounds(d, st),
                "order_kind": d["order"], "next": (defs.get(self._next_hint(d, st)) or {}).get("name") if self._next_hint(d, st) else None,
                "order": [{"name": n, "init": (st.get("init") or {}).get(n) if d["order"] == "initiative" else None,
                           "done": i < idx, "now": n == cur} for i, n in enumerate(order)],
                "description": d["description"],
            }
            if d["order"] == "alternate":
                stages = d["stages"] or [{}]
                out["current"].update(
                    side=self.ruleset.category_name(st.get("side")), ordered=bool(st.get("ordered")),
                    choosing=bool(st.get("choosing")),
                    stage=stages[min(st.get("stage", 0), len(stages) - 1)].get("name") or "",
                    can=[cur] if st.get("ordered") or st.get("choosing") else self.phase_candidates(d, st))
        return out

    # -- /phase ------------------------------------------------------------------
    def cmd_phase(self, arg):
        """/phase · /phase <name> · /phase end · /phase next · /phase round · /phase skip"""
        arg = (arg or "").strip()
        defs = self.phase_defs()
        if not arg:
            d, st = self.phase_now()
            if d:
                console.print(f"[bold cyan]{escape(self.phase_status_text().strip())}[/bold cyan]")
            else:
                console.print("[cyan]No phase running.[/cyan]")
            console.print("Phases: " + (", ".join(f"{x['name']} ({pid})" for pid, x in defs.items())
                                        or f"none in {self.ruleset.name} (Edit rules → Phases)"))
            return
        low = arg.lower()
        if low in ("end", "stop"):
            self.phase_end(go_next=False)
        elif low == "next":
            self.phase_end(go_next=True)
        elif low == "round":
            self.phase_round_end()
        elif low == "skip":
            if not self.phase_skip():
                console.print("[yellow]No turn order to skip in.[/yellow]")
        else:
            self.phase_start(arg)
