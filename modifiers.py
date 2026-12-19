"""Modifiers: what a condition, trait or item changes while someone has it.

A card holds one list, each entry typed (the types are in catalog.MODIFIERS):

    "modifiers": [
        {"type": "stat", "stat": "panic", "value": 1, "if": spec},
        {"type": "describe", "text": "Your hands shake."},
        {"type": "reads", "stat": "panic", "as": [{"if": spec, "text": "You are shaken"}]},
        {"type": "hide", "stat": "weapon"},
        {"type": "shown", "prompt": "description", "card": "hidden", "log": "hidden"},
        {"type": "group", "count": "models", "link": 1}
    ],
    "on": {"round_start": [steps], "gained": [...], "removed": [...], "round_end": [...]}

Older files wrote the same things as separate keys ("modifiers": {name: value}, "prompt",
"group", "show_on_card", "in_log"). listing() reads either form; runtime() gives the engine one
shape to read, whichever form the file uses.
"""
import copy

LEGACY_KEYS = ("prompt", "group", "show_on_card", "in_log")


def _is_list_form(entry) -> bool:
    return isinstance(entry, dict) and isinstance(entry.get("modifiers"), list)


def listing(entry) -> list:
    """The card's modifiers as a typed list, from either form."""
    if not isinstance(entry, dict):
        return []
    if _is_list_form(entry):
        return [m for m in entry["modifiers"] if isinstance(m, dict)]
    out = []
    mods = entry.get("modifiers")
    if isinstance(mods, dict):
        for k, v in mods.items():
            if isinstance(v, dict) and set(v) == {"percent"}:
                out.append({"type": "stat", "stat": k, "value": v["percent"], "percent": True})
            else:
                out.append({"type": "stat", "stat": k, "value": v})
    p = entry.get("prompt") if isinstance(entry.get("prompt"), dict) else {}
    if p.get("description"):
        out.append({"type": "replace_description" if p.get("replace") else "describe", "text": p["description"]})
    for k, h in (p.get("stats") or {}).items():
        out.append({"type": "hide", "stat": k} if h is False else {"type": "reads", "stat": k, "as": h})
    shown = {}
    if "name" in p and p["name"] != "id":
        shown["prompt"] = "hidden" if p["name"] is False else p["name"]
    if entry.get("show_on_card") is False:
        shown["card"] = "hidden"
    if entry.get("in_log") is False:
        shown["log"] = "hidden"
    if shown:
        out.append({"type": "shown", **shown})
    if isinstance(entry.get("group"), dict):
        out.append({"type": "group", **entry["group"]})
    return out


def to_list_form(entry) -> dict:
    """A copy of the card written the new way (the old keys folded into "modifiers")."""
    e = {k: v for k, v in entry.items() if k not in LEGACY_KEYS and k != "modifiers"}
    mods = listing(entry)
    if mods:
        e["modifiers"] = mods
    return e


def _when(spec, cond, otherwise=0):
    return spec if cond is None else {"type": "if", "condition": cond, "then": spec, "else": otherwise}


def runtime(entry):
    """What the engine reads: "modifiers" {name: value}, "prompt" {description: [{text, if, replace}],
    stats, name}, "group", "show_on_card", "in_log" and "on", from either form."""
    if not isinstance(entry, dict) or not _is_list_form(entry):
        return entry
    out = {k: v for k, v in entry.items() if k not in LEGACY_KEYS and k != "modifiers"}
    mods, prompt, desc, stats = {}, {}, [], {}
    for m in listing(entry):
        t, cond = m.get("type"), m.get("if")
        if t == "stat" and m.get("stat"):
            v = _when(m.get("value", 0), cond)
            pct = str(m.get("percent", "")).lower() == "true"
            new = {"percent": v} if pct else v
            k = m["stat"]
            if k in mods:                       # the same stat twice: both count
                old = mods[k]
                if pct or isinstance(old, dict) and set(old) == {"percent"}:
                    continue                     # a percentage and an amount can't share one name: the first wins
                new = {"type": "math", "op": "add", "args": [old, new]}
            mods[k] = new
        elif t in ("describe", "replace_description") and m.get("text"):
            d = {"text": m["text"]}
            if cond is not None:
                d["if"] = cond
            if t == "replace_description":
                d["replace"] = True
            elif m.get("where") in ("stats", "line"):
                d["where"] = m["where"]
            if m.get("prompt") not in (None, "", "*"):
                d["prompt"] = m["prompt"]
            desc.append(d)
        elif t == "reads" and m.get("stat"):
            stats.setdefault(m["stat"], m.get("as", False))
        elif t == "hide" and m.get("stat"):
            stats.setdefault(m["stat"], False)
        elif t == "shown":
            how = m.get("prompt", "name")
            if how == "hidden":
                prompt["name"] = False
            elif how == "description":
                prompt["name"] = "description"
            elif how == "text":
                prompt["name"] = {"text": m.get("text") or ""}
            if m.get("card") == "hidden":
                out["show_on_card"] = False
            if m.get("log") == "hidden":
                out["in_log"] = False
        elif t == "must_hold" and m.get("if") is not None:   # a rule that must hold for whoever has it
            out.setdefault("must_hold", []).append({k: m.get(k) for k in ("if", "says", "when", "else") if m.get(k) is not None})
        elif t == "use_prompt" and m.get("prompt"):     # their turns use another prompt
            out.setdefault("use_prompt", []).append({"prompt": m["prompt"], "if": cond})
        elif t == "set" and m.get("name"):              # a value of their own: actor.<name> reads it
            out.setdefault("sets", {}).setdefault(str(m["name"]).lower(), []).append({"value": m.get("value"), "if": cond})
        elif t in ("allows", "forbids"):                # one list each (folded into their requirements)
            l = list(m.get("actions") or [])
            out.setdefault("action_rules", []).append({"grants": l if t == "allows" else [], "forbids": l if t == "forbids" else []})
        elif t == "actions":                            # actions it grants or forbids (folded into their requirements)
            out.setdefault("action_rules", []).append({"grants": list(m.get("grants") or []), "forbids": list(m.get("forbids") or [])})
        elif t == "group":
            g = {k: v for k, v in m.items() if k != "type"}
            if "blocks_sight" in g:
                g["blocks_sight"] = str(g["blocks_sight"]).lower() == "true"
            if g.get("casualties") == "outermost":
                g.pop("casualties")
            out["group"] = g
    if mods:
        out["modifiers"] = mods
    if desc:
        prompt["description"] = desc
    if stats:
        prompt["stats"] = stats
    if prompt:
        out["prompt"] = prompt
    return out


def runtime_item(item):
    """An item and its states: only "Change a stat" applies (while it's equipped)."""
    if not isinstance(item, dict):
        return item
    out = runtime(item) if _is_list_form(item) else dict(item)
    if isinstance(item.get("states"), list):
        out["states"] = [runtime(s) if _is_list_form(s) else s for s in item["states"]]
    return out


def describe_bands(p):
    """A runtime prompt's description entries: [{"text", "if"?, "replace"?}] (old files: one text)."""
    d = p.get("description")
    if isinstance(d, list):
        return [x for x in d if isinstance(x, dict) and x.get("text")]
    if isinstance(d, str) and d:
        return [{"text": d, **({"replace": True} if p.get("replace") else {})}]
    return []


def events(entry) -> dict:
    """{event: [steps]} for a card's "on"."""
    on = entry.get("on") if isinstance(entry, dict) else None
    return {k: v for k, v in (on or {}).items() if isinstance(v, list) and v} if isinstance(on, dict) else {}


def copy_of(entry):
    return copy.deepcopy(entry)
