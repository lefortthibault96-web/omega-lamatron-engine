# items.py — items, durability, states and slots (generic: the ruleset defines them).
#
# Ruleset:
#   "slots": {"weapon": {"name": "Weapon"}, "armor": {"name": "Armor"}}
#   "items": {
#     "chainmail": {"name": "Chainmail", "slot": "armor", "durability": 50,
#                   "stats": {"armor": 4},            # numbers scale with durability %
#                   "scale": true,                    # (default) false = stats never scale
#                   "modifiers": {"dodge_chance": -5},  # while equipped and not broken
#                   "states": [{"at": 75, "name": "dented", "modifiers": {...}},
#                              {"at": 25, "name": "torn",   "modifiers": {...}}]}}
#
# Character state (frontmatter), one entry per carried item, keyed by its name:
#   items:
#     Chainmail: {item: chainmail, durability: 37, equipped: true}
#     Lucky coin: {stats: {luck: 1}}                  # a one-off item, no catalog entry
# Any catalog field can be overridden on the entry (stats, durability_max, slot…).
#
# A state applies while durability % ≤ its "at"; the lowest matching one wins.
# At 0 durability the item is broken: no stats, no modifiers.

import copy
import math


def catalog(ruleset) -> dict:
    return getattr(ruleset, "items", {}) or {}


def definition(ruleset, entry: dict) -> dict:
    """The catalog entry merged with the character's own overrides."""
    entry = entry if isinstance(entry, dict) else {}
    base = catalog(ruleset).get(entry.get("item")) or {}
    d = copy.deepcopy(base) if isinstance(base, dict) else {}
    for k, v in entry.items():
        if k in ("item", "durability", "equipped", "from"):
            continue
        if k == "durability_max":
            d["durability"] = v
        elif k == "stats" and isinstance(v, dict):
            d.setdefault("stats", {}).update(v)
        else:
            d[k] = v
    return d


def max_durability(defn) -> float | None:
    m = defn.get("durability")
    return m if isinstance(m, (int, float)) and not isinstance(m, bool) and m > 0 else None


def current_durability(defn, entry):
    m = max_durability(defn)
    if m is None:
        return None
    cur = entry.get("durability", m) if isinstance(entry, dict) else m
    return cur if isinstance(cur, (int, float)) and not isinstance(cur, bool) else m


def percent(defn, entry) -> float:
    m = max_durability(defn)
    if m is None:
        return 100.0
    return max(0.0, min(100.0, 100.0 * current_durability(defn, entry) / m))


def state_of(defn, entry):
    """(state name or None, state dict or None, broken?)"""
    m = max_durability(defn)
    if m is None:
        return None, None, False
    if current_durability(defn, entry) <= 0:
        return "broken", None, True
    pct = percent(defn, entry)
    best = None
    for st in defn.get("states") or []:
        if isinstance(st, dict) and isinstance(st.get("at"), (int, float)) and pct <= st["at"]:
            if best is None or st["at"] < best["at"]:
                best = st
    return (best.get("name") if best else None), best, False


def stat(defn, entry, name):
    """A stat of the item as it is now: scaled by durability, nothing if broken."""
    label, _st, broken = state_of(defn, entry)
    if name == "condition":
        return round(percent(defn, entry))
    if name == "durability":
        d = current_durability(defn, entry)
        return d if d is not None else 0
    if name == "durability_max":
        return max_durability(defn) or 0
    if name == "state":
        return label or ""
    if name == "name":
        return defn.get("name", "")
    if broken:
        return None
    stats = defn.get("stats") or {}
    v = stats.get(name)
    if v is None:
        low = str(name).lower()
        v = next((sv for sk, sv in stats.items() if str(sk).lower() == low), None)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and defn.get("scale", True):
        return math.floor(v * percent(defn, entry) / 100 + 1e-9)
    return v


def modifiers(defn, entry):
    """[(label, modifiers dict)] active for this item right now."""
    label, st, broken = state_of(defn, entry)
    if broken:
        return []
    out = []
    name = defn.get("name") or entry.get("item") or "item"
    if isinstance(defn.get("modifiers"), dict) and defn["modifiers"]:
        out.append((name, defn["modifiers"]))
    if st and isinstance(st.get("modifiers"), dict) and st["modifiers"]:
        out.append((f"{name} ({label})", st["modifiers"]))
    return out


def carried(state) -> dict:
    items = state.get("items") if isinstance(state, dict) else None
    return items if isinstance(items, dict) else {}


def slot_of(ruleset, entry):
    return definition(ruleset, entry).get("slot")


def equipped_in(ruleset, state, slot):
    """(name, entry) of the item equipped in that slot, or (None, None)."""
    for name, entry in carried(state).items():
        if isinstance(entry, dict) and entry.get("equipped") and slot_of(ruleset, entry) == slot:
            return name, entry
    return None, None


def equipped_all(ruleset, state):
    return [(n, e) for n, e in carried(state).items() if isinstance(e, dict) and e.get("equipped")]


def find(items: dict, name: str):
    """Find by key (case-insensitive), then by catalog id."""
    if not name:
        return None
    if name in items:
        return name
    low = str(name).lower()
    for k in items:
        if str(k).lower() == low:
            return k
    for k, e in items.items():
        if isinstance(e, dict) and str(e.get("item", "")).lower() == low:
            return k
    return None


def unique_name(items: dict, name: str) -> str:
    if name not in items:
        return name
    n = 2
    while f"{name} {n}" in items:
        n += 1
    return f"{name} {n}"


def display_name(ruleset, key, entry):
    return key


def new_entry(ruleset, item_id: str) -> dict:
    d = catalog(ruleset).get(item_id) or {}
    e = {"item": item_id}
    if max_durability(d) is not None:
        e["durability"] = d["durability"]
    return e


def view(ruleset, key, entry) -> dict:
    """Everything the page needs to show one item."""
    d = definition(ruleset, entry)
    label, _st, broken = state_of(d, entry)
    return {
        "key": key, "item": entry.get("item") if isinstance(entry, dict) else None,
        "name": d.get("name") or key, "slot": d.get("slot"),
        "equipped": bool(isinstance(entry, dict) and entry.get("equipped")),
        "durability": current_durability(d, entry), "durability_max": max_durability(d),
        "condition": round(percent(d, entry)), "state": label, "broken": broken,
    }


def describe_change(name, key, d, before, after, entry_after):
    label, _s, broken = state_of(d, entry_after)
    tail = " — broken!" if broken else (f" ({label})" if label else "")
    return f"{name}'s {key}: durability {before:g} → {after:g}{tail}"


def summary_lines(ruleset, state) -> list[str]:
    """Readable item list for LLM prompts."""
    out = []
    slots = getattr(ruleset, "slots", {}) or {}
    for key, entry in carried(state).items():
        if not isinstance(entry, dict):
            continue
        v = view(ruleset, key, entry)
        bits = []
        if v["slot"]:
            sname = (slots.get(v["slot"]) or {}).get("name") or v["slot"]
            bits.append(f"{sname}, {'equipped' if v['equipped'] else 'in the bag'}")
        if v["durability_max"]:
            bits.append(f"{v['condition']}% condition")
        if v["broken"]:
            bits.append("BROKEN")
        elif v["state"]:
            bits.append(v["state"])
        out.append(f"- {key}" + (f" ({'; '.join(bits)})" if bits else ""))
    return out


# -- who may use an item ("who": a yes/no formula over the one carrying it; "who_text": said when refused) --
def allowed(ruleset, item_id_or_entry, name, state) -> bool:
    """May `name` (with `state`) carry and use this item? An item without "who" is for everyone."""
    entry = item_id_or_entry if isinstance(item_id_or_entry, dict) else {"item": item_id_or_entry}
    who = definition(ruleset, entry).get("who")
    if who is None:
        return True
    from rules_engine import value_of
    from ruleset import Action
    try:
        return bool(value_of(ruleset, Action("item", {}), who, name, state or {}))
    except Exception:            # a formula that can't be worked out here doesn't stop anyone
        return True


def refused(ruleset, name, state) -> list[str]:
    """What `name` carries but may not use, said in words."""
    out = []
    for key, entry in carried(state).items():
        if isinstance(entry, dict) and not allowed(ruleset, entry, name, state):
            d = definition(ruleset, entry)
            out.append(f"{name} can't use {d.get('name') or key}" + (f": {d['who_text']}" if d.get("who_text") else "") + ".")
    return out
