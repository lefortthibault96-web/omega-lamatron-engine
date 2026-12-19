# items.py — items and slots (generic: the ruleset defines them). Items have no built-in wear: a
# ruleset that wants durability gives its item kind (entities) a durability stat and the rules to use it.
#
# Ruleset:
#   "slots": {"weapon": {"name": "Weapon"}, "armor": {"name": "Armor"}}
#   "items": {
#     "chainmail": {"name": "Chainmail", "slot": "armor",
#                   "stats": {"armor": 4},            # what item_stat reads
#                   "modifiers": [...]}}              # while equipped
#
# Character state (frontmatter), one entry per carried item, keyed by its name:
#   items:
#     Chainmail: {item: chainmail, equipped: true}
#     Lucky coin: {stats: {luck: 1}}                  # a one-off item, no catalog entry
# Any catalog field can be overridden on the entry (stats, slot…). Older files' "durability" and
# "states" are kept as they are and ignored.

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
        if k == "stats" and isinstance(v, dict):
            d.setdefault("stats", {}).update(v)
        else:
            d[k] = v
    return d


def state_of(defn, entry):
    """(None, None, False): items have no built-in wear. Kept so older callers read the same shape."""
    return None, None, False


def stat(defn, entry, name):
    """A stat the item gives (its "stats"), or its name."""
    if name == "name":
        return defn.get("name", "")
    stats = defn.get("stats") or {}
    v = stats.get(name)
    if v is None:
        low = str(name).lower()
        v = next((sv for sk, sv in stats.items() if str(sk).lower() == low), None)
    return v


def modifiers(defn, entry):
    """[(label, modifiers dict)] active for this item right now."""
    name = defn.get("name") or entry.get("item") or "item"
    if isinstance(defn.get("modifiers"), dict) and defn["modifiers"]:
        return [(name, defn["modifiers"])]
    return []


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
    return {"item": item_id}


def view(ruleset, key, entry) -> dict:
    """Everything the page needs to show one item."""
    d = definition(ruleset, entry)
    return {
        "key": key, "item": entry.get("item") if isinstance(entry, dict) else None,
        "name": d.get("name") or key, "slot": d.get("slot"),
        "equipped": bool(isinstance(entry, dict) and entry.get("equipped")),
    }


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
