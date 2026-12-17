# map.py — a simple map: places linked by paths, and who is where.
#
# Stored in Scenes/Active/map.json (it stays when a scene ends: places outlive scenes):
#   places:    {"cellblock_c": {"name": "Cellblock C", "description": "...", "x": 300, "y": 200}}
#   paths:     [{"a": "cellblock_c", "b": "yard", "label": "iron door", "locked": false}]
#   positions: {"Jane": "office", "Night guard": "cellblock_c"}
# Places and paths with "draft": true were proposed by the LLM and wait to be kept.
#
# Hexcrawl: with "grid": {"shape": "hex", "orient": "flat" | "pointy", "w": 16, "h": 12} the map is
# a hex grid. Every place sits on a hex ("hex": [c, r]; x/y follow from it), one place per hex.
# Any hex can be entered: an empty one becomes a place ("Hex 5,3", "auto": true) the first time
# someone goes there or it gets terrain (place traits, places.py). The ways out of a place are its
# paths plus its six neighbouring hexes ("north-east → Hex 6,2, forest").
#
# Once the map has a (kept) place, it decides who shares the scene: the speaking
# character's place is the focus. Characters there are "present" and see the lines
# written now; everyone elsewhere doesn't (the %%seen%% marks). Characters with no
# position count as being in the first place. The scene state's Location becomes
# the place, and the prompt lists the ways out. The "go" action moves along a path,
# after the GM says yes.

import json
import math
import re
from pathlib import Path

import grid as G

from rich.console import Console
from rich.markup import escape

from config import SUMMARY_TEMPERATURE

console = Console()

MAP_FILE = "map.json"
MAX_DRAFT_PLACES = 5
MAX_DRAFT_PATHS = 8


class MapError(ValueError):
    pass


# ----------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------
def empty_map() -> dict:
    return {"places": {}, "paths": [], "positions": {}}


HEX_R = 52                                     # a world-map hex's radius, in map pixels
HEX_W, HEX_H = 16, 12                          # a new hex map's size


def hex_grid(m):
    """The world map's hex grid {"shape", "orient", "w", "h"}, or None (free map)."""
    g = m.get("grid") if isinstance(m, dict) else None
    if not isinstance(g, dict) or g.get("shape") != "hex":
        return None
    return {"shape": "hex", "orient": "pointy" if g.get("orient") == "pointy" else "flat",
            "w": max(2, min(80, int(g.get("w") or HEX_W))), "h": max(2, min(80, int(g.get("h") or HEX_H)))}


def hex_xy(g, c, r):
    cx, cy = G.center(g, c, r)
    return round(cx * HEX_R, 1), round(cy * HEX_R, 1)


def hex_id(c, r) -> str:
    return f"hex_{c}_{r}"


def hex_name(c, r) -> str:
    return f"Hex {c + 1},{r + 1}"


def place_at_hex(m, c, r, include_drafts=False):
    for pid, p in m["places"].items():
        if p.get("hex") == [c, r] and (include_drafts or not p.get("draft")):
            return pid
    return None


def free_hex(m, g, near=None):
    """The free hex nearest to `near` ([c, r]), else to the middle."""
    taken = {tuple(p["hex"]) for p in m["places"].values() if p.get("hex")}
    around = near or [g["w"] // 2, g["h"] // 2]
    for c in G.by_distance(g, around, g["w"], g["h"]):
        if tuple(c) not in taken:
            return c
    raise MapError("Every hex of the map has a place: make the map bigger.")


def _snap_to_hexes(m):
    """Hex map: give every place a hex (from where it was drawn), one place per hex."""
    g = hex_grid(m)
    if not g:
        return
    taken = set()
    for pid, p in m["places"].items():
        h = p.get("hex")
        ok = isinstance(h, list) and len(h) == 2 and 0 <= h[0] < g["w"] and 0 <= h[1] < g["h"] and tuple(h) not in taken
        if not ok:
            want = G.cell_at(g, p["x"] / HEX_R, p["y"] / HEX_R) if not isinstance(h, list) else h
            want = [max(0, min(g["w"] - 1, want[0])), max(0, min(g["h"] - 1, want[1]))]
            h = next(c for c in G.by_distance(g, want, g["w"], g["h"]) if tuple(c) not in taken)
        p["hex"] = list(h)
        taken.add(tuple(h))
        p["x"], p["y"] = hex_xy(g, *h)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")[:30] or "place"


def normalize(data) -> dict:
    m = empty_map()
    if not isinstance(data, dict):
        return m
    for pid, p in (data.get("places") or {}).items():
        if not isinstance(p, dict) or not str(p.get("name", "")).strip():
            continue
        m["places"][str(pid)] = {
            "name": " ".join(str(p["name"]).split()),
            "description": " ".join(str(p.get("description") or "").split()),
            "x": _num(p.get("x"), 300), "y": _num(p.get("y"), 200),
            **({"draft": True} if p.get("draft") else {}),
            **({"hex": [int(p["hex"][0]), int(p["hex"][1])]} if isinstance(p.get("hex"), list) and len(p["hex"]) == 2 else {}),
            **({"auto": True} if p.get("auto") else {}),
        }
    seen = set()
    for path in data.get("paths") or []:
        if not isinstance(path, dict):
            continue
        a, b = str(path.get("a", "")), str(path.get("b", ""))
        key = tuple(sorted((a, b)))
        if a == b or a not in m["places"] or b not in m["places"] or key in seen:
            continue
        seen.add(key)
        m["paths"].append({"a": a, "b": b, "label": " ".join(str(path.get("label") or "").split()),
                           "locked": bool(path.get("locked")),
                           **({"draft": True} if path.get("draft") else {})})
    if hex_grid(data):
        m["grid"] = hex_grid(data)
        _snap_to_hexes(m)
    for who, pid in (data.get("positions") or {}).items():
        if str(pid) in m["places"]:
            m["positions"][str(who)] = str(pid)
    return m


def _num(v, default):
    try:
        return round(float(v), 1)
    except (TypeError, ValueError):
        return default


def kept_places(m) -> dict:
    return {pid: p for pid, p in m["places"].items() if not p.get("draft")}


def is_active(m) -> bool:
    return bool(kept_places(m))


def default_place(m):
    return next(iter(kept_places(m)), None)


def place_of(m, name):
    pid = m["positions"].get(name)
    if pid in kept_places(m):
        return pid
    return default_place(m)


def find_place(m, text, include_drafts=False):
    low = " ".join(str(text or "").split()).lower()
    places = m["places"] if include_drafts else kept_places(m)
    for pid, p in places.items():
        if low in (pid.lower(), p["name"].lower()):
            return pid
    hits = [pid for pid, p in places.items() if p["name"].lower().startswith(low) and low]
    return hits[0] if len(hits) == 1 else None


def path_between(m, a, b):
    for i, p in enumerate(m["paths"]):
        if {p["a"], p["b"]} == {a, b}:
            return i, p
    return None, None


def exits(m, pid) -> list[dict]:
    """Kept paths out of a place: [{to, name, label, locked}]. On a hex map also the six
    neighbouring hexes (an empty one: to = "hex_c_r", "hex": [c, r], not a place yet)."""
    out = []
    kept = kept_places(m)
    for p in m["paths"]:
        if p.get("draft") or pid not in (p["a"], p["b"]):
            continue
        to = p["b"] if p["a"] == pid else p["a"]
        if to in kept:
            out.append({"to": to, "name": kept[to]["name"], "label": p["label"], "locked": p["locked"]})
    g = hex_grid(m)
    here = (kept.get(pid) or {}).get("hex")
    if g and here:
        linked = {e["to"] for e in out}
        for c, r in G.neighbors(g, *here):
            if not (0 <= c < g["w"] and 0 <= r < g["h"]):
                continue
            to = place_at_hex(m, c, r)
            if to in linked:
                continue
            way = G.compass(g, here, [c, r])
            if to:
                out.append({"to": to, "name": kept[to]["name"], "label": way, "locked": False, "hex": [c, r]})
            else:
                out.append({"to": hex_id(c, r), "name": hex_name(c, r), "label": way, "locked": False,
                            "hex": [c, r], "empty": True})
    return out


def far_places(m, pid, limit=8) -> list[str]:
    """Hex map: named places that aren't next door, nearest first: 'Town: 4 hexes north-east'."""
    g = hex_grid(m)
    here = (m["places"].get(pid) or {}).get("hex")
    if not g or not here:
        return []
    rows = []
    for q, p in kept_places(m).items():
        if q == pid or p.get("auto") or not p.get("hex"):
            continue
        d = G.distance(g, here, p["hex"])
        if d > 1:
            rows.append((d, f"{p['name']}: {d} hexes {G.compass(g, here, p['hex'])}"))
    return [t for _, t in sorted(rows)[:limit]]


def ensure_hex_place(m, c, r) -> str:
    """The place on hex (c, r), made (as "Hex c,r") when there is none."""
    g = hex_grid(m)
    if not g or not (0 <= c < g["w"] and 0 <= r < g["h"]):
        raise MapError("That hex is off the map.")
    pid = place_at_hex(m, c, r)
    if pid:
        return pid
    pid = hex_id(c, r)
    while pid in m["places"]:
        pid += "_"
    x, y = hex_xy(g, c, r)
    m["places"][pid] = {"name": hex_name(c, r), "description": "", "x": x, "y": y, "hex": [c, r], "auto": True}
    return pid


def exits_text(ex) -> str:
    return "; ".join(
        (f"{e['label']} → {e['name']}" if e["label"] else e["name"]) + (" (locked)" if e["locked"] else "")
        for e in ex)


GRID_X, GRID_Y, CLEAR_X, CLEAR_Y = 270, 175, 215, 100   # box is 170 x 62: leave room for path labels


def _clear(x, y, others):
    return all(abs(x - ox) > CLEAR_X or abs(y - oy) > CLEAR_Y for ox, oy in others)


def free_spot(m, near=None, radius=250, index=0, count=1):
    """Where to put a new place. Next to `near` (a place id): fanned out on its open side.
    Otherwise: the first free cell of a 4-wide grid. Always clear of the boxes already there."""
    others = [(p["x"], p["y"]) for p in m["places"].values()]
    if not (near and near in m["places"]):
        for n in range(200):
            x, y = 300 + (n % 4) * GRID_X, 220 + (n // 4) * GRID_Y
            if _clear(x, y, others):
                return float(x), float(y)
    cx, cy = m["places"][near]["x"], m["places"][near]["y"]
    rest = [(x, y) for x, y in others if (x, y) != (cx, cy)]
    base = 0.0
    if rest:                                   # open side: away from the other places
        ax, ay = sum(x for x, _ in rest) / len(rest), sum(y for _, y in rest) / len(rest)
        if (ax, ay) != (cx, cy):
            base = math.atan2(cy - ay, cx - ax)
    spread = math.pi * 0.9                     # a fan of ~160°, never a full circle
    angle = base if count <= 1 else base - spread / 2 + spread * index / (count - 1)
    r = radius
    for _ in range(15):                        # step outwards until clear
        x, y = cx + r * math.cos(angle), cy + r * math.sin(angle)
        if _clear(x, y, others):
            break
        r += 80
    return round(x, 1), round(y, 1)


def apply_op(m: dict, op: str, table_names=(), **kw) -> str:
    """Change the map in place; returns a label. Raises MapError (nothing changed then)."""
    if op == "place_add":
        name = " ".join(str(kw.get("name") or "").split())
        if not name:
            raise MapError("Name the place.")
        if find_place(m, name, include_drafts=True) and \
                m["places"][find_place(m, name, include_drafts=True)]["name"].lower() == name.lower():
            raise MapError(f"There is already a place called {name}.")
        pid, n = _slug(name), 2
        while pid in m["places"]:
            pid, n = f"{_slug(name)}_{n}", n + 1
        g = hex_grid(m)
        first = not is_active(m)
        if g:                                    # a hex map: the given hex, or the free one nearest
            if kw.get("c") is not None and kw.get("r") is not None:
                c, r = int(kw["c"]), int(kw["r"])
                other = place_at_hex(m, c, r, include_drafts=True)
                if other and not m["places"][other].get("auto"):
                    raise MapError(f"{m['places'][other]['name']} is already on that hex.")
                if other:                        # an unnamed hex place: it gets the name
                    m["places"][other]["name"] = name
                    m["places"][other].pop("auto", None)
                    if kw.get("description"):
                        m["places"][other]["description"] = " ".join(str(kw["description"]).split())
                    return f"New place: {name}"
            else:
                near = (m["places"].get(kw.get("near")) or {}).get("hex")
                c, r = free_hex(m, g, near)
            x, y = hex_xy(g, c, r)
            m["places"][pid] = {"name": name, "description": " ".join(str(kw.get("description") or "").split()),
                                "x": x, "y": y, "hex": [c, r]}
        else:
            x, y = (kw["x"], kw["y"]) if kw.get("x") is not None else free_spot(m, kw.get("near"))
            m["places"][pid] = {"name": name, "description": " ".join(str(kw.get("description") or "").split()),
                                "x": _num(x, 600), "y": _num(y, 400)}
        if first:     # the first place: everyone at the table starts there
            for who in table_names:
                m["positions"].setdefault(who, pid)
        return f"New place: {name}"

    if op == "place_edit":
        pid = kw.get("id")
        if pid not in m["places"]:
            raise MapError("That place doesn't exist any more.")
        if kw.get("name") is not None:
            name = " ".join(str(kw["name"]).split())
            if not name:
                raise MapError("Name the place.")
            m["places"][pid]["name"] = name
            m["places"][pid].pop("auto", None)          # named by the GM: a real place now
        if kw.get("description") is not None:
            m["places"][pid]["description"] = " ".join(str(kw["description"]).split())
        return f"Place: {m['places'][pid]['name']}"

    if op == "place_xy":
        pid = kw.get("id")
        if pid not in m["places"]:
            raise MapError("That place doesn't exist any more.")
        g = hex_grid(m)
        if g:                                    # a hex map: onto the hex under the drop
            c, r = G.cell_at(g, _num(kw.get("x"), 0) / HEX_R, _num(kw.get("y"), 0) / HEX_R)
            return apply_op(m, "place_hex", table_names, id=pid, c=c, r=r)
        m["places"][pid]["x"], m["places"][pid]["y"] = _num(kw.get("x"), 0), _num(kw.get("y"), 0)
        return f"Moved {m['places'][pid]['name']} on the map"

    if op == "place_hex":                        # a hex map: a place moves to another hex
        g = hex_grid(m)
        pid = kw.get("id")
        if not g or pid not in m["places"]:
            raise MapError("That place doesn't exist any more.")
        c, r = int(kw.get("c")), int(kw.get("r"))
        if not (0 <= c < g["w"] and 0 <= r < g["h"]):
            raise MapError("That hex is off the map.")
        other = place_at_hex(m, c, r, include_drafts=True)
        if other and other != pid:
            if not m["places"][other].get("auto") or any(v == other for v in m["positions"].values()):
                raise MapError(f"{m['places'][other]['name']} is already on that hex.")
            del m["places"][other]                 # an empty unnamed hex place makes room
            m["paths"] = [p for p in m["paths"] if other not in (p["a"], p["b"])]
        m["places"][pid]["hex"] = [c, r]
        m["places"][pid]["x"], m["places"][pid]["y"] = hex_xy(g, c, r)
        return f"Moved {m['places'][pid]['name']} to {hex_name(c, r)}"

    if op == "grid":                             # free map ↔ hex map (flat / pointy, w × h)
        if kw.get("shape") == "hex":
            old = hex_grid(m) or {}
            w = int(kw.get("w") or old.get("w") or HEX_W)
            h = int(kw.get("h") or old.get("h") or HEX_H)
            if not (2 <= w <= 80 and 2 <= h <= 80):
                raise MapError("A hex map is 2 to 80 hexes a side.")
            hexes = [p["hex"] for p in m["places"].values() if p.get("hex")]
            if hexes and (max(h_[0] for h_ in hexes) >= w or max(h_[1] for h_ in hexes) >= h) and old:
                raise MapError("Some places are outside that size: move them first.")
            if len(m["places"]) > w * h:
                raise MapError("There are more places than hexes: make it bigger.")
            if not old:                          # from a free map: places land near where they were drawn
                xs = [p["x"] for p in m["places"].values()] or [0]
                ys = [p["y"] for p in m["places"].values()] or [0]
                for p in m["places"].values():   # fit the drawing into the grid
                    p.pop("hex", None)
                    p["x"] = (p["x"] - min(xs)) / max(1, max(xs) - min(xs)) * (w - 1) * 1.5 * HEX_R + HEX_R
                    p["y"] = (p["y"] - min(ys)) / max(1, max(ys) - min(ys)) * (h - 1) * G.SQ3 * HEX_R + HEX_R
            elif old.get("orient") != ("pointy" if kw.get("orient") == "pointy" else "flat"):
                pass                             # same hexes, other orientation
            m["grid"] = {"shape": "hex", "orient": "pointy" if kw.get("orient") == "pointy" else "flat", "w": w, "h": h}
            _snap_to_hexes(m)
            return f"World map: hexes ({m['grid']['orient']}-top, {w}×{h})"
        if "grid" in m:                          # back to a free map: places stay where they were drawn
            for p in m["places"].values():
                p.pop("hex", None)
            del m["grid"]
        return "World map: free places"

    if op == "place_remove":
        pid = kw.get("id")
        if pid not in m["places"]:
            raise MapError("That place doesn't exist any more.")
        name = m["places"][pid]["name"]
        here = [w for w, p in m["positions"].items() if p == pid]
        others = [p for p in kept_places(m) if p != pid]
        if here and not others:
            raise MapError(f"{', '.join(here)} {'is' if len(here) == 1 else 'are'} there and there is nowhere else to go.")
        del m["places"][pid]
        m["paths"] = [p for p in m["paths"] if pid not in (p["a"], p["b"])]
        for w in here:
            m["positions"][w] = others[0]
        moved = f" ({', '.join(here)} moved to {m['places'][others[0]]['name']})" if here else ""
        return f"Removed place: {name}{moved}"

    if op == "link":
        a, b = kw.get("a"), kw.get("b")
        if a not in m["places"] or b not in m["places"] or a == b:
            raise MapError("Pick two different places.")
        i, existing = path_between(m, a, b)
        label = " ".join(str(kw.get("label") or "").split())
        if existing:
            existing["label"] = label or existing["label"]
        else:
            m["paths"].append({"a": a, "b": b, "label": label, "locked": False})
        return f"Path: {m['places'][a]['name']} — {m['places'][b]['name']}" + (f" ({label})" if label else "")

    if op in ("path_edit", "unlink"):
        i, p = path_between(m, kw.get("a"), kw.get("b"))
        if p is None:
            raise MapError("That path doesn't exist any more.")
        names = f"{m['places'][p['a']]['name']} — {m['places'][p['b']]['name']}"
        if op == "unlink":
            m["paths"].pop(i)
            return f"Removed path: {names}"
        if kw.get("label") is not None:
            p["label"] = " ".join(str(kw["label"]).split())
        if kw.get("locked") is not None:
            p["locked"] = bool(kw["locked"])
        return f"Path {names}: {'locked' if p['locked'] else 'open'}" + (f", {p['label']}" if p["label"] else "")

    if op == "move":
        who = str(kw.get("who") or "").strip()
        pid = kw.get("id")
        if hex_grid(m) and kw.get("c") is not None and kw.get("r") is not None:
            pid = ensure_hex_place(m, int(kw["c"]), int(kw["r"]))
        if not who or pid not in kept_places(m):
            raise MapError("Pick someone and a place on the map.")
        m["positions"][who] = pid
        return f"{who} is now in {m['places'][pid]['name']}"

    if op in ("drafts_keep", "drafts_discard"):
        drafts = [pid for pid, p in m["places"].items() if p.get("draft")]
        draft_paths = [p for p in m["paths"] if p.get("draft")]
        if not drafts and not draft_paths:
            raise MapError("There are no drafts.")
        if op == "drafts_keep":
            first = not is_active(m)
            for pid in drafts:
                m["places"][pid].pop("draft", None)
            for p in draft_paths:
                p.pop("draft", None)
            if first and drafts:
                for who in table_names:
                    m["positions"].setdefault(who, drafts[0])
            return f"Kept {len(drafts)} place(s), {len(draft_paths)} path(s)"
        for pid in drafts:
            del m["places"][pid]
        m["paths"] = [p for p in m["paths"] if not p.get("draft") and p["a"] in m["places"] and p["b"] in m["places"]]
        return f"Discarded {len(drafts)} draft place(s)"

    raise MapError(f"Unknown map change {op!r}.")


# -- LLM drafts: two small constrained calls ----------------------------
def places_schema(n):
    return {"type": "object", "required": ["places"], "properties": {"places": {
        "type": "array", "maxItems": n, "items": {"type": "object", "required": ["name", "description"],
        "properties": {"name": {"type": "string", "description": "short place name, 1-4 words"},
                       "description": {"type": "string", "description": "one sentence"}}}}}}


def paths_schema(names, n):
    enum = list(dict.fromkeys(names))
    return {"type": "object", "required": ["paths"], "properties": {"paths": {
        "type": "array", "maxItems": n, "items": {"type": "object", "required": ["from", "to", "label"],
        "properties": {"from": {"type": "string", "enum": enum}, "to": {"type": "string", "enum": enum},
                       "label": {"type": "string", "description": "the way between them, 1-3 words (door, stairs…)"}}}}}}


def draft_places_messages(system, idea, existing, anchor):
    known = ", ".join(existing) or "(none yet)"
    near = f"The new places are next to {anchor}.\n" if anchor else ""
    user = (f"We are drawing a simple map for a tabletop RPG.\nThe GM describes the area: {idea}\n"
            f"Places already on the map: {known}\n{near}"
            f"Propose up to {MAX_DRAFT_PLACES} NEW places for this area. Short names (1-4 words, not one "
            "of the existing names), one plain sentence each about what is there.\n"
            "Answer with JSON only: places.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def draft_paths_messages(system, idea, new_names, anchor):
    places = ", ".join(new_names + ([anchor] if anchor else []))
    user = (f"Map of: {idea}\nPlaces: {places}\n"
            f"Connect these places with up to {MAX_DRAFT_PATHS} paths so that every place can be "
            "reached" + (f", and at least one leads to {anchor}" if anchor else "") + ". "
            "Each path joins two different places and has a short label for the way (door, corridor, "
            "stairs, gate…).\nAnswer with JSON only: paths.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ----------------------------------------------------------------------
# Mixin for GMInterface
# ----------------------------------------------------------------------
class MapMixin:
    @property
    def map_path(self) -> Path:
        return self.agent.scenes_active_dir / MAP_FILE

    def load_map(self) -> dict:
        try:
            return normalize(json.loads(self.map_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return empty_map()

    def save_map(self, m):
        txn = self.journal.current
        if txn:
            txn.snapshot_sheet(self.map_path)
        if m == empty_map():
            self.map_path.unlink(missing_ok=True)
        else:
            self.map_path.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")

    def world_map_on(self) -> bool:
        """The ruleset's world_map option (off: the map is kept on disk but ignored)."""
        return self.option("world_map") if hasattr(self, "option") else True

    def live_map(self, m) -> bool:
        return self.world_map_on() and is_active(m)

    def map_active(self) -> bool:
        return self.live_map(self.load_map())

    def focus_place(self, m=None):
        """The place the scene is looking at: where the active character is."""
        m = m or self.load_map()
        names = self.agent.character_names
        active = names[self.agent.active_character_index] if names else None
        return place_of(m, active) if active else default_place(m)

    def apply_map_to_state(self, st: dict) -> dict:
        """The scene state as the speaking character's place makes it (no map: unchanged)."""
        m = self.load_map()
        if not self.live_map(m):
            return st
        focus = self.focus_place(m)
        place = m["places"][focus]
        names = self.agent.character_names
        st = dict(st)
        st["location"] = place["name"]
        st["absent"] = [n for n in names if place_of(m, n) != focus]
        st["extras"] = [e for e in st["extras"] if place_of(m, e) == focus]
        st["_place_description"] = place["description"]
        st["_exits"] = self._with_terrain(m, exits(m, focus))
        if hex_grid(m):
            here = self._terrain_of(focus)
            if here:
                st["_place_description"] = (place["description"] + " " if place["description"] else "") + f"({here})"
            st["_far"] = far_places(m, focus)
        return st

    def _terrain_of(self, pid) -> str:
        """A place's shown traits (its terrain on a hex map), e.g. 'forest, river'."""
        if not hasattr(self, "place_state"):
            return ""
        from places import place_sheet
        traits = place_sheet(self.ruleset)["traits"]
        st = self.place_state(pid) if pid in self.load_map()["places"] else {"traits": []}
        return ", ".join(traits.get(t, {}).get("name", t) for t in st.get("traits", [])
                         if traits.get(t, {}).get("shown", True))

    def _with_terrain(self, m, ex):
        """Hex neighbours: their terrain after the direction ('north-east, forest')."""
        if not hex_grid(m):
            return ex
        out = []
        for e in ex:
            t = self._terrain_of(e["to"]) if not e.get("empty") else ""
            out.append(dict(e, label=e["label"] + (f", {t}" if t else "")) if t else e)
        return out

    def map_paint(self, cells, trait, add=True) -> bool:
        """Hex map: give (or take) a place trait to these hexes; empty hexes become places."""
        m = self.load_map()
        if not hex_grid(m):
            console.print("[yellow]Painting needs a hex map.[/yellow]")
            return False
        trait = str(trait or "").strip()
        if not trait:
            console.print("[red]Paint which trait?[/red]")
            return False
        cells = [[int(c[0]), int(c[1])] for c in cells or [] if isinstance(c, (list, tuple)) and len(c) == 2]
        self.journal.begin(f"{'Painted' if add else 'Removed'} {trait} on {len(cells)} hex{'es' if len(cells) != 1 else ''}")
        try:
            pids = []
            for c, r in cells:
                pid = ensure_hex_place(m, c, r) if add else place_at_hex(m, c, r)
                if pid:
                    pids.append(pid)
            self.save_map(m)
            for pid in pids:
                st = self.place_state(pid, m)
                items = st.setdefault("traits", [])
                if add and trait not in items:
                    items.append(trait)
                elif not add and trait in items:
                    items.remove(trait)
                else:
                    continue
                self.save_space(st)
            self.journal.commit()
        except MapError as e:
            self.journal.abort()
            console.print(f"[red]{escape(str(e))}[/red]")
            return False
        except BaseException:
            self.journal.abort()
            raise
        return True

    def map_edit(self, op, journaled=True, **kw) -> bool:
        if not self.world_map_on():
            console.print(f"[yellow]The world map is off in {escape(self.ruleset.name)} (Edit rules → Options).[/yellow]")
            return False
        m = self.load_map()
        try:
            label = apply_op(m, op, self.agent.character_names, **kw)
        except (MapError, ValueError, TypeError) as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            return False
        if not journaled:                  # dragging places around: not worth an undo step each
            self.map_path.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
            return True
        self.journal.begin(label)
        try:
            self.save_map(m)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        console.print(f"[green]{escape(label)}[/green]")
        return True

    # -- "Where" in the Scene panel ---------------------------------------
    def map_set_scene_place(self, name) -> bool:
        """The scene moves to `name`: an existing place (exact name), or a new one made
        next to the current place. Everyone in the scene now goes there. No map yet: the
        first place is made and everyone at the table starts there."""
        name = " ".join(str(name or "").split())
        if not name:
            return False
        if not self.world_map_on():                    # no map in this ruleset: just the scene's location
            return self.scene_edit("location", text=name)
        m = self.load_map()
        table = list(self.agent.character_names)
        if not is_active(m):
            try:
                label = apply_op(m, "place_add", table, name=name)
            except MapError as e:
                console.print(f"[red]{escape(str(e))}[/red]")
                return False
        else:
            focus = self.focus_place(m)
            pid = next((p for p, pl in kept_places(m).items() if pl["name"].lower() == name.lower()), None)
            made = ""
            if pid is None:
                apply_op(m, "place_add", table, name=name, near=focus)
                pid = next(p for p, pl in m["places"].items() if pl["name"] == name and not pl.get("draft"))
                made = " (new place)"
            extras = self.load_scene_state()["extras"]
            stay = set(self.spawned_names()) if hasattr(self, "spawned_names") else set()   # spawned by a step: they stay
            movers = [w for w in table + [e for e in extras if e not in table] if place_of(m, w) == focus and w not in stay]
            if pid == focus:
                return False
            for w in movers:
                m["positions"][w] = pid
            label = f"The scene moves to {m['places'][pid]['name']}{made}: {', '.join(movers) or 'nobody'}"
        self.journal.begin(label)
        try:
            self.save_map(m)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        console.print(f"[green]{escape(label)}[/green]")
        return True

    # -- the "go" action ------------------------------------------------
    def map_exits_for(self, name) -> list[dict]:
        m = self.load_map()
        return self._with_terrain(m, exits(m, place_of(m, name))) if self.live_map(m) else []

    def resolve_go(self, speaker, decision, prior_answers=None) -> dict:
        """Inside the turn's journal transaction. The GM says yes or no; on yes the
        character leaves (seen by the old place) and arrives (seen by the new one)."""
        m = self.load_map()
        here = place_of(m, speaker)
        want = str(decision.get("destination") or decision.get("target") or "")
        all_ex = exits(m, here)
        dest = find_place(m, want)
        if dest is None:                       # a hex next door, by name ("Hex 5,3") or direction
            low = " ".join(want.lower().split())
            dest = next((e["to"] for e in all_ex if low in (e["name"].lower(), e["label"].lower())), None)
        ex = {e["to"]: e for e in all_ex}
        if dest is None or dest not in ex:
            console.print(f"[yellow]{escape(speaker)} wants to go somewhere that isn't connected "
                          f"({escape(str(decision.get('destination') or '?'))}): nothing happens.[/yellow]")
            return {}
        e = ex[dest]
        way = (f", {e['label']}" if e.get("hex") else f" by the {e['label']}") if e["label"] else ""
        lock = " The way is LOCKED." if e["locked"] else ""
        default = str((prior_answers or {}).get("__go__", "No" if e["locked"] else "Yes"))
        answer = self.ask_dm(f"{speaker} wants to go to {e['name']}{way}.{lock} Allow it?", "text",
                             default, ["Yes", "No"])
        if str(answer).lower() not in ("yes", "y", "1"):
            console.print(f"[cyan]{escape(speaker)} stays in {escape(m['places'][here]['name'])}.[/cyan]")
            return {"__go__": "No"}
        self.agent.append_to_active_scene(f"*{speaker} leaves for {e['name']}{way}.*")
        if e.get("empty"):                     # an empty hex: it becomes a place now
            dest = ensure_hex_place(m, *e["hex"])
        m["positions"][speaker] = dest
        self.save_map(m)
        self.agent.append_to_active_scene(f"*{speaker} arrives from {m['places'][here]['name']}.*")
        console.print(f"[green]{escape(speaker)} is now in {escape(e['name'])}.[/green]")
        return {"__go__": "Yes"}

    # -- LLM drafts -------------------------------------------------------
    def map_draft(self, idea, anchor=None):
        """Two small calls: places, then paths. Added as drafts to keep or discard."""
        idea = " ".join(str(idea or "").split())
        if not idea:
            console.print("[red]Describe the area first.[/red]")
            return
        if not self.world_map_on():
            console.print(f"[yellow]The world map is off in {escape(self.ruleset.name)} (Edit rules → Options).[/yellow]")
            return
        m = self.load_map()
        anchor = anchor if anchor in m["places"] else None
        anchor_name = m["places"][anchor]["name"] if anchor else None
        system = self.pm.summary_prompt()
        existing = [p["name"] for p in m["places"].values()]
        try:
            raw = self.agent.chat(draft_places_messages(system, idea, existing, anchor_name),
                                  temperature=SUMMARY_TEMPERATURE, format=places_schema(MAX_DRAFT_PLACES))
            proposed = json.loads(raw).get("places") or []
        except (ValueError, AttributeError) as e:
            console.print(f"[red]The draft came back unreadable ({escape(str(e))}). Try again.[/red]")
            return
        new = []
        for item in proposed[:MAX_DRAFT_PLACES]:
            name = " ".join(str((item or {}).get("name") or "").split())[:40]
            if not name or name.lower() in (n.lower() for n in existing + [x[1] for x in new]):
                continue
            new.append((_slug(name), name, " ".join(str(item.get("description") or "").split())[:240]))
        if not new:
            console.print("[yellow]No new places came back. Try describing the area differently.[/yellow]")
            return
        added = []
        for i, (pid, name, desc) in enumerate(new):
            n = 2
            base = pid
            while pid in m["places"]:
                pid, n = f"{base}_{n}", n + 1
            g = hex_grid(m)
            if g:                              # a hex map: the free hexes around the anchor
                c, r = free_hex(m, g, (m["places"].get(anchor) or {}).get("hex"))
                x, y = hex_xy(g, c, r)
                m["places"][pid] = {"name": name, "description": desc, "x": x, "y": y, "draft": True, "hex": [c, r]}
            else:
                x, y = free_spot(m, anchor, index=i, count=len(new))
                m["places"][pid] = {"name": name, "description": desc, "x": x, "y": y, "draft": True}
            added.append(pid)
        names = [m["places"][p]["name"] for p in added]
        try:
            raw = self.agent.chat(draft_paths_messages(system, idea, names, anchor_name),
                                  temperature=SUMMARY_TEMPERATURE,
                                  format=paths_schema(names + ([anchor_name] if anchor_name else []), MAX_DRAFT_PATHS))
            paths = json.loads(raw).get("paths") or []
        except (ValueError, AttributeError):
            paths = []
        by_name = {m["places"][p]["name"].lower(): p for p in added + ([anchor] if anchor else [])}
        n_paths = 0
        for p in paths[:MAX_DRAFT_PATHS]:
            a, b = by_name.get(str((p or {}).get("from", "")).lower()), by_name.get(str(p.get("to", "")).lower())
            if not a or not b or a == b or path_between(m, a, b)[1]:
                continue
            m["paths"].append({"a": a, "b": b, "label": " ".join(str(p.get("label") or "").split())[:30],
                               "locked": False, "draft": True})
            n_paths += 1
        self.journal.begin(f"Map draft: {idea[:40]}")
        try:
            self.save_map(m)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        console.print(f"[cyan]Draft: {escape(', '.join(names))} and {n_paths} path(s). "
                      "Keep or discard them on the map.[/cyan]")
