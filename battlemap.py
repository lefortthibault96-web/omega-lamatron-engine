# battlemap.py — a rudimentary battle map: a grid per place, with the characters there and
# objects the GM adds (items, terrain, objectives…). It feeds distances and directions to
# the characters ("Durg (foe): 3 squares north-east"), limits actions to their range, and
# gives characters a built-in "move" action (toward / away from something, or a direction).
#
# Stored in Scenes/Active/battlemaps.json, one map per place of the big map (or one for the
# whole scene when there is no big map); it stays when a scene ends, like the big map:
#   {"maps": {"<place id or ''>": {"on": true, "w": 20, "h": 14,
#             "tokens": {"Jane": [3, 4]},
#             "objects": [{"id": "o1", "name": "forest", "kind": "terrain", "x": 5, "y": 2, "w": 4, "h": 4,
#                          "traits": ["difficult"], "note": "",
#                          "effects": {"enter": ["/mod {who} hp -1d4", "Thorns tear at {who}."]}}]}}}
# Objects can cover several squares (w × h). Traits: impassable (nobody walks or stands there),
# blocks_sight (characters behind it aren't seen: not listed, not targets), difficult (a square
# costs 2 movement), dangerous (shown to the characters). Effects run when a character's move
# crosses into ("enter") or out of ("leave") the object, and "stay" at the start of the turn of
# a character inside: commands (/mod, /set, /cond, /trait, /r) with {who}, or plain text written
# to the scene — inside the turn's undo step. Dragging a token runs no effect.
#
# Group entities (units.py): a character with several bodies also has "bodies": {"Fodder": [[3, 4],
# [4, 4], …]}; its token is the first one. Objectives can have an "owner" (a group of the ruleset).
# The ruleset can name more traits for objects: "battlemap": {"traits": {"cover": {"name": "Cover"}}}.
#
# Squares: x grows east, y grows south (north is up). Distance = the most squares along
# x or y (a diagonal step is one square). A character moves up to its speed: its sheet's
# "speed", else the ruleset's "battlemap": {"speed": 6}.

import json
import math
import re
from pathlib import Path

from rich.console import Console
from rich.markup import escape

import grid as G
import units as U

console = Console()

FILE = "battlemaps.json"
KINDS = ("item", "terrain", "objective", "other")   # older files' kinds, offered only when the ruleset names none (entities)
DIRECTIONS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")
STEP = {"north": (0, -1), "north-east": (1, -1), "east": (1, 0), "south-east": (1, 1),
        "south": (0, 1), "south-west": (-1, 1), "west": (-1, 0), "north-west": (-1, -1)}
DEFAULT_SPEED = 6
DEFAULT_W, DEFAULT_H = 20, 14
MAX_SIDE = 60
MOVE = "move"              # built in when the speaker's place has a battle map


class BattleError(ValueError):
    pass


# ----------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------
TRAITS = ("impassable", "blocks_sight", "difficult", "dangerous")
TRAIT_WORDS = {"impassable": "impassable", "blocks_sight": "blocks sight", "difficult": "difficult terrain",
               "dangerous": "dangerous"}
EVENTS = ("enter", "leave", "stay")
EFFECT_COMMANDS = ("/mod", "/set", "/cond", "/trait", "/r")


def _int(v, default):
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return default


def empty_map() -> dict:
    return {"on": False, "w": DEFAULT_W, "h": DEFAULT_H, "tokens": {}, "objects": []}


def _effects(raw) -> dict:
    out = {}
    for ev in EVENTS:
        lines = raw.get(ev) if isinstance(raw, dict) else None
        if isinstance(lines, str):
            lines = lines.splitlines()
        lines = [" ".join(str(x).split()) for x in (lines or []) if str(x).strip()]
        if lines:
            out[ev] = lines
    return out


def check_effects(effects: dict) -> list[str]:
    """Problems with effect lines: commands other than /mod /set /cond /trait /r."""
    bad = []
    for ev, lines in effects.items():
        for line in lines:
            if line.startswith("/") and line.split()[0].lower() not in EFFECT_COMMANDS:
                bad.append(f"{line.split()[0]} can't be an effect (use {', '.join(EFFECT_COMMANDS)} or plain text)")
    return bad


def normalize_map(bm) -> dict:
    out = empty_map()
    if not isinstance(bm, dict):
        return out
    g = G.grid_of(bm)
    if G.is_hex(g):
        out["grid"] = g                     # square maps leave it out (as before)
    out["on"] = bool(bm.get("on"))
    out["w"] = max(4, min(MAX_SIDE, _int(bm.get("w"), DEFAULT_W)))
    out["h"] = max(4, min(MAX_SIDE, _int(bm.get("h"), DEFAULT_H)))
    for n, xy in (bm.get("tokens") or {}).items():
        if isinstance(xy, (list, tuple)) and len(xy) == 2:
            out["tokens"][str(n)] = [max(0, min(out["w"] - 1, _int(xy[0], 0))),
                                     max(0, min(out["h"] - 1, _int(xy[1], 0)))]
    for o in bm.get("objects") or []:
        if isinstance(o, dict) and str(o.get("name", "")).strip():
            cells = []
            for c in o.get("cells") or []:              # painted cells (hex maps, any shape)
                if isinstance(c, (list, tuple)) and len(c) == 2:
                    q = [_int(c[0], -1), _int(c[1], -1)]
                    if 0 <= q[0] < out["w"] and 0 <= q[1] < out["h"] and q not in cells:
                        cells.append(q)
            if o.get("cells") and not cells:
                continue                                # nothing of it left on the map
            if cells:                                   # x, y, w, h: the box around them
                xs, ys = [c[0] for c in cells], [c[1] for c in cells]
                o = dict(o, x=min(xs), y=min(ys), w=max(xs) - min(xs) + 1, h=max(ys) - min(ys) + 1)
            w = max(1, min(out["w"], _int(o.get("w"), 1)))
            h = max(1, min(out["h"], _int(o.get("h"), 1)))
            out["objects"].append({
                "id": str(o.get("id") or f"o{len(out['objects']) + 1}"),
                "name": " ".join(str(o["name"]).split()),
                "kind": " ".join(str(o.get("kind") or "other").split()) or "other",
                "x": max(0, min(out["w"] - w, _int(o.get("x"), 0))),
                "y": max(0, min(out["h"] - h, _int(o.get("y"), 0))),
                "w": w, "h": h,
                "traits": _traits(o.get("traits")),
                "effects": _effects(o.get("effects")),
                "note": " ".join(str(o.get("note") or "").split()),
                **({"stats": dict(o["stats"])} if isinstance(o.get("stats"), dict) and o["stats"] else {}),
                **({"trait_values": _trait_values(o)} if _trait_values(o) else {}),
                **({"conditions": _conds(o["conditions"])} if isinstance(o.get("conditions"), list) and _conds(o["conditions"]) else {}),
                **({"cells": sorted(cells, key=lambda c: (c[1], c[0]))} if cells else {}),
                **({"owner": str(o["owner"])} if o.get("owner") and not any(isinstance(c, dict) for c in o.get("conditions") or []) else {}),
            })
    bodies = {}
    for n, cells in (bm.get("bodies") or {}).items():
        if str(n) not in out["tokens"] or not isinstance(cells, list):
            continue
        keep = []
        for c in cells:
            if isinstance(c, (list, tuple)) and len(c) == 2:
                q = [max(0, min(out["w"] - 1, _int(c[0], 0))), max(0, min(out["h"] - 1, _int(c[1], 0)))]
                if q not in keep:
                    keep.append(q)
        if keep:
            bodies[str(n)] = keep
    if bodies:
        out["bodies"] = bodies
    return out


def _trait_values(o) -> dict:
    """What it answered to its traits' questions ("asks"): {trait: {name: value}}, for traits it has."""
    tv, have = o.get("trait_values"), set(_traits(o.get("traits")))
    if not isinstance(tv, dict):
        return {}
    return {str(t): {str(k): v for k, v in vals.items()} for t, vals in tv.items()
            if str(t) in have and isinstance(vals, dict) and vals}


def _conds(raw) -> list:
    """A map object's conditions: ids, or {"id", "by"} (the one that says who holds it)."""
    out = []
    for c in raw or []:
        if isinstance(c, dict) and c.get("id"):
            out.append({"id": str(c["id"]), **({"by": str(c["by"])} if c.get("by") is not None else {})})
        elif isinstance(c, str) and c.strip():
            out.append(c.strip())
    return out


def _traits(raw) -> list:
    """The built-in traits first, then the ruleset's own (kept even if the ruleset changes)."""
    got = [str(t).strip().lower() for t in raw or [] if re.fullmatch(r"[a-z0-9_]+", str(t).strip().lower())]
    return [t for t in TRAITS if t in got] + [t for t in dict.fromkeys(got) if t not in TRAITS]


def cells_of_obj(o) -> list:
    """The cells an object covers: its painted cells, else its rectangle."""
    if o.get("cells"):
        return [list(c) for c in o["cells"]]
    return [[x, y] for y in range(o["y"], o["y"] + o["h"]) for x in range(o["x"], o["x"] + o["w"])]


def covers(o, x, y) -> bool:
    if o.get("cells"):
        return [x, y] in o["cells"]
    return o["x"] <= x < o["x"] + o["w"] and o["y"] <= y < o["y"] + o["h"]


def around_steps(rs):
    """The ruleset's own "Around you" steps ("battlemap": {"around": {"steps": […]}}), or None."""
    bm = rs.data.get("battlemap") if rs is not None and isinstance(rs.data.get("battlemap"), dict) else {}
    a = bm.get("around")
    return a.get("steps") if isinstance(a, dict) and isinstance(a.get("steps"), (list, dict)) else None


def areas_at(bm, x, y) -> list:
    return [o for o in bm.get("objects") or [] if covers(o, x, y)]


def area_of(bm, name):
    """The cells of a token or object called `name` ([[x, y]] for a token), else None."""
    if name in bm["tokens"]:
        return U.bodies_of(bm, name)
    o = next((o for o in bm["objects"] if o["name"] == name), None)
    return cells_of_obj(o) if o else None


def nearest_in(bm, area, a):
    """The cell of `area` nearest to `a`."""
    g = G.grid_of(bm)
    if not G.is_hex(g) and len(area) > 1 and all(len(c) == 2 for c in area):
        xs, ys = [c[0] for c in area], [c[1] for c in area]
        if len(area) == (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1):     # a rectangle: as before
            return [min(max(a[0], min(xs)), max(xs)), min(max(a[1], min(ys)), max(ys))]
    return min(area, key=lambda c: (G.distance(g, a, c), c[1], c[0]))


def distance(bm, a, b) -> int:
    return G.distance(G.grid_of(bm), a, b)


def area_distance(bm, a, area) -> int:
    return distance(bm, a, nearest_in(bm, area, a))


def direction(bm, a, b) -> str:
    """Compass direction from a to b (north is up; 8 words on any grid), '' on the same cell."""
    return G.compass(G.grid_of(bm), a, b)


def where_text(bm, a, b) -> str:
    """'3 squares north-east', 'next to you (west)', 'on your square' (hexes on a hex map)."""
    g = G.grid_of(bm)
    d = distance(bm, a, b)
    if d == 0:
        return f"on your {G.unit(g)}"
    if d == 1:
        return f"next to you ({direction(bm, a, b)})"
    return f"{d} {G.unit(g, d)} {direction(bm, a, b)}"


def where_area(bm, a, area) -> str:
    """Like where_text, for something that covers several cells."""
    if len(area) == 1:
        return where_text(bm, a, area[0])
    g = G.grid_of(bm)
    near = nearest_in(bm, area, a)
    d = distance(bm, a, near)
    if d == 0:
        return "you're in it"
    pts = [G.center(g, *c) for c in area]
    cx, cy = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    mid = G.cell_at(g, cx, cy)
    side = direction(bm, a, mid) or direction(bm, a, near)
    return f"its edge is next to you ({side})" if d == 1 else f"{d} {G.unit(g, d)} {side} (its nearest edge)"


def things(bm) -> dict:
    """Everything on the map by name: {name: (x, y, kind)}, x/y = a cell of it."""
    out = {n: (xy[0], xy[1], "character") for n, xy in bm["tokens"].items()}
    for o in bm["objects"]:
        c = cells_of_obj(o)[0]
        out.setdefault(o["name"], (c[0], c[1], o["kind"]))
    return out


def find_thing(bm, text):
    low = str(text or "").strip().lower()
    if not low:
        return None
    t = things(bm)
    return next((n for n in t if n.lower() == low), None) or next((n for n in t if low in n.lower()), None)


def occupied(bm, skip=None) -> set:
    return U.occupied(bm, skip)


def blocked(bm, x, y, skip=None) -> bool:
    """Can't stand there: off the map, someone there, or impassable."""
    if not (0 <= x < bm["w"] and 0 <= y < bm["h"]):
        return True
    if (x, y) in occupied(bm, skip):
        return True
    return any("impassable" in U.fx(bm, o) for o in areas_at(bm, x, y))


def step_cost(bm, x, y) -> int:
    return 2 if any("difficult" in U.fx(bm, o) for o in areas_at(bm, x, y)) else 1


def line_of_sight(bm, a, area, target_obj=None) -> bool:
    """No cell that blocks sight between a and the nearest cell of `area` (both ends excluded;
    an area you're in, or the one you're looking at, doesn't hide itself)."""
    b = nearest_in(bm, area, a)
    for x, y in G.line(G.grid_of(bm), a, b)[1:-1]:
        for o in areas_at(bm, x, y):
            if "blocks_sight" in U.fx(bm, o) and not covers(o, *a) and o is not target_obj \
                    and not (target_obj is None and len(area) > 1 and cells_of_obj(o) == area):
                return False
    return True


def free_square(bm, near=None, skip=None):
    """The nearest cell someone can stand on (around `near`, else the middle)."""
    g = G.grid_of(bm)
    around = list(near) if near else [bm["w"] // 2, bm["h"] // 2]
    if not G.is_hex(g):                   # squares: ring by ring, as before
        cx, cy = around
        for r in range(0, max(bm["w"], bm["h"]) + 1):
            ring = [(cx + dx, cy + dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
                    if max(abs(dx), abs(dy)) == r]
            for x, y in ring:
                if not blocked(bm, x, y, skip):
                    return [x, y]
        return around
    for x, y in G.by_distance(g, around, bm["w"], bm["h"]):
        if not blocked(bm, x, y, skip):
            return [x, y]
    return around


def parse_move(text, names=()) -> tuple[str, str, int | None]:
    """'toward Durg', 'away from the crate 2', 'north-east', 'ne 3', 'to 12,9' → (mode, ref, cells).
    mode: toward | away | dir | cell (column,row, counted from 1). `names`: what's on the map,
    so the number in "toward Goblin 2" is read as part of the name. Raises BattleError."""
    t = " ".join(str(text or "").lower().replace("_", " ").split())
    m = re.fullmatch(r"to (\d+)\s*,\s*(\d+)", t)
    if m:
        return "cell", f"{int(m.group(1))},{int(m.group(2))}", None
    n = None
    low = {" ".join(str(x).lower().replace("_", " ").split()) for x in names}
    named = re.sub(r"^(towards?|to|away from|away)\s+((the|a|an)\s+)?", "", t) in low
    m = None if named else re.search(r"\s(\d+)(?:\s*(?:squares?|hex(?:es)?))?$", t)
    if m:
        n, t = int(m.group(1)), t[:m.start()].strip()
    short = {"n": "north", "ne": "north-east", "e": "east", "se": "south-east", "s": "south",
             "sw": "south-west", "w": "west", "nw": "north-west"}
    d = short.get(t, t.replace("northeast", "north-east").replace("northwest", "north-west")
                  .replace("southeast", "south-east").replace("southwest", "south-west")
                  .replace("north east", "north-east").replace("north west", "north-west")
                  .replace("south east", "south-east").replace("south west", "south-west"))
    if d in STEP:
        return "dir", d, n
    for prefix, mode in (("toward ", "toward"), ("towards ", "toward"), ("to ", "toward"),
                         ("away from ", "away"), ("away ", "away")):
        if t.startswith(prefix):
            ref = t[len(prefix):].strip()
            ref = re.sub(r"^(the|a|an)\s+", "", ref)
            if ref:
                return mode, ref, n
    raise BattleError(f"Move how? 'toward <someone or something>', 'away from <…>', or a direction "
                      f"({', '.join(DIRECTIONS)}).")


def _reach(bm, start, who, budget=None):
    """Cheapest cost to every cell `who` can walk to (difficult terrain costs 2), with the
    previous cell of each: (cost, prev). `budget` stops the search early."""
    import heapq
    g = G.grid_of(bm)
    cost, prev = {tuple(start): 0}, {}
    todo = [(0, tuple(start))]
    while todo:
        c, (x, y) = heapq.heappop(todo)
        if c > cost.get((x, y), 1e9):
            continue
        for q in G.neighbors(g, x, y):
            q = tuple(q)
            if not blocked(bm, *q, skip=who):
                nc = c + step_cost(bm, *q)
                if (budget is None or nc <= budget) and nc < cost.get(q, 1e9):
                    cost[q], prev[q] = nc, (x, y)
                    heapq.heappush(todo, (nc, q))
    return cost, prev


def _path(prev, start, end):
    path, q = [], tuple(end)
    while q != tuple(start):
        path.append(list(q))
        q = prev[q]
    return path[::-1]


def plan_move(bm, who, mode, ref, steps) -> tuple[list, str, list]:
    """Where `who` ends up with `steps` movement (difficult terrain costs 2; impassable cells
    and other characters are walked around). Returns ([x, y], what happened, path)."""
    if who not in bm["tokens"]:
        raise BattleError(f"{who} isn't on the battle map.")
    g = G.grid_of(bm)
    start = list(bm["tokens"][who])
    goal = None
    if mode in ("toward", "away"):
        name = find_thing(bm, ref)
        if not name or name == who:
            raise BattleError(f"There's no {ref} on the battle map.")
        goal = area_of(bm, name)
    path = []
    if mode == "dir":
        pos, left = start, steps
        while True:
            if G.is_hex(g):                    # keep to the compass line from where they started
                cands = G.steer(g, start, pos, ref)[:3]
            else:
                dx, dy = STEP[ref]
                cands = [[pos[0] + dx, pos[1] + dy]] + ([[pos[0] + dx, pos[1]], [pos[0], pos[1] + dy]] if dx and dy else [])
            nxt = next((q for q in cands if not blocked(bm, *q, skip=who)), None)
            if nxt is None or step_cost(bm, *nxt) > left or nxt in path:
                break
            left -= step_cost(bm, *nxt)
            path.append(nxt)
            pos = nxt
    else:
        name = find_thing(bm, ref)
        passable_area = name not in bm["tokens"] and not any(
            "impassable" in U.fx(bm, o) for o in bm["objects"] if o["name"] == name)
        want = 0 if passable_area else 1        # into an area you can walk on, else next to it
        here = area_distance(bm, start, goal)
        if mode == "toward" and here <= want:
            path = []
        elif mode == "toward":
            cost, prev = _reach(bm, start, who)
            ends = [q for q in cost if area_distance(bm, q, goal) <= want]
            if ends:
                end = min(ends, key=lambda q: (cost[q], q))
            else:                              # can't get there: as close as possible
                end = min(cost, key=lambda q: (area_distance(bm, q, goal), cost[q]))
            full = _path(prev, start, end) if tuple(end) != tuple(start) else []
            spent = 0
            for q in full:
                spent += step_cost(bm, *q)
                if spent > steps:
                    break
                path.append(q)
            if path and area_distance(bm, path[-1], goal) >= here:
                path = []
        else:
            cost, prev = _reach(bm, start, who, budget=steps)

            def straight(q):                   # the straightest way out
                n = nearest_in(bm, goal, q)
                if not G.is_hex(g):
                    return abs(q[0] - n[0]) + abs(q[1] - n[1])
                (qx, qy), (nx, ny) = G.center(g, *q), G.center(g, *n)
                return ((qx - nx) ** 2 + (qy - ny) ** 2) ** 0.5
            far = lambda q: (area_distance(bm, q, goal), straight(q), -cost[q])   # noqa: E731
            end = max(cost, key=far)
            path = _path(prev, start, end) if area_distance(bm, end, goal) > here else []
    pos = path[-1] if path else start
    moved = len(path)
    sq = f"{moved} {G.unit(g, moved)}"
    if mode == "dir":
        what = f"{who} moves {sq} {ref}" if moved else f"{who} can't move {ref}"
    else:
        d = area_distance(bm, pos, goal)
        now = "now in it" if d == 0 else "now next to it" if d <= 1 else f"now {d} {G.unit(g, d)} away"
        if not moved:
            what = (f"{who} stays next to {name}" if mode == "toward" and d <= 1
                    else f"{who} can't get {'closer to' if mode == 'toward' else 'away from'} {name}")
        else:
            what = f"{who} moves {sq} {'toward' if mode == 'toward' else 'away from'} {name} ({now})"
    return pos, what, path


def crossings(bm, start, path):
    """[(object, 'enter'|'leave')] in the order the path crosses area edges."""
    out, prev = [], list(start)
    for q in path:
        before = {o["id"] for o in areas_at(bm, *prev)}
        after = {o["id"] for o in areas_at(bm, *q)}
        for o in bm["objects"]:
            if o["id"] in before and o["id"] not in after:
                out.append((o, "leave"))
        for o in bm["objects"]:
            if o["id"] in after and o["id"] not in before:
                out.append((o, "enter"))
        prev = q
    return out


# ----------------------------------------------------------------------
# The game side
# ----------------------------------------------------------------------
class BattleMixin:
    @property
    def battle_path(self) -> Path:
        return self.agent.scenes_active_dir / FILE

    def load_battles(self) -> dict:
        try:
            data = json.loads(self.battle_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        maps = data.get("maps") if isinstance(data, dict) else None
        return {"maps": {str(k): normalize_map(v) for k, v in (maps or {}).items()}}

    def save_battles(self, data):
        txn = self.journal.current
        if txn:
            txn.snapshot_sheet(self.battle_path)
        maps = {k: v for k, v in data["maps"].items() if v["on"] or v["objects"] or v["tokens"]}
        if not maps:
            self.battle_path.unlink(missing_ok=True)
        else:                              # atomic: the web UI reads it without waiting for turns
            tmp = self.battle_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"maps": maps}, indent=1, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.battle_path)

    # -- which map, who is on it ----------------------------------------
    def battle_key(self, name=None) -> str:
        """The place whose battle map applies to `name` (or the scene's focus)."""
        import map as mp
        m = self.load_map()
        if not self.live_map(m):
            return ""
        return (mp.place_of(m, name) if name else self.focus_place(m)) or ""

    def present_at(self, key) -> list[str]:
        import map as mp
        m = self.load_map()
        names = list(self.agent.character_names)
        if not self.live_map(m):
            here = set(self.present_names())
            return [n for n in names if n in here]
        return [n for n in names if mp.place_of(m, n) == key]

    def battle_map(self, key, data=None, place_tokens=True) -> dict:
        """The map of place `key`, with a token for everyone there (new arrivals get a free
        square). Tokens of characters elsewhere are kept but not returned."""
        data = data or self.load_battles()
        bm = data["maps"].setdefault(key, normalize_map({}))
        if place_tokens:
            infos = self.unit_infos(self.present_at(key))
            here = [n for n, i in infos.items() if not (i["group"] and i["count"] <= 0) and not i.get("out")]
            for n in here:
                if n not in bm["tokens"]:
                    bm["tokens"][n] = free_square(bm)
            bm = dict(bm, tokens={n: xy for n, xy in bm["tokens"].items() if n in here},
                      bodies={n: [list(c) for c in cs] for n, cs in (bm.get("bodies") or {}).items() if n in here})
            U.reconcile(bm, infos)             # as many bodies as the sheets say
        dress = self.map_dress()
        out = dict(bm, fx=self.map_fx(bm), hold_within=self.map_hold_within(bm), avoid=dress["avoid"], hold=dress["hold"])
        vips = self.map_vips(out, dress)
        if vips:                                 # characters that can be held, like objectives (a VIP)
            out["vips"] = vips
            out["fx"] = {**out["fx"], **{v["id"]: ["holdable"] for v in vips}}
            out["hold_within"] = {**out["hold_within"], **{v["id"]: v["within"] for v in vips if v.get("within") is not None}}
        return out

    def map_vips(self, bm, dress=None) -> list:
        """Characters on the map with a "Can be held" card (their traits, their kind's): each as a thing
        that can be held, {"id": "t:Name", "token": Name, …}; who holds them is their condition (held, by)."""
        dress = dress or self.map_dress()
        cards = dress["cards"]
        holdable = {k for k, c in cards.items() if isinstance(c, dict)
                    and any(isinstance(m, dict) and m.get("type") == "holdable" for m in c.get("modifiers") or [])}
        if not holdable or not hasattr(self, "state_for"):
            return []
        ck = self.ruleset.default_kind("characters") if hasattr(self.ruleset, "default_kind") else None
        out = []
        for n in bm.get("tokens") or {}:
            st = self.state_for(n)
            if not isinstance(st, dict):
                continue
            o = {"id": f"t:{n}", "name": n, "token": n, "kind": st.get("kind") or ck,
                 "traits": [t for t in st.get("traits") or [] if isinstance(t, str)],
                 "trait_values": st.get("trait_values") if isinstance(st.get("trait_values"), dict) else {}}
            ids = self.obj_cards(o, cards)
            if not holdable & set(ids):
                continue
            hv = (st.get("condition_values") or {}).get(dress["hold"]) if isinstance(st.get("condition_values"), dict) else None
            by = hv.get("by") if isinstance(hv, dict) and dress["hold"] in (st.get("conditions") or []) else None
            o["conditions"] = [{"id": dress["hold"], "by": by}] if by is not None else []
            for t in ids:
                for m in (cards.get(t) or {}).get("modifiers") or [] if isinstance(cards.get(t), dict) else []:
                    if isinstance(m, dict) and m.get("type") == "holdable" and m.get("within") not in (None, ""):
                        try:
                            o["within"] = int(float(self.card_answer(cards.get(t), o, t, m["within"])))
                        except (TypeError, ValueError):
                            pass
            out.append(o)
        return out

    def set_vip_holder(self, name, side):
        """Who holds a character that can be held: its condition (held), with the side."""
        hold = self.map_dress()["hold"]

        def apply(st):
            conds = st.setdefault("conditions", [])
            cv = st.get("condition_values") if isinstance(st.get("condition_values"), dict) else {}
            if side is None:
                if hold in conds:
                    conds.remove(hold)
                cv.pop(hold, None)
            else:
                if hold not in conds:
                    conds.append(hold)
                cv[hold] = {"by": side}
            if cv:
                st["condition_values"] = cv
            else:
                st.pop("condition_values", None)
        self._edit_state(name, f"{name}: held by {side}" if side else f"{name}: nobody holds them", apply)

    def card_answer(self, card, o, tid, v):
        """A card's modifier parameter, worked out for one holder: its questions ("asks") are variables, each
        the holder's answer, else the question's default ("if captured is inside then 0 else 1")."""
        vals = {a["name"]: a.get("default") for a in (card or {}).get("asks") or [] if isinstance(a, dict) and a.get("name")}
        kc = (self.ruleset.data.get("entities") or {}).get(o.get("kind")) if isinstance(self.ruleset.data.get("entities"), dict) else None
        if isinstance(kc, dict) and isinstance(kc.get("trait_values"), dict):   # set on its kind ("terrain: objective, next to it")
            vals.update(kc["trait_values"].get(tid) or {})
        vals.update(((o.get("trait_values") or {}).get(tid) or {}))
        if isinstance(v, str) and v in vals:
            return vals[v]
        if isinstance(v, dict):
            import rules_engine as R
            from ruleset import Action
            ctx = R.ActionContext(self.ruleset, Action("hold", {}), "", {})
            ctx.vars.update(vals)
            try:
                return R.evaluate(v, ctx)
            except Exception:                       # (a rule that can't be worked out: the capture rule's range)
                return None
        return v

    @staticmethod
    def obj_cards(o, cards) -> list:
        """The cards that say what a thing does: its traits, its kind's traits, its kind."""
        kc = cards.get(o.get("kind"))
        kt = [t for t in (kc.get("traits") or []) if isinstance(t, str)] if isinstance(kc, dict) else []
        return list(dict.fromkeys([*(o.get("traits") or []), *kt, o.get("kind")]))

    def map_hold_within(self, bm) -> dict:
        """{object id: squares}: the `within` of the "Can be held" modifier on its traits or kind (a number)."""
        cards, out = self.map_dress()["cards"], {}
        for o in bm.get("objects") or []:
            for t in self.obj_cards(o, cards):
                for m in (cards.get(t) or {}).get("modifiers") or [] if isinstance(cards.get(t), dict) else []:
                    if isinstance(m, dict) and m.get("type") == "holdable" and m.get("within") not in (None, ""):
                        v = self.card_answer(cards.get(t), o, t, m["within"])
                        try:
                            out[o["id"]] = int(float(v))
                        except (TypeError, ValueError):
                            pass
        return out

    def map_kinds(self, bm=None) -> list:
        """[[id, name]] of the kinds a thing on the map can be: the ruleset's entities, then any other kind
        already on the map. A ruleset with no entities gets the older built-in list."""
        ents = getattr(self.ruleset, "entities", {}) or {}
        out = [[k, (e or {}).get("name") or k] for k, e in ents.items()] if ents else [[k, k] for k in KINDS]
        seen = {k for k, _ in out}
        for o in (bm or {}).get("objects") or []:
            if o.get("kind") and o["kind"] not in seen:
                seen.add(o["kind"]); out.append([o["kind"], o["kind"]])
        return out

    # -- group entities --------------------------------------------------
    def unit_reader(self, state) -> dict:
        rs = self.ruleset
        gd = U.group_of(rs, state)
        return {"group": gd, "count": U.count_of(gd, state) if gd else 1, "out": U.out_by_card(rs, state),
                "side": rs.side_of_group(rs.category_of(state)) if rs.categories else None,   # allies share one
                "kind": rs.category_of(state) if rs.categories else None,
                "traits": tuple(str(t).lower() for t in (rs.traits_of(state) if hasattr(rs, "traits_of") else (state or {}).get("traits") or []))}

    def unit_infos(self, names) -> dict:
        """{name: {group, count, side, traits}}, what the map needs to know about each character."""
        return {n: self.unit_reader(self.state_for(n) if hasattr(self, "state_for") else None) for n in names}

    def is_out(self, name) -> bool:
        """A group entity with no bodies left: out of the battle."""
        return U.is_out(self.ruleset, self.state_for(name))

    def map_traits(self) -> dict:
        """{trait id: its name}: the ruleset's traits (and, in older files, battlemap.traits)."""
        cfg = self.ruleset.data.get("battlemap")
        t = cfg.get("traits") if isinstance(cfg, dict) else None
        out = {str(k): (v or {}).get("name") or k for k, v in t.items()} if isinstance(t, dict) else {}
        ents = getattr(self.ruleset, "entities", {}) or {}
        for k, v in (getattr(self.ruleset, "traits", {}) or {}).items():
            if k not in ents:
                out.setdefault(str(k), (v or {}).get("name") or k)
        return out

    def map_dress(self) -> dict:
        """What the map's objects do, from their cards: {"cards": {id: card}, "avoid": trait, "hold": condition}."""
        import goals
        rs = self.ruleset
        cards = {}
        for sec in ("traits", "entities"):                 # (as written: the cards' own modifier lists)
            got = rs.data.get(sec)
            cards.update({str(k): v for k, v in got.items()} if isinstance(got, dict) else {})
        cfg = rs.data.get("battlemap") if isinstance(rs.data.get("battlemap"), dict) else {}
        for k, v in (cfg.get("traits") or {}).items() if isinstance(cfg.get("traits"), dict) else ():
            cards.setdefault(str(k), v)                   # older files: the map's own trait list
        cap = cfg.get("capture") if isinstance(cfg.get("capture"), dict) else {}
        a = goals.avoiding(rs)
        return {"cards": cards, "avoid": a["trait"] if a else "dangerous", "hold": cap.get("condition") or "held"}

    def map_fx(self, bm) -> dict:
        """{object id: [what it does]} from the modifiers of its traits' and kind's cards
        (impassable, blocks_sight, difficult, holdable). A trait with no card: the built-in words."""
        cards, out = self.map_dress()["cards"], {}
        any_hold = any(isinstance(m, dict) and m.get("type") == "holdable"
                       for c in cards.values() if isinstance(c, dict) for m in c.get("modifiers") or [])
        for o in bm.get("objects") or []:
            got = []
            for t in self.obj_cards(o, cards):
                c = cards.get(t)
                if isinstance(c, dict):
                    got += [m["type"] for m in c.get("modifiers") or [] if isinstance(m, dict) and m.get("type") in U.MAP_FX]
                elif t in U.OLD_FX:
                    got.append(t)
            if not any_hold and o.get("kind") == "objective":     # older files: objectives by their kind
                got.append("holdable")
            out[o["id"]] = list(dict.fromkeys(got))
        return out

    def _battle_stamp(self):
        """Changes whenever the map, a sheet or who is where changes on disk."""
        def t(p):
            try:
                s = p.stat()
                return s.st_mtime_ns, s.st_size
            except OSError:
                return None
        act = self.agent.scenes_active_dir
        return (id(self.ruleset), tuple(sorted((p.name, t(p)) for p in act.glob("*.json"))),
                tuple((str(p), t(p)) for p in self.agent.character_paths))

    def board_for(self, name):
        """A units.Board for an action of `name`, or for a whole side without a name (None: no
        battle map in use here)."""
        if not name and self.battle_map_on():          # a side's formula: the scene's map
            name = next(iter(self.battle_map(self.battle_key())["tokens"]), None)
        bm = self.battle_for(name) if name else None
        if not bm:
            return None
        board, cap = U.Board(bm, self._battle_cache[2][self.battle_key(name)], self.unit_reader), self.capture_rule()
        board.cap = cap if cap and cap.get("when") == "move" else None
        self._dress_board(board)
        return board

    def _dress_board(self, board):
        """The ruleset's bad ground and words, for what the board writes."""
        import goals
        import wording
        rs = self.ruleset
        a = goals.avoiding(rs)
        board.avoid_trait = a["trait"] if a else "dangerous"
        board.say = lambda key, **v: wording.say(rs, key, **v)

    def capture_rule(self) -> dict | None:
        cfg = self.ruleset.data.get("battlemap") if self.ruleset else None
        cap = cfg.get("capture") if isinstance(cfg, dict) else None
        return cap if isinstance(cap, dict) else None

    def save_board(self, board, actor):
        """An action changed the map: save it and run the areas' effects for what moved."""
        data = self.load_battles()
        key = self.battle_key(actor)
        self._put_map(data, key, board.bm)
        if board.cap:                              # objectives taken along the way (told by battle_settle)
            now = {o["id"]: U.owner_of(o) for o in board.bm["objects"]}
            self._held_before = {o["id"]: U.owner_of(o) for o in data["maps"][key]["objects"]}
            for o in data["maps"][key]["objects"]:
                if "holdable" in U.fx(board.bm, o) and now.get(o["id"], U.owner_of(o)) != U.owner_of(o):
                    U.set_owner(o, now.get(o["id"]), board.bm.get("hold"))
        self.save_battles(data)
        for who, r in board.moves:
            if who in self.agent.character_names:
                for ev in ("leave", "enter"):
                    for o in r[ev]:
                        self.run_area_effects(who, o, ev)

    @staticmethod
    def _put_map(data, key, bm):
        """Tokens and bodies of `bm` into the saved map (characters who are elsewhere stay)."""
        full = data["maps"].setdefault(key, normalize_map({}))
        full["tokens"].update(bm["tokens"])
        bodies = full.setdefault("bodies", {})
        for n in bm["tokens"]:
            bodies.pop(n, None)
        bodies.update(bm.get("bodies") or {})

    def battle_settle(self, name=None):
        """After a turn: casualties off the saved map, and who holds the objectives now."""
        held, self._held_before = getattr(self, "_held_before", None), None
        if not self.battle_map_on():
            return
        data = self.load_battles()
        key = self.battle_key(name)
        if key not in data["maps"] or not data["maps"][key]["on"]:
            return
        before = json.dumps(data["maps"][key], sort_keys=True)
        bm = self.battle_map(key, data)
        infos = self.unit_infos(bm["tokens"])
        for n in self.present_at(key):
            if n not in bm["tokens"]:
                data["maps"][key]["tokens"].pop(n, None)
                (data["maps"][key].get("bodies") or {}).pop(n, None)
        self._put_map(data, key, bm)
        cap, taken = self.capture_rule(), []
        if cap:
            held = held or {o["id"]: U.owner_of(o) for o in bm["objects"]}
            U.capture(bm, infos, cap.get("range", 1), cap.get("trait"))
            owners = {o["id"]: U.owner_of(o) for o in bm["objects"]}
            taken = [(o["name"], U.owner_of(o)) for o in bm["objects"]
                     if "holdable" in U.fx(bm, o) and U.owner_of(o) != held.get(o["id"], U.owner_of(o))]
            for o in data["maps"][key]["objects"]:
                if "holdable" in U.fx(bm, o) and owners.get(o["id"]) != U.owner_of(o):
                    U.set_owner(o, owners.get(o["id"]), bm.get("hold"))
            for v in bm.get("vips") or []:                 # a VIP: who holds them is their own condition
                before_v = next((c.get("by") for c in v.get("_was") or []), None)
                if U.owner_of(v) != before_v:
                    self.set_vip_holder(v["token"], U.owner_of(v))
                    taken.append((v["name"], U.owner_of(v)))
        if json.dumps(data["maps"][key], sort_keys=True) != before:
            self.save_battles(data)
        for obj, side in taken:
            line = f"{obj}: held by {self.ruleset.category_name(side)}" if side else f"{obj}: contested, nobody holds it"
            self.agent.append_to_active_scene(f"*{line}.*")
            console.print(f"[green]{escape(line)}.[/green]")

    def battle_for(self, name) -> dict | None:
        """The battle map `name` stands on, when it is switched on (and the ruleset allows it)."""
        if not self.battle_map_on():
            return None
        # read-only, and asked many times while working out what can be done: kept until a file changes
        stamp, key = self._battle_stamp(), self.battle_key(name)
        if getattr(self, "_battle_cache", (None,))[0] != stamp:
            self._battle_cache = (stamp, {}, {})
        maps, infos = self._battle_cache[1:]
        if key not in maps:
            maps[key] = self.battle_map(key)
            infos[key] = self.unit_infos(maps[key]["tokens"])
            stamp2 = self._battle_stamp()          # reading the sheets may have filled in defaults
            self._battle_cache = (stamp2, maps, infos)
        bm = maps[key]
        return bm if bm["on"] and name in bm["tokens"] else None

    def battle_speed(self, name) -> int:
        """Squares a move goes. "battlemap": {"speed": "move"} names the stat that says it (or is a
        formula over the actor); a plain number is the speed of everyone without a "speed" stat."""
        st = self.state_for(name) or {}
        cfg = self.ruleset.data.get("battlemap") if isinstance(self.ruleset.data.get("battlemap"), dict) else {}
        s = cfg.get("speed")
        num = lambda v: v if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None   # noqa: E731
        if isinstance(s, str) and s.strip():            # a stat
            v = num(st.get(s.strip()))
            if v is None:
                from rules_engine import value_of
                from ruleset import Action
                v = num(value_of(self.ruleset, Action("speed", {}), {"type": "get", "path": f"actor.{s.strip()}"}, name, st))
            return int(v) if v is not None else DEFAULT_SPEED
        if isinstance(s, dict):                          # a formula
            from rules_engine import value_of
            from ruleset import Action
            v = num(value_of(self.ruleset, Action("speed", {}), s, name, st))
            return int(v) if v is not None else DEFAULT_SPEED
        v = num(st.get("speed"))
        if v is not None:
            return int(v)
        return int(s) if num(s) is not None else DEFAULT_SPEED

    def battle_where(self, speaker, target) -> tuple[int, str] | None:
        """(distance, '3 squares north-east') from speaker to target, or None (no map, the
        target isn't on it, or it's out of sight)."""
        bm = self.battle_for(speaker)
        if not bm:
            return None
        area = area_of(bm, target)
        if area is None:
            return None
        a = bm["tokens"][speaker]
        if target in bm["tokens"] and not self.battle_sees(speaker, target):
            return None
        return self._where(bm, speaker, target, area)

    @staticmethod
    def _where(bm, speaker, target, area):
        """(distance, where) between the nearest bodies."""
        g, mine = G.grid_of(bm), U.bodies_of(bm, speaker)
        a, b = min(((p, nearest_in(bm, area, p)) for p in mine), key=lambda t: (G.distance(g, *t), t))
        if target in bm["tokens"]:
            return distance(bm, a, b), where_text(bm, a, b)
        return distance(bm, a, b), where_area(bm, a, area)

    def battle_sees(self, speaker, target) -> bool:
        """False only when both are on the speaker's battle map and something blocks sight."""
        bm = self.battle_for(speaker)
        if not bm or target not in bm["tokens"] or target == speaker:
            return True
        return self._sight(bm, speaker, target)

    def _sight(self, bm, a, b) -> bool:
        infos = self._battle_cache[2].get(self.battle_key(a)) or {}
        seen = bm.setdefault("_seen", {})              # bm is the kept copy: worked out once
        if (a, b) not in seen:
            seen[(a, b)] = U.sees(bm, a, b, infos)
        return seen[(a, b)]

    def battle_surroundings(self, speaker) -> list[str]:
        """'Durg (foe): 3 squares north-east' lines, nearest first (characters out of sight
        are left out; objects are always known)."""
        bm = self.battle_for(speaker)
        if not bm:
            return []
        steps = around_steps(self.ruleset)
        if steps is not None:                 # the ruleset's own: its "say" lines
            return self._around_from_steps(speaker, steps)
        import action_table
        import wording
        say = lambda key, **v: wording.say(self.ruleset, key, **v)          # noqa: E731
        me = bm["tokens"][speaker]
        rows, foes = [], {}
        for n in list(bm["tokens"]) + [o["name"] for o in bm["objects"]]:
            if n == speaker:
                continue
            area = area_of(bm, n)
            o = next((o for o in bm["objects"] if o["name"] == n), None) if n not in bm["tokens"] else None
            if o is None:
                if not self._sight(bm, speaker, n):
                    continue
                rel = action_table.relation(self, speaker, n)
                label = say(rel) if rel in ("friend", "foe") else rel
                if rel == "foe":
                    foes[n] = None
            else:
                g = G.grid_of(bm)
                size = (f"{len(o['cells'])} {G.unit(g, len(o['cells']))}" if o.get("cells") and len(o["cells"]) > 1
                        else f"{o['w']}×{o['h']}" if not o.get("cells") and o["w"] * o["h"] > 1 else "")
                names = self.map_traits()
                label = ", ".join([o["kind"]] + ([size] if size else []) + [(names[t].lower() if t in names else say("trait_" + t) if t in TRAIT_WORDS else t) for t in o["traits"]]
                                  + ([say("held_by", side=self.ruleset.category_name(U.owner_of(o)))] if U.owner_of(o) else []))
            note = o["note"] if o and o["note"] else ""
            d, where = self._where(bm, speaker, n, area)
            if n in foes:
                foes[n] = d
            rows.append((d, n, label, where + (f" — {note}" if note else "")))
        close = min(foes.values(), default=None)           # (several when equally close)
        label = lambda n, l: say("nearest_enemy", label=l) if n in foes and foes[n] == close else l      # noqa: E731
        rows = [(d, say("around_line", name=n, label=label(n, l), where=where) if l else say("around_line_plain", name=n, where=where))
                for d, n, l, where in rows]
        inside = [o["name"] for o in areas_at(bm, *me)]
        head = [say("you_are_in", places=", ".join(inside))] if inside else []
        return head + [r for _, r in sorted(rows)]

    def _around_from_steps(self, speaker, steps) -> list[str]:
        import copy
        from rules_engine import ActionContext, RuleError, _Missing, evaluate
        from ruleset import Action
        board = self.board_for(speaker)
        if board is None:
            return []
        ctx = ActionContext(self.ruleset, Action("around", {}), speaker, copy.deepcopy(self.state_for(speaker)))
        ctx._board, ctx.preview = board, True
        try:
            evaluate({"type": "sequence", "steps": steps} if isinstance(steps, list) else steps, ctx)
        except (RuleError, _Missing, TypeError, KeyError, ZeroDivisionError) as e:
            return [f"(Around you: {e})"]
        self._around_noted = (speaker, set(getattr(ctx, "card_noted", ()) or ()))   # objects a map card added to
        return [x for x in ctx.said if x]

    def goal_choices(self, speaker, action, ch):
        """What `speaker` could be up to with this action's move (goals.py). Worked out once per
        position; nothing while only looking at which actions are possible."""
        import goals
        if getattr(self, "_goals_off", False):
            return goals.Goals(["…"])
        stamp = self._battle_stamp()
        if getattr(self, "_goal_cache", (None,))[0] != stamp:
            self._goal_cache = (stamp, {})
        d, st = self.phase_now()
        w = (st.get("why") or {}) if d and not st.get("choosing") and self._phase_current_name(st) == speaker else {}
        got, key = self._goal_cache[1], (speaker, action.id, repr(ch), w.get("why"))
        if key not in got:
            got[key] = goals.options(self.ruleset, action, ch, self.board_for(speaker), speaker, self.state_for, w.get("why") or "",
                                     next((p for p, d in action.params.items() if d.get("choices") is ch), None))
        return got[key]

    def battle_move_choices(self, speaker) -> list[str]:
        """Where `speaker` can head to: on a big battle, objects that aren't terrain first, then foes,
        the rest of the terrain, friends."""
        bm = self.battle_for(speaker)
        if not bm:
            return []
        names = [n for n in bm["tokens"] if n != speaker and self._sight(bm, speaker, n)]
        names += [o["name"] for o in bm["objects"]]
        names = list(dict.fromkeys(names))
        away = names
        if bm.get("bodies"):                   # a big battle: only foes are worth running from (shorter prompts)
            import action_table
            away = [n for n in names if n in bm["tokens"] and action_table.relation(self, speaker, n) != "friend"]
            goals = [o["name"] for o in bm["objects"] if o.get("kind") != "terrain"]
            mates = [n for n in names if n in bm["tokens"] and n not in away]
            names = list(dict.fromkeys(goals + away + [n for n in names if n not in mates] + mates))
        return ([f"toward {n}" for n in names] + [f"away from {n}" for n in away] + list(DIRECTIONS))

    # -- moving -----------------------------------------------------------
    def battle_move(self, who, how, steps=None, journaled=True, scene_line=True) -> str | None:
        """Move `who` ('toward Durg', 'away from the crate', 'north-east', optional squares).
        Areas crossed run their enter / leave effects. Returns what happened, or None."""
        if not self.battle_map_on():
            console.print(f"[yellow]The battle map is off in {escape(self.ruleset.name)} (Edit rules → Options).[/yellow]")
            return None
        key = self.battle_key(who)
        data = self.load_battles()
        bm_all = data["maps"].setdefault(key, normalize_map({}))
        bm = self.battle_map(key, data)
        try:
            mode, ref, n = parse_move(how, things(bm))
            speed = self.battle_speed(who)
            steps = min(n, speed) if n and steps is None else (steps or speed)
            start = list(bm["tokens"][who]) if who in bm["tokens"] else None
            infos = self.unit_infos(bm["tokens"])
            crossed = None
            if (infos.get(who) or {}).get("group") or mode == "cell":      # a group, or to a given cell
                board = U.Board(bm, infos, self.unit_reader)
                self._dress_board(board)
                r = board.go(who, how, steps)
                what = r["text"]
                bm = board.bm
                pos = bm["tokens"][who]
                crossed = [(o, "leave") for o in r["leave"]] + [(o, "enter") for o in r["enter"]]
            else:
                pos, what, path = plan_move(bm, who, mode, ref, steps)
        except BattleError as e:
            console.print(f"[yellow]{escape(str(e))}[/yellow]")
            return None
        bm["tokens"][who] = pos
        self._put_map(data, key, bm)               # newly placed tokens are kept
        if journaled:
            self.journal.begin(what)
        try:
            self.save_battles(data)
            if scene_line:
                self.agent.append_to_active_scene(f"*{what}.*")
            console.print(f"[green]{escape(what)}.[/green]")
            for o, ev in (crossings(bm, start, path) if crossed is None else crossed):
                self.run_area_effects(who, o, ev)
            self.battle_settle(who)
            if journaled:
                self.journal.commit()
        except BaseException:
            if journaled:
                self.journal.abort()
            raise
        return what

    def run_area_effects(self, who, o, event):
        """An area's effects for `who` ('enter', 'leave', 'stay'): commands (/mod, /set, /cond,
        /trait, /r) with {who}, or plain lines written to the scene. Inside the current undo step."""
        for t in dict.fromkeys([*(o.get("traits") or []), o.get("kind")]):     # the cards' own moments
            if t and hasattr(self, "_card_event"):
                self._card_event(who, "traits", t, event)
        lines = (o.get("effects") or {}).get(event) or []
        if not lines:
            return
        word = {"enter": "enters", "leave": "leaves", "stay": "is in"}[event]
        console.print(f"[cyan]{escape(who)} {word} {escape(o['name'])}.[/cyan]")
        for line in lines:
            line = line.replace("{who}", who)
            if line.startswith("/"):
                if line.split()[0].lower() not in EFFECT_COMMANDS:
                    console.print(f"[yellow]{escape(o['name'])}: {escape(line.split()[0])} can't be an effect.[/yellow]")
                    continue
                handler, arg = self.parser.parse(line)
                if handler:
                    handler.execute(self, arg)
            else:
                self.agent.append_to_active_scene(f"*{line}*")

    def battle_stay_effects(self, who):
        """At the start of `who`'s turn: the 'while inside' effects of the areas they stand in."""
        bm = self.battle_for(who)
        if not bm:
            return
        for o in areas_at(bm, *bm["tokens"][who]):
            self.run_area_effects(who, o, "stay")

    def battle_map_on(self) -> bool:
        """The ruleset's battle_map option (off: no grid, no distances, no moves)."""
        return self.option("battle_map") if hasattr(self, "option") else True

    def resolve_move(self, speaker, decision, prior_answers=None) -> dict:
        """Inside the turn's journal transaction: the character moves (no question asked)."""
        how = decision.get("move") or (f"toward {decision['target']}" if decision.get("target") else "")
        if not how:
            console.print(f"[yellow]{escape(speaker)} wants to move but didn't say where: nothing happens.[/yellow]")
            return {}
        if self.battle_for(speaker):
            self.battle_move(speaker, how, journaled=False)
        return {}

    def cmd_move(self, arg):
        """/move <who> toward|away from <something> [squares] · /move <who> <direction> [squares]"""
        arg = " ".join(self._split_who(arg))       # "Red Fodder" in quotes, or as it is
        names = sorted(self.agent.character_names, key=len, reverse=True)
        who = next((n for n in names if arg.lower().startswith(n.lower() + " ")), None)
        if not who:
            console.print("[yellow]Usage: /move <who> toward|away from <someone or something> [squares]"
                          " · /move <who> north-east [squares][/yellow]")
            return
        if not self.battle_for(who):
            console.print(f"[yellow]{escape(who)}'s place has no battle map switched on (Battle view).[/yellow]")
            return
        rest = arg[len(who):].strip()
        try:
            steps = parse_move(rest, things(self.battle_for(who)))[2]      # a number given here isn't capped by speed
        except BattleError:
            steps = None
        self.battle_move(who, rest, steps=steps)

    # -- GM edits (web UI) -------------------------------------------------
    def battle_edit(self, key, op, **kw) -> str:
        """Ops: on, size, grid, token, object_add, object_edit, object_cells, object_move, object_remove.
        Raises BattleError. Returns a label (logged)."""
        if not self.battle_map_on():
            raise BattleError(f"The battle map is off in {self.ruleset.name} (Edit rules → Options).")
        data = self.load_battles()
        bm_all = data["maps"].setdefault(str(key or ""), normalize_map({}))
        bm = self.battle_map(str(key or ""), data)
        self._put_map(data, str(key or ""), bm)
        place = self._battle_place_name(key)
        if op == "on":
            bm_all["on"] = bool(kw.get("value"))
            label = f"Battle map {'on' if bm_all['on'] else 'off'}: {place}"
        elif op == "grid":                     # square / hex (flat-top or pointy-top)
            shape = "hex" if kw.get("shape") == "hex" else "square"
            orient = "pointy" if kw.get("orient") == "pointy" else "flat"
            was = G.grid_of(bm_all)
            if shape == "hex":
                bm_all["grid"] = {"shape": "hex", "orient": orient}
                for o in bm_all["objects"]:     # rectangles become painted cells
                    if not o.get("cells"):
                        o["cells"] = cells_of_obj(o)
            else:
                bm_all.pop("grid", None)
            bm_all.update(normalize_map(bm_all))
            if bm_all.get("grid") is None:
                bm_all.pop("grid", None)
            label = (f"Battle map: {'hexes, ' + ('flat' if orient == 'flat' else 'pointy') + '-top' if shape == 'hex' else 'squares'}: {place}"
                     if was != G.grid_of(bm_all) else f"Battle map grid unchanged: {place}")
        elif op == "size":
            g = G.grid_of(bm_all)
            w, h = _int(kw.get("w"), bm_all["w"]), _int(kw.get("h"), bm_all["h"])
            if not (4 <= w <= MAX_SIDE and 4 <= h <= MAX_SIDE):
                raise BattleError(f"A side is 4 to {MAX_SIDE} {G.unit(g, 2)}.")
            bm_all["w"], bm_all["h"] = w, h
            for o in bm_all["objects"]:
                if o.get("cells"):
                    o["cells"] = [c for c in o["cells"] if c[0] < w and c[1] < h] or [[min(o["x"], w - 1), min(o["y"], h - 1)]]
                    continue
                o["w"], o["h"] = min(o["w"], w), min(o["h"], h)
                o["x"], o["y"] = min(o["x"], w - o["w"]), min(o["y"], h - o["h"])
            placed = {}                        # tokens off the new edge: the nearest free square
            for n, xy in sorted(bm_all["tokens"].items(), key=lambda kv: (kv[1][0] >= w or kv[1][1] >= h, kv[0])):
                spot = [min(xy[0], w - 1), min(xy[1], h - 1)]
                if tuple(spot) in {tuple(v) for v in placed.values()}:
                    spot = free_square({"w": w, "h": h, "tokens": placed, **({"grid": g} if G.is_hex(g) else {})}, near=spot)
                placed[n] = spot
            bm_all["tokens"] = placed
            bm_all.pop("bodies", None)             # groups form up again around their token
            bm_all.update(normalize_map(bm_all))
            label = f"Battle map {w}×{h}: {place}"
        elif op == "token":
            n = str(kw.get("name", ""))
            if n not in bm["tokens"]:
                raise BattleError(f"{n} isn't here.")
            x, y = _int(kw.get("x"), 0), _int(kw.get("y"), 0)
            if not (0 <= x < bm_all["w"] and 0 <= y < bm_all["h"]):
                raise BattleError(f"That {G.unit(G.grid_of(bm_all))} is off the map.")
            gd = self.unit_reader(self.state_for(n))["group"]
            cells, i = U.bodies_of(bm, n), kw.get("body")
            if gd and isinstance(i, int) and 0 <= i < len(cells):      # one body of a group
                if (x, y) in occupied(bm, skip=n) or [x, y] in cells[:i] + cells[i + 1:]:
                    raise BattleError("Someone already stands there.")
                if not U.coherent(G.grid_of(bm), cells[:i] + [[x, y]] + cells[i + 1:], gd):
                    raise BattleError(f"{n} would be split up (out of coherency).")
                cells[i] = [x, y]
            elif (x, y) in occupied(bm, skip=n):
                raise BattleError("Someone already stands there.")
            elif gd:                               # the whole group, in formation
                cells = U.formation_at(bm, n, gd, [x, y])
                if not cells:
                    raise BattleError(f"There's no room for all of {n} there.")
            if any("impassable" in U.fx(bm_all, o) for o in areas_at(bm_all, x, y)):
                raise BattleError("Nobody can stand there (impassable).")
            if gd:
                U.set_bodies(bm_all, n, cells)
            else:
                bm_all["tokens"][n] = [x, y]
            label = f"{n} → {G.unit(G.grid_of(bm_all))} {x + 1},{y + 1}"
        elif op == "object_add":
            name = " ".join(str(kw.get("name", "")).split())
            if not name:
                raise BattleError("Name the object.")
            ids = {o["id"] for o in bm_all["objects"]}
            i = 1
            while f"o{i}" in ids:
                i += 1
            xy = [_int(kw.get("x"), -1), _int(kw.get("y"), -1)]
            if not (0 <= xy[0] < bm_all["w"] and 0 <= xy[1] < bm_all["h"]):
                xy = free_square(bm)
            bm_all["objects"].append({"id": f"o{i}", "name": name,
                                      "kind": str(kw.get("kind") or self.ruleset.default_kind("map") or "other"),
                                      "x": xy[0], "y": xy[1], "w": 1, "h": 1, "traits": [], "effects": {},
                                      "note": " ".join(str(kw.get("note") or "").split()),
                                      **({"cells": [xy]} if G.is_hex(G.grid_of(bm_all)) else {})})
            bm_all.update(normalize_map(bm_all))
            label = f"Added {name} to the battle map"
        elif op in ("object_edit", "object_move", "object_remove", "object_cells"):
            o = next((o for o in bm_all["objects"] if o["id"] == kw.get("id")), None)
            if not o:
                raise BattleError("That object isn't there any more.")
            if op == "object_remove":
                bm_all["objects"].remove(o)
                label = f"Removed {o['name']} from the battle map"
            elif op == "object_cells":         # painted: exactly these cells
                cells = []
                for c in kw.get("cells") or []:
                    q = [_int(c[0], -1), _int(c[1], -1)] if isinstance(c, (list, tuple)) and len(c) == 2 else None
                    if q and 0 <= q[0] < bm_all["w"] and 0 <= q[1] < bm_all["h"] and q not in cells:
                        cells.append(q)
                if not cells:
                    raise BattleError("An object needs at least one cell (remove it instead).")
                o["cells"] = cells
                bm_all.update(normalize_map(bm_all))
                label = f"{o['name']}: {len(cells)} {G.unit(G.grid_of(bm_all), len(cells))}"
            elif op == "object_move":
                x, y = _int(kw.get("x"), o["x"]), _int(kw.get("y"), o["y"])
                g = G.grid_of(bm_all)
                if o.get("cells"):             # the shape moves along (on hexes: as a shape, not cell by cell)
                    if G.is_hex(g):
                        aq, ar, _ = G.to_cube(g, o["x"], o["y"])
                        bq, br, _ = G.to_cube(g, x, y)
                        moved = [G.from_cube(g, cq + bq - aq, cr + br - ar)
                                 for cq, cr, _ in (G.to_cube(g, *c) for c in o["cells"])]
                    else:
                        moved = [[c[0] + x - o["x"], c[1] + y - o["y"]] for c in o["cells"]]
                    if any(not (0 <= c[0] < bm_all["w"] and 0 <= c[1] < bm_all["h"]) for c in moved):
                        raise BattleError("That's off the map.")
                    o["cells"] = moved
                    bm_all.update(normalize_map(bm_all))
                else:
                    if not (0 <= x <= bm_all["w"] - o["w"] and 0 <= y <= bm_all["h"] - o["h"]):
                        raise BattleError("That's off the map.")
                    o["x"], o["y"] = x, y
                label = f"{o['name']} → {G.unit(g)} {x + 1},{y + 1}"
            else:
                name = " ".join(str(kw.get("name", o["name"])).split())
                if not name:
                    raise BattleError("Name the object.")
                o["name"], o["note"] = name, " ".join(str(kw.get("note", o["note"]) or "").split())
                if kw.get("kind") and str(kw["kind"]).strip():
                    o["kind"] = " ".join(str(kw["kind"]).split())
                if isinstance(kw.get("stats"), dict):
                    o["stats"] = {str(k): v for k, v in kw["stats"].items() if str(k).strip() and v not in (None, "")}
                    if not o["stats"]:
                        del o["stats"]
                if ("ow" in kw or "oh" in kw) and not o.get("cells"):
                    ow, oh = _int(kw.get("ow"), o["w"]), _int(kw.get("oh"), o["h"])
                    if not (1 <= ow <= bm_all["w"] and 1 <= oh <= bm_all["h"]):
                        raise BattleError("That size doesn't fit on the map.")
                    o["w"], o["h"] = ow, oh
                    o["x"], o["y"] = min(o["x"], bm_all["w"] - ow), min(o["y"], bm_all["h"] - oh)
                if "traits" in kw:
                    o["traits"] = _traits(kw.get("traits"))
                if isinstance(kw.get("trait_values"), dict) or "traits" in kw:
                    tv = _trait_values({"traits": o["traits"], "trait_values": kw.get("trait_values", o.get("trait_values"))})
                    if tv:
                        o["trait_values"] = tv
                    else:
                        o.pop("trait_values", None)
                if "owner" in kw:
                    U.set_owner(o, str(kw["owner"] or "") or None, self.map_dress()["hold"])
                if isinstance(kw.get("conditions"), list):
                    held = [c for c in o.get("conditions") or [] if isinstance(c, dict)]
                    o["conditions"] = held + [c for c in _conds(kw["conditions"]) if isinstance(c, str)]
                    if not o["conditions"]:
                        del o["conditions"]
                if "effects" in kw:
                    eff = _effects(kw.get("effects"))
                    bad = check_effects(eff)
                    if bad:
                        raise BattleError("; ".join(bad))
                    o["effects"] = eff
                label = f"Edited {name} on the battle map"
        else:
            raise BattleError(f"Unknown battle map change {op!r}.")
        self.journal.begin(label)
        try:
            self.save_battles(data)
            if op in ("token", "object_move", "object_cells", "object_add"):
                self.battle_settle()
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        return label

    def _battle_place_name(self, key) -> str:
        if not key:
            return "this scene"
        m = self.load_map()
        p = m["places"].get(key)
        return p["name"] if p else key

    def battle_payload(self, key=None) -> dict:
        """For the web UI: the battle map of `key` (default: the focus place) and the places."""
        import action_table
        import map as mp
        m = self.load_map()
        places = [{"id": pid, "name": p["name"]} for pid, p in mp.kept_places(m).items()]
        if key is None or (key and key not in m["places"]):
            key = self.battle_key()
        bm = self.battle_map(key)
        rs = self.ruleset
        groups = {n: (rs.category_name(rs.category_of(self.state_for(n))) if rs.categories else "")
                  for n in bm["tokens"]}
        bm = dict(bm, objects=[dict(o, owner=U.owner_of(o)) if U.owner_of(o) else o for o in bm["objects"]])
        return {"key": key, "place": self._battle_place_name(key), "places": places, **bm,
                "groups": groups, "kinds": self.map_kinds(bm), "bodies": bm.get("bodies") or {},
                "trait_list": [[k, v] for k, v in {**self.map_traits(), **{t: w for t, w in TRAIT_WORDS.items() if t not in self.map_traits()}}.items()],
                "condition_list": [[k, (v or {}).get("name") or k] for k, v in (rs.conditions or {}).items()],
                "trait_asks": {k: c["asks"] for k, c in self.map_dress()["cards"].items() if isinstance(c, dict) and isinstance(c.get("asks"), list) and c["asks"]},
                "sides": [[k, rs.category_name(k)] for k in rs.categories],
                "speed": {n: self.battle_speed(n) for n in bm["tokens"]}}
