# units.py — group entities (several bodies on the battle map, one sheet) and what rules can
# ask the battle map.
#
# A character is a group entity when it has a trait with a "group" entry in the ruleset:
#   "traits": {"coherency": {"show_on_card": false, "group": {
#       "count": "models",      the stat that says how many bodies there are (0: out of the battle)
#       "link": 1,              each body stays this close to another body of the group (cells)
#       "spread": 8,            and this close to every other one
#       "gap": 1,               doesn't end a move this close to another group that has a gap
#       "foe_gap": 1,           nor to a foe (and can't walk through that zone, except to charge)
#       "blocks_sight": true,   its bodies hide what is behind them
#       "casualties": "owner"}}} which bodies fall: "outermost" (default), "closest" to the enemy,
#                               or the "owner" picks (you, on the map; an AI's unit: outermost)
# Every entry but "count" is optional. Bodies are kept in battlemaps.json ("bodies": {name:
# [[x, y], …]}); the first one is also the character's token, so everything that only knows
# tokens keeps working. When the count goes down, bodies go from the outside in, never
# splitting the group; when it goes up, new ones appear next to the others.
#
# Board: the battle map as one action sees it. It works on a copy; the game saves it only when
# the whole action resolved (like sheets).

import copy
import heapq
import math

import grid as G

CASUALTIES = ("outermost", "closest", "owner")
INF = 10 ** 6


# ----------------------------------------------------------------------
# Definitions
# ----------------------------------------------------------------------
def group_of(ruleset, state) -> dict | None:
    """The "group" entry of the first of the character's traits that has one."""
    if not isinstance(state, dict):
        return None
    low = {str(k).lower(): v for k, v in (getattr(ruleset, "traits", {}) or {}).items()}
    for t in (ruleset.traits_of(state) if hasattr(ruleset, "traits_of") else state.get("traits") or []):
        e = low.get(str(t).lower())
        if isinstance(e, dict) and isinstance(e.get("group"), dict):
            return e["group"]
    return None


def count_of(gd, state) -> int:
    v = (state or {}).get(gd.get("count") or "count", 1)
    return max(0, int(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else 1


def is_out(ruleset, state) -> bool:
    """Out of play: a group entity with no bodies left, or a card's "Out of play when" holds."""
    gd = group_of(ruleset, state)
    if gd and count_of(gd, state) <= 0:
        return True
    return out_by_card(ruleset, state)


def out_by_card(ruleset, state) -> bool:
    """A card they have (trait, condition, their kind) says "Out of play when …", and it holds."""
    if not isinstance(state, dict) or not hasattr(ruleset, "data"):
        return False
    data = ruleset.data
    ids = list(ruleset.traits_of(state)) if hasattr(ruleset, "traits_of") else list(state.get("traits") or [])
    ids += [c for c in state.get("conditions") or [] if isinstance(c, str)]
    whens = []
    for sec in ("traits", "entities", "conditions"):
        cards = data.get(sec) if isinstance(data.get(sec), dict) else {}
        for t in ids:
            c = cards.get(t)
            for m in (c.get("modifiers") or []) if isinstance(c, dict) and isinstance(c.get("modifiers"), list) else []:
                if isinstance(m, dict) and m.get("type") == "out" and m.get("when") is not None:
                    whens.append(m["when"])
    if not whens:
        return False
    import rules_engine as R
    from ruleset import Action
    ctx = R.ActionContext(ruleset, Action("out", {}), str(state.get("name") or ""), state)
    for w in whens:
        try:
            if R.evaluate(w, ctx):
                return True
        except Exception:
            pass
    return False


def validate_group(where, gd) -> list[str]:
    if not isinstance(gd, dict):
        return [f"{where}: group must be an object like {{\"count\": \"models\", \"link\": 1}}"]
    out = []
    if not isinstance(gd.get("count"), str) or not gd["count"].strip():
        out.append(f"{where}: a group needs \"count\", the stat that says how many bodies it has")
    for k in ("link", "spread", "gap", "foe_gap"):
        v = gd.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < (1 if k in ("link", "spread") else 0)):
            out.append(f"{where}: group {k} must be a number of squares")
    if gd.get("casualties") not in (None, *CASUALTIES):
        out.append(f"{where}: casualties must be {', '.join(CASUALTIES[:-1])} or {CASUALTIES[-1]}")
    for k in gd:
        if k not in ("casualties", "count", "link", "spread", "gap", "foe_gap", "blocks_sight"):
            out.append(f"{where}: unknown group entry {k!r}")
    return out


# ----------------------------------------------------------------------
# Coherency
# ----------------------------------------------------------------------
def coherent(g, cells, gd) -> bool:
    """Every body is within `link` of another, within `spread` of all, and the group is in one piece."""
    if len(cells) <= 1:
        return True
    link, spread = gd.get("link"), gd.get("spread")
    if spread and any(G.distance(g, a, b) > spread for i, a in enumerate(cells) for b in cells[i + 1:]):
        return False
    if not link:
        return True
    seen, todo = {0}, [0]
    while todo:
        a = cells[todo.pop()]
        for j, b in enumerate(cells):
            if j not in seen and G.distance(g, a, b) <= link:
                seen.add(j)
                todo.append(j)
    return len(seen) == len(cells)


def _mid(g, cells):
    pts = [G.center(g, *c) for c in cells]
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def _far(g, c, pt):
    x, y = G.center(g, *c)
    return (x - pt[0]) ** 2 + (y - pt[1]) ** 2


def shrink(g, cells, gd, n, enemy=None) -> list:
    """Keep `n` bodies, never splitting the group: the outermost go first, or with `enemy` (the
    enemy's cells) and "casualties": "closest", the ones closest to them."""
    close = [list(c) for c in enemy or []] if gd.get("casualties") == "closest" else []
    cells = [list(c) for c in cells]
    while len(cells) > max(0, n):
        mid = _mid(g, cells)
        order = sorted(range(len(cells)), key=lambda i: (min((G.distance(g, cells[i], e) for e in close), default=0),
                                                         -_far(g, cells[i], mid), cells[i]))
        pick = next((i for i in order if coherent(g, cells[:i] + cells[i + 1:], gd)), order[0])
        del cells[pick]
    return cells


def grow(bm, cells, gd, n, taken) -> list:
    """Add bodies (up to `n`) on free cells next to the group, keeping it round."""
    g = G.grid_of(bm)
    cells = [list(c) for c in cells]
    bad = taken | impassable(bm)
    link, spread = int(gd.get("link") or 1), gd.get("spread")
    while len(cells) < n:
        mid, have = _mid(g, cells), {tuple(c) for c in cells}
        ring = {tuple(q) for c in cells for q in _within(g, bm, c, link)} - have
        ok = [q for q in ring if q not in bad and (not spread or all(G.distance(g, q, c) <= spread for c in cells))]
        if not ok:
            break                                  # no room: fewer bodies shown than the count
        cells.append(list(min(ok, key=lambda q: (_far(g, q, mid), q))))
    return cells


def _within(g, bm, c, r) -> list:
    """Cells of the map within r of c."""
    if r <= 1:
        return [q for q in G.neighbors(g, *c) if 0 <= q[0] < bm["w"] and 0 <= q[1] < bm["h"]]
    return [[x, y] for x in range(max(0, c[0] - r - 1), min(bm["w"], c[0] + r + 2))
            for y in range(max(0, c[1] - r - 1), min(bm["h"], c[1] + r + 2)) if 0 < G.distance(g, c, [x, y]) <= r]


# ----------------------------------------------------------------------
# The map as sets (one pass over the objects, instead of asking cell by cell)
# ----------------------------------------------------------------------
def _cells(o):
    if o.get("cells"):
        return [tuple(c) for c in o["cells"]]
    return [(x, y) for y in range(o["y"], o["y"] + o["h"]) for x in range(o["x"], o["x"] + o["w"])]


def with_trait(bm, trait) -> list:
    return [o for o in bm.get("objects") or [] if trait in (o.get("traits") or [])]


# What a map object does comes from its traits' and kind's cards ("impassable", "blocks_sight",
# "difficult", "holdable" modifiers), worked out by the game into bm["fx"] {object id: [...]}.
# A map without it (older files, tests) reads the built-in trait words, and kind "objective" as holdable.
OLD_FX = ("impassable", "blocks_sight", "difficult")
MAP_FX = ("impassable", "blocks_sight", "difficult", "holdable")


def fx(bm, o) -> set:
    got = (bm.get("fx") or {}).get(o.get("id")) if isinstance(bm, dict) and "fx" in bm else None
    if got is None:
        got = [t for t in o.get("traits") or [] if t in OLD_FX] + (["holdable"] if o.get("kind") == "objective" else [])
    return set(got) | set(o.get("_fx") or ())


def with_fx(bm, effect) -> list:
    return [o for o in bm.get("objects") or [] if effect in fx(bm, o)]


def fx_cells(bm, effect) -> set:
    return {c for o in with_fx(bm, effect) for c in _cells(o)}


def is_a(o, kinds) -> bool:
    """Does a map object count as one of `kinds`: its kind, or one of its traits ("objective")."""
    kinds = [kinds] if isinstance(kinds, str) else kinds
    return o.get("kind") in kinds or any(t in kinds for t in o.get("traits") or [])


def hold_within(bm, o, rng):
    """How close a side must stand to take it: its "Can be held" modifier's `within`, else the capture rule's."""
    w = (bm.get("hold_within") or {}).get(o.get("id")) if isinstance(bm, dict) else None
    return rng if w is None else w


def avoid_cells(bm) -> set:
    """The bad ground moves try not to cross (the ruleset's "avoid" trait, put in bm["avoid"] by the game)."""
    return trait_cells(bm, bm.get("avoid") or "dangerous")


def owner_of(o):
    """Who holds a map object: the side on its holding condition ({"id": "held", "by": side});
    older files: its "owner"."""
    for c in o.get("conditions") or []:
        if isinstance(c, dict) and c.get("by") is not None:
            return c["by"]
    return o.get("owner")


def set_owner(o, side, cond="held"):
    o.pop("owner", None)
    keep = [c for c in o.get("conditions") or [] if not (isinstance(c, dict) and c.get("by") is not None)]
    if side is not None:
        keep.append({"id": cond or "held", "by": side})
    if keep:
        o["conditions"] = keep
    else:
        o.pop("conditions", None)


def trait_cells(bm, trait) -> set:
    return {c for o in with_trait(bm, trait) for c in _cells(o)}


def impassable(bm) -> set:
    return fx_cells(bm, "impassable")


def bodies_of(bm, name) -> list:
    """The cells `name` stands on ([] when it isn't on the map)."""
    b = (bm.get("bodies") or {}).get(name)
    if b:
        return [list(c) for c in b]
    return [list(bm["tokens"][name])] if name in bm["tokens"] else []


def set_bodies(bm, name, cells, group=True):
    bm["tokens"][name] = list(cells[0])
    if group:
        bm.setdefault("bodies", {})[name] = [list(c) for c in cells]


def gap_between(g, a, b) -> int:
    """Distance between two sets of cells."""
    return min((G.distance(g, p, q) for p in a for q in b), default=INF)


def reconcile(bm, infos, enemy=None, choose=None):
    """enemy: the cells of whoever caused the losses; choose(name, cells, group, n) -> the bodies
    its owner keeps, or None.
    Make the bodies match the sheets: infos = {name: {"group": gd or None, "count": n}}."""
    g = G.grid_of(bm)
    bodies = bm.setdefault("bodies", {})
    for n in list(bm["tokens"]):
        info = infos.get(n)
        if not info:
            continue
        gd = info.get("group")
        if not gd:
            bodies.pop(n, None)
            continue
        want = info["count"]
        if want <= 0:                              # nobody left: off the map
            bm["tokens"].pop(n)
            bodies.pop(n, None)
            continue
        cells = bodies_of(bm, n)
        if cells[0] != list(bm["tokens"][n]):      # the token was moved by something that only knows tokens
            cells = formation_at(bm, n, gd, bm["tokens"][n]) or [list(bm["tokens"][n])]
        if len(cells) > want:
            kept = choose(n, cells, gd, want) if choose and gd.get("casualties") == "owner" else None
            cells = kept or shrink(g, cells, gd, want, enemy)
        elif len(cells) < want:
            cells = grow(bm, cells, gd, want, occupied(bm, n))
        set_bodies(bm, n, cells)


def occupied(bm, skip=None) -> set:
    return {tuple(c) for n in bm["tokens"] if n != skip for c in bodies_of(bm, n)}


# ----------------------------------------------------------------------
# Moving a group
# ----------------------------------------------------------------------
def _zones(bm, who, infos, charge=None, pierce=False):
    """(cells it can't enter, cells it can't end on). charge: the one it may touch."""
    g, me = G.grid_of(bm), infos.get(who) or {}
    gd = me.get("group") or {}
    walls = impassable(bm)
    others = occupied(bm, who)
    no_end, no_pass = set(others) | walls, set(walls)
    if not pierce:
        no_pass |= others
    for n in bm["tokens"]:
        if n == who or n == charge:
            continue
        o = infos.get(n) or {}
        foe = me.get("side") is not None and o.get("side") is not None and me["side"] != o["side"]
        r = max(gd.get("foe_gap") or 0 if foe else 0,
                min(gd.get("gap") or 0, (o.get("group") or {}).get("gap") or 0))
        if r <= 0:
            continue
        zone = {tuple(q) for c in bodies_of(bm, n) for q in _within(g, bm, c, int(r))}
        no_end |= zone
        if foe and charge is None and not pierce and gd.get("foe_gap"):
            no_pass |= zone                        # only a charge walks past a foe this close
    return no_pass, no_end


def _reach(bm, start, no_pass, hard, danger, budget=None, stop_at=None):
    """Cheapest cost to every cell from `start`: (cost, prev). Difficult cells cost 2; between
    equal ways, the one with the fewest dangerous cells."""
    g, w, h = G.grid_of(bm), bm["w"], bm["h"]
    s = tuple(start)
    cost, prev, todo = {s: 0.0}, {}, [(0.0, s)]
    while todo:
        c, p = heapq.heappop(todo)
        if c > cost[p]:
            continue
        for q in G.neighbors(g, *p):
            q = tuple(q)
            if not (0 <= q[0] < w and 0 <= q[1] < h) or q in no_pass:
                continue
            nc = c + (2 if q in hard else 1) + (0.001 if q in danger else 0)
            if (budget is None or int(nc) <= budget) and nc < cost.get(q, INF):
                cost[q], prev[q] = nc, p
                heapq.heappush(todo, (nc, q))
    return cost, prev


def _trace(prev, start, end) -> list:
    path, q, s = [], tuple(end), tuple(start)
    while q != s:
        path.append(list(q))
        q = prev[q]
    return path[::-1]


def _shift(g, c, a, b):
    """c moved as a is moved to b (on hexes: along the hex axes)."""
    if not G.is_hex(g):
        return [c[0] + b[0] - a[0], c[1] + b[1] - a[1]]
    cq, cr, _ = G.to_cube(g, *c)
    aq, ar, _ = G.to_cube(g, *a)
    bq, br, _ = G.to_cube(g, *b)
    return G.from_cube(g, cq + bq - aq, cr + br - ar)


def _place(g, cells, lead, at, gd, options, wish):
    """Put every body around the lead (now at `at`): options(i) = {cell: cost} body i may end on,
    wish(i, cell) = how far that is from where it would like to be. None when one has no place."""
    link, spread = gd.get("link"), gd.get("spread")
    placed, out = [tuple(at)], {lead: list(at)}
    rest = sorted((i for i in range(len(cells)) if i != lead), key=lambda i: (G.distance(g, cells[i], cells[lead]), i))
    for i in rest:
        best = None
        for q, c in options(i).items():
            if q in placed:
                continue
            if link and not any(G.distance(g, q, p) <= link for p in placed):
                continue
            if spread and any(G.distance(g, q, p) > spread for p in placed):
                continue
            k = (wish(i, q), c, q)
            if best is None or k < best:
                best = k
        if best is None:
            return None
        placed.append(best[2])
        out[i] = list(best[2])
    return [out[i] for i in range(len(cells))]


def formation_at(bm, who, gd, at):
    """The group's bodies with its token put on `at` (dragged there): same shape where there's
    room, squeezed together where there isn't. None: no room at all."""
    g = G.grid_of(bm)
    cells = bodies_of(bm, who) if who in (bm.get("bodies") or {}) else [list(at)]
    if not cells:
        return None
    bad = occupied(bm, who) | impassable(bm)
    if tuple(at) in bad:
        return None
    n, start = len(cells), cells[0]
    free = {tuple(q): 0 for q in [[x, y] for x in range(bm["w"]) for y in range(bm["h"])]
            if tuple(q) not in bad and G.distance(g, q, at) <= (gd.get("spread") or n + 2)}

    def wish(i, q):
        return _far(g, q, G.center(g, *_shift(g, cells[i], start, at)))
    return _place(g, cells, 0, at, gd, lambda i: free, wish)


def move(bm, who, infos, mode, ref_cells=None, steps=0, direction="", charge=None) -> dict:
    """Walk `who` (a group or a single token): mode "toward" | "away" | "dir" | "cell".
    ref_cells: the cells it goes toward / away from. charge: the name of the one it may touch.
    Changes bm. Returns {"moved", "contact", "crossed": [objects], "before", "after", "paths"}."""
    g = G.grid_of(bm)
    info = infos.get(who) or {}
    gd = info.get("group") or {}
    cells = bodies_of(bm, who)
    steps = max(0, int(steps))
    hard, danger = fx_cells(bm, "difficult"), avoid_cells(bm)
    memo = bm.get("_memo") if not charge else None       # (goals.py tries many moves from one spot)
    if memo is None:
        memo = {}
    if "zones" not in memo:
        memo["zones"] = _zones(bm, who, infos, charge)
    no_pass, no_end = memo["zones"]

    def ways(c, budget):
        k = (tuple(c), budget)
        if k not in memo:
            memo[k] = _reach(bm, c, no_pass, hard, danger, budget)
        return memo[k]
    ref = [list(c) for c in ref_cells or []]
    mid = _mid(g, cells)
    seen = {}

    def near(c):
        c = tuple(c)
        if c not in seen:
            seen[c] = min(G.distance(g, c, r) for r in ref)
        return seen[c]
    if mode == "toward":
        lead = min(range(len(cells)), key=lambda i: (near(cells[i]), i))
    elif mode == "away":
        lead = max(range(len(cells)), key=lambda i: (near(cells[i]), -i))
    else:
        lead = min(range(len(cells)), key=lambda i: (_far(g, cells[i], mid), i))
    reach = [None] * len(cells)

    def reach_of(i):
        if reach[i] is None:
            reach[i] = ways(cells[i], steps)
        return reach[i]
    cost, prev = reach_of(lead)
    start = tuple(cells[lead])
    ok = [q for q in cost if q not in no_end or q == start]
    if mode == "toward" or mode == "cell":
        here = near(start)
        full, fprev = ways(cells[lead], None)               # the whole way there
        ends = [q for q in full if q not in no_end]
        order = [start]
        if ends and here > 0:
            goal = min(ends, key=lambda q: (near(q), full[q], q))
            if near(goal) < here or charge:
                way = [q for q in map(tuple, _trace(fprev, start, goal)) if q in cost and q not in no_end]
                order = way[::-1] + [start]
    elif mode == "away":
        rx, ry = _mid(g, ref)
        order = sorted(ok, key=lambda q: (-near(q), -_far(g, q, (rx, ry)), cost[q], q))
    else:
        deg = math.radians(G.COMPASS[direction])
        ux, uy = math.sin(deg), -math.cos(deg)
        sx, sy = G.center(g, *start)

        def along(q):
            x, y = G.center(g, *q)
            a, off = (x - sx) * ux + (y - sy) * uy, abs((x - sx) * uy - (y - sy) * ux)
            return a, off
        order = sorted((q for q in ok if along(q)[0] >= 2 * along(q)[1] or q == start),
                       key=lambda q: (-(along(q)[0] - along(q)[1]), cost[q], q))
    target = bodies_of(bm, charge) if charge else []

    def wish_for(at):
        def wish(i, q):
            if target:                             # a charge: as many as possible in contact
                return max(1, min(G.distance(g, q, t) for t in target)) * 1000 + reach_of(i)[0].get(q, 0)
            return _far(g, q, G.center(g, *_shift(g, cells[i], cells[lead], at)))
        return wish
    new = None
    for at in order[:60]:
        if tuple(at) == start:
            break
        if len(cells) == 1:
            new = [list(at)]
            break
        new = _place(g, cells, lead, at, gd,
                     lambda i: {q: c for q, c in reach_of(i)[0].items() if q not in no_end}, wish_for(at))
        if new:
            break
    if not new:
        new = [list(c) for c in cells]
    paths = [_trace(reach_of(i)[1], cells[i], new[i]) if list(new[i]) != list(cells[i]) else [] for i in range(len(cells))]
    new_order = [lead] + [i for i in range(len(cells)) if i != lead]
    set_bodies(bm, who, [new[i] for i in new_order], group=bool(info.get("group")))
    return _report(bm, g, who, cells, new, paths, target, lead)


def flee(bm, who, infos, ref_cells, steps) -> dict:
    """A straight run away from `ref_cells`, through anyone: the body furthest away goes first, at
    least `steps` far and on until it's clear of everyone; the others follow. Adds "crossed_groups"
    (names run through) and "edge" (it ran into the map's edge or something impassable)."""
    g = G.grid_of(bm)
    info = infos.get(who) or {}
    gd = info.get("group") or {}
    cells = bodies_of(bm, who)
    ref = [list(c) for c in ref_cells]
    walls = impassable(bm)
    _, no_end = _zones(bm, who, infos, pierce=True)
    near = lambda c: min(ref, key=lambda r: (G.distance(g, c, r), _far(g, c, G.center(g, *r)), r))   # noqa: E731
    lead = max(range(len(cells)), key=lambda i: (G.distance(g, cells[i], near(cells[i])), _far(g, cells[i], G.center(g, *near(cells[i]))), -i))
    c0 = cells[lead]
    (ax, ay), (bx, by) = G.center(g, *near(c0)), G.center(g, *c0)
    dx, dy = bx - ax, by - ay
    n = max(abs(dx), abs(dy)) if not G.is_hex(g) else math.hypot(dx, dy) / math.sqrt(3)
    dx, dy = (dx / n, dy / n) if n else (0, 1)                  # one cell further per step
    edge, best, last, k = False, None, None, 0
    while steps > 0 and k < 200:
        k += 1
        q = G.cell_at(g, bx + dx * k, by + dy * k)
        if not (0 <= q[0] < bm["w"] and 0 <= q[1] < bm["h"]) or tuple(q) in walls:
            edge = True
            break
        last = q
        if k >= steps and tuple(q) not in no_end:
            best = q
            if len(cells) == 1 or (new := _follow(bm, g, cells, lead, q, gd, no_end)):
                break
            best = None
    if best is None:                                            # stopped by the edge: the last cells with room
        for j in range(k, 0, -1):
            q = G.cell_at(g, bx + dx * j, by + dy * j)
            if not (0 <= q[0] < bm["w"] and 0 <= q[1] < bm["h"]) or tuple(q) in walls or tuple(q) in no_end:
                continue
            if len(cells) == 1 or (new := _follow(bm, g, cells, lead, q, gd, no_end)):
                best = q
                break
    if best is None or last is None:
        new = [list(c) for c in cells]
    elif len(cells) == 1:
        new = [list(best)]
    paths = [G.line(g, cells[i], new[i])[1:] if list(new[i]) != list(cells[i]) else [] for i in range(len(cells))]
    walked = {tuple(q) for p in paths for q in p}
    through = [m for m in bm["tokens"] if m != who and walked & {tuple(c) for c in bodies_of(bm, m)}]
    order = [lead] + [i for i in range(len(cells)) if i != lead]
    set_bodies(bm, who, [new[i] for i in order], group=bool(info.get("group")))
    out = _report(bm, g, who, cells, new, paths, [], lead)
    out.update(edge=edge, crossed_groups=[m for m in through if ((infos.get(m) or {}).get("group") or {}).get("gap")])
    return out


def _follow(bm, g, cells, lead, at, gd, no_end):
    r = int(gd.get("spread") or len(cells) + 2)
    free = {(x, y): 0 for x in range(max(0, at[0] - r), min(bm["w"], at[0] + r + 1))
            for y in range(max(0, at[1] - r), min(bm["h"], at[1] + r + 1)) if (x, y) not in no_end}

    def wish(i, q):
        return _far(g, q, G.center(g, *_shift(g, cells[i], cells[lead], at)))
    return _place(g, cells, lead, at, gd, lambda i: free, wish)


def _report(bm, g, who, before, after, paths, target, lead) -> dict:
    walked = {tuple(q) for p in paths for q in p}
    if walked:
        walked |= {tuple(b) for b, p in zip(before, paths) if p}                  # leaving it is crossing it too
    old, now = {tuple(c) for c in before}, {tuple(c) for c in after}
    crossed = [o for o in bm.get("objects") or [] if walked & set(_cells(o))]
    return {"moved": len(paths[lead]), "contact": bool(target) and gap_between(g, after, target) <= 1,
            "crossed": crossed, "before": before, "after": after, "paths": paths,
            "enter": [o for o in crossed if not old & set(_cells(o))],
            "leave": [o for o in crossed if old & set(_cells(o)) and not now & set(_cells(o))]}


# ----------------------------------------------------------------------
# Sight
# ----------------------------------------------------------------------
def sees(bm, a, b, infos) -> bool:
    """Does any body of `a` have a clear line to a body of `b`? Objects that block sight (not the
    ones a looks out of or b stands in) and groups with "blocks_sight" are in the way."""
    g = G.grid_of(bm)
    A, B = bodies_of(bm, a), bodies_of(bm, b)
    people = {tuple(c) for n in bm["tokens"] if n not in (a, b)
              and ((infos.get(n) or {}).get("group") or {}).get("blocks_sight") for c in bodies_of(bm, n)}
    things = [set(_cells(o)) for o in with_fx(bm, "blocks_sight")]
    pairs = sorted(((G.distance(g, p, q), p, q) for p in A for q in B), key=lambda t: t[0])
    for _, p, q in pairs:
        line = [tuple(c) for c in G.line(g, p, q)[1:-1]]
        if not line:
            return True
        walls = [s for s in things if tuple(p) not in s and tuple(q) not in s]
        if not any(c in people or any(c in s for s in walls) for c in line):
            return True
    return False


# ----------------------------------------------------------------------
# The board, for the rules engine
# ----------------------------------------------------------------------
class Board:
    """What an action can read and change on the battle map. Built by the game for one action."""
    avoid_trait = "dangerous"      # the bad ground warned about (the ruleset's "avoid" trait; set by the game)

    @staticmethod
    def say(key, **v) -> str:      # the ruleset's words (wording.py; set by the game)
        import wording
        return wording.say(None, key, **v)

    def __init__(self, bm, infos, reader=None):
        self.bm = copy.deepcopy(bm)
        self.orig = bm
        self.infos = {n: dict(i) for n, i in infos.items()}
        self.reader = reader                       # (ruleset, state) -> {"group", "count"}
        self.choose = None                         # asks an owner which bodies fall (set by the action)
        self.moves = []                            # what moved, for the areas' effects
        self.cap = None                            # {range, trait}: each move that ends can take an objective

    @property
    def changed(self) -> bool:
        return any(self.bm.get(k) != self.orig.get(k) for k in ("tokens", "bodies", "objects"))

    def landed(self, who, r):
        """A move has ended (an action can have several: a march, then a free one): who holds what now?"""
        self.moves.append((who, r))
        if self.cap and r["moved"]:
            capture(self.bm, self.infos, self.cap.get("range", 1), self.cap.get("trait"))

    def sync(self, name, state, enemy=None):
        """The sheet changed during this action (casualties, caused by `enemy`): so do the bodies."""
        if name in self.bm["tokens"] and self.reader and isinstance(state, dict):
            new = self.reader(state)
            old = self.infos.get(name) or {}
            if new.get("count") != old.get("count"):
                self.infos[name] = {**old, **new}
                foe = enemy in self.bm["tokens"] and enemy != name
                reconcile(self.bm, {name: self.infos[name]}, bodies_of(self.bm, enemy) if foe else None,
                          (lambda *a: self.choose(self, *a)) if self.choose else None)

    def has(self, name) -> bool:
        return name in self.bm["tokens"]

    def _on_side(self, n, side) -> bool:
        """Is `n` on `side`: a side key ("red", "red+red_reserve") or one group of it."""
        i = self.infos.get(n) or {}
        return i.get("side") == side or i.get("kind") is not None and i.get("kind") in str(side).split("+")

    def names(self, side=None, trait=None) -> list:
        return [n for n in self.bm["tokens"]
                if (side is None or self._on_side(n, side))
                and (trait is None or str(trait).lower() in (self.infos.get(n) or {}).get("traits", ()))]

    def area(self, name) -> list:
        if name in self.bm["tokens"]:
            return bodies_of(self.bm, name)
        o = next((o for o in self.bm["objects"] if o["name"].lower() == str(name).lower()), None)
        return [list(c) for c in _cells(o)] if o else []

    def distance(self, a, b):
        A, B = self.area(a), self.area(b)
        return gap_between(G.grid_of(self.bm), A, B) if A and B else None

    def sees(self, a, b) -> bool:
        if not self.has(a):
            return False
        if not self.has(b):
            return bool(self.area(b))
        return sees(self.bm, a, b, self.infos)

    def foes(self, a) -> list:
        side = (self.infos.get(a) or {}).get("side")
        return [n for n in self.bm["tokens"] if n != a and (side is None or (self.infos.get(n) or {}).get("side") != side)]

    def nearest(self, a, seen=True) -> list:
        """The closest foes (several when equally close)."""
        d = {n: self.distance(a, n) for n in self.foes(a)}
        for dist in sorted(set(d.values())):
            hit = [n for n in d if d[n] == dist and (not seen or self.sees(a, n))]
            if hit:
                return hit
        return []

    def inside(self, name, trait) -> float:
        """The share (0 to 1) of `name`'s bodies standing in objects with this trait."""
        cells, area = self.area(name), trait_cells(self.bm, trait)
        return sum(tuple(c) in area for c in cells) / len(cells) if cells else 0

    def behind(self, name, seen_from, trait, within=3) -> float:
        """The share of `name`'s bodies that have an object with this trait between them and the
        nearest body of `seen_from`, no further than `within` from them."""
        g, cells, other = G.grid_of(self.bm), self.area(name), self.area(seen_from)
        areas = [set(_cells(o)) for o in with_trait(self.bm, trait)]
        if not cells or not other or not areas:
            return 0
        hit = 0
        for c in cells:
            src = min(other, key=lambda o: (G.distance(g, c, o), o))
            line = [tuple(q) for q in G.line(g, c, src)[1:-1]]
            hit += any(q in a and G.distance(g, c, q) <= within for q in line for a in areas if tuple(c) not in a)
        return hit / len(cells)

    def foes_at(self, name, cap) -> dict:
        """{objective: [foes of `name` who hold it or keep others from holding it]}, by the ruleset's capture rule."""
        if not isinstance(cap, dict):
            return {}
        side = (self.infos.get(name) or {}).get("side")
        there = near_objectives(self.bm, self.infos, cap.get("range", 1), cap.get("trait"))
        return {o: [n for n in who if n != name and self.infos[n].get("side") != side] for o, who in there.items()}

    def stakes(self, name, rng, trait=None, charge=None, distance=99, gone=()) -> tuple[dict, dict]:
        """What being where they are means for the objectives: ({objective they'd take: current holder},
        {objective they'd contest: [the foes there]}). charge: as if they had charged that one first."""
        b = self
        if charge and self.has(name) and self.has(charge):
            b = Board({**self.bm, "tokens": copy.deepcopy(self.bm["tokens"]), "bodies": copy.deepcopy(self.bm.get("bodies") or {})},
                      self.infos, self.reader)
            if not b.go(name, "", distance, charge=charge)["contact"] and b.distance(name, charge) > 1:
                return {}, {}
        side, take, contest = (self.infos.get(name) or {}).get("side"), {}, {}
        owner = {o["name"]: owner_of(o) for o in self.bm["objects"]}
        for obj, who in near_objectives(b.bm, self.infos, rng, trait, gone).items():
            if name in who:
                them = [n for n in who if self.infos[n].get("side") != side]
                if them:
                    contest[obj] = them
                elif owner[obj] != side:
                    take[obj] = owner[obj]
        return take, contest

    def owned(self, side) -> int:
        """Objectives held by that side (objectives are held by a whole side: a group and its allies)."""
        if side is None:
            return 0
        keys = {side} | {i.get("side") for i in self.infos.values() if i.get("kind") in str(side).split("+")}
        return sum(1 for o in [*self.bm["objects"], *(self.bm.get("vips") or [])] if "holdable" in fx(self.bm, o) and owner_of(o) in keys)

    # -- looking ahead (for prompts and the actions panel) ---------------------
    def move_choices(self, name) -> list:
        """Everywhere `name` can head to, as the board is right now."""
        import battlemap as B
        seen = [n for n in self.bm["tokens"] if n != name and self.sees(name, n)]
        foes = set(self.foes(name))
        things = list(dict.fromkeys(o["name"] for o in self.bm["objects"]))
        return [f"toward {n}" for n in seen + things] + [f"away from {n}" for n in seen if n in foes] + list(B.DIRECTIONS)

    def _way(self, name, lead, goal_ok, distance, memo=None):
        """(steps, path) of the body `lead` to the nearest cell goal_ok accepts, or None. memo: a
        dict kept while asking for several ways from the same position."""
        bm, memo = self.bm, {} if memo is None else memo
        if "zones" not in memo:
            memo["zones"] = _zones(bm, name, self.infos)
        no_pass, no_end = memo["zones"]
        if tuple(lead) not in memo:
            memo[tuple(lead)] = _reach(bm, lead, no_pass, fx_cells(bm, "difficult"), avoid_cells(bm), distance)
        cost, prev = memo[tuple(lead)]
        hit = [q for q in cost if goal_ok(q) and (q not in no_end or q == tuple(lead))]
        if not hit:
            return None
        end = min(hit, key=lambda q: (cost[q], q))
        return int(cost[end]), _trace(prev, lead, end)

    def _warn(self, name, lead, path, trait=None) -> str:
        """', crosses South bog (dangerous)' when the group walking this path would go through it."""
        trait = trait or self.avoid_trait
        if not path:
            return ""
        g, cells = G.grid_of(self.bm), self.area(name)
        walked = {tuple(_shift(g, c, lead, q)) for c in cells for q in [lead] + path}
        hit = [o["name"] for o in with_trait(self.bm, trait) if walked & set(_cells(o))]
        return ", " + self.say("crosses", objects=" and ".join(hit), trait=trait.replace("_", " ")) if hit else ""

    def reachable(self, name, distance, kind=None, trait=None, within=None, beyond=None, most=None, held=True, contested=None, cap=None) -> list[str]:
        """What it can get to, nearest first: 'Objective 5 (7 squares, …)'. kind: a kind of object
        (objective…), "foes", "friends", or several, separated by commas; trait: objects with it.
        beyond: only what's further than that; most: at most so many of each kind; held=False: not
        the objects its side holds already; contested: only those where foes stand (True) or don't (False).
        within: how close counts as reaching it; unsaid: a thing that can be held, as close as taking it
        needs (its "Can be held" within), anything else 1."""
        g, out, cells, memo = G.grid_of(self.bm), [], self.area(name), {}
        side = (self.infos.get(name) or {}).get("side")
        kinds = [k.strip() for k in str(kind or "").split(",") if k.strip()]
        things = [(o["kind"], o["name"], [list(c) for c in _cells(o)], owner_of(o),
                   within if within is not None else hold_within(self.bm, o, 1) if "holdable" in fx(self.bm, o) else 1)
                  for o in self.bm["objects"] if (not kinds or is_a(o, kinds)) and (not trait or trait in o["traits"]) and (kinds or trait)]
        foes = set(self.foes(name))
        if contested is not None:
            at = self.foes_at(name, cap)
            things = [t for t in things if bool(at.get(t[1])) == contested]
        things += [("foes" if n in foes else "friends", n, self.area(n), None, 1 if within is None else within) for n in self.bm["tokens"]
                   if n != name and ("foes" if n in foes else "friends") in kinds]
        for what, label, area, owner, reach in things if cells else ():
            if not held and owner and owner == side:
                continue
            near = max(reach, 2) if what in ("foes", "friends") else reach      # (nobody ends on someone)
            lead = min(cells, key=lambda c: min(G.distance(g, c, a) for a in area))
            if min(G.distance(g, lead, a) for a in area) - near > distance:
                continue
            way = self._way(name, lead, lambda q: min(G.distance(g, q, a) for a in area) <= near, distance, memo)
            if way is None or (beyond is not None and way[0] <= beyond):
                continue
            mine = "" if not owner else ", already yours" if owner == side else ", held by the enemy"
            where = "already there" if way[0] == 0 else f"{way[0]} {G.unit(g, way[0])} away"
            out.append((way[0], f"{label} ({where}{mine}{self._warn(name, lead, way[1])})", what))
        seen, kept = {}, []
        for _, text, what in sorted(out):
            seen[what] = seen.get(what, 0) + 1
            if most is None or seen[what] <= most:
                kept.append(text)
        return kept

    def new_targets(self, name, distance, within) -> list[str]:
        """Foes that would be the closest in sight, within reach, after a move of up to `distance`
        (and aren't already): each one is checked by making the move on a copy of the board."""
        bm, g, cells = self.bm, G.grid_of(self.bm), self.area(name)
        foes = {f: self.area(f) for f in self.foes(name)}
        if not cells or not foes or distance <= 0:
            return []
        now = {f for f in self.nearest(name) if self.distance(name, f) <= within}
        mid = _mid(g, cells)
        lead = min(cells, key=lambda c: _far(g, c, mid))
        no_pass, no_end = _zones(bm, name, self.infos)
        cost, prev = _reach(bm, lead, no_pass, fx_cells(bm, "difficult"), avoid_cells(bm), distance)
        found = {}
        for q, c in cost.items():
            if q in no_end:
                continue
            at = [_shift(g, b, lead, q) for b in cells]
            d = {f: gap_between(g, at, a) for f, a in foes.items()}
            for f in sorted(d, key=lambda f: d[f])[:3]:       # (one of the nearest may hide behind another)
                if d[f] <= within and f not in now:
                    found.setdefault(f, []).append((d[f] - min(d.values()), int(c), q))
        out = []
        for f, ways in found.items():
            for _, c, q in sorted(ways)[:6]:
                trial = Board(bm, self.infos)
                r = move(trial.bm, name, self.infos, "cell", [list(q)], distance)
                if r["moved"] and f in trial.nearest(name) and trial.distance(name, f) <= within:
                    bad = [o["name"] for o in r["crossed"] if self.avoid_trait in o["traits"]]
                    out.append((r["moved"], f"{f} (after moving {r['moved']}"
                                + (", " + self.say("crosses", objects=" and ".join(bad), trait=self.avoid_trait.replace("_", " ")) if bad else "") + ")"))
                    break
        return [t for _, t in sorted(out)]

    # -- moving --------------------------------------------------------------
    def go(self, who, how, steps, charge=None) -> dict:
        """how: "toward X", "away from X", a direction, "to 12,9"."""
        import battlemap as B
        if not self.has(who):
            return {"moved": 0, "contact": False, "crossed": [], "enter": [], "leave": [], "text": ""}
        mode, ref, n = ("toward", charge, None) if charge else B.parse_move(how, B.things(self.bm))
        steps = min(steps, n) if n else steps
        cells, label = None, ref
        if mode == "cell":
            cells = [[int(v) - 1 for v in ref.split(",")]]
        elif mode != "dir":
            label = B.find_thing(self.bm, ref)
            if not label or label == who:
                raise B.BattleError(f"There's no {ref} on the battle map.")
            cells = self.area(label)
        r = move(self.bm, who, self.infos, mode, cells, steps, direction=ref if mode == "dir" else "", charge=charge)
        u = f"{r['moved']} {G.unit(G.grid_of(self.bm), r['moved'])}"
        verb = {"toward": f"toward {label}", "away": f"away from {label}", "dir": ref, "cell": f"to {ref}"}[mode]
        r["text"] = f"{who} moves {u} {verb}" if r["moved"] else f"{who} can't move {verb}"
        self.landed(who, r)
        return r

    def flee(self, who, from_name, steps) -> dict:
        cells = self.area(from_name)
        if not self.has(who) or not cells:
            return {"moved": 0, "contact": False, "crossed": [], "crossed_groups": [], "edge": False, "enter": [], "leave": [], "text": ""}
        r = flee(self.bm, who, self.infos, cells, steps)
        u = f"{r['moved']} {G.unit(G.grid_of(self.bm), r['moved'])}"
        r["text"] = f"{who} runs {u} away from {from_name}"
        self.landed(who, r)
        return r


def near_objectives(bm, infos, rng, trait=None, gone=()) -> dict:
    """{objective's name: [those who count for it: within `rng`, with `trait`]}; gone: as if these weren't there."""
    g, out = G.grid_of(bm), {}
    for o in bm.get("objects") or []:
        if "holdable" in fx(bm, o):
            cells = [list(c) for c in _cells(o)]
            out[o["name"]] = [n for n, i in infos.items() if n in bm["tokens"] and n not in gone and i.get("side") is not None
                              and (not trait or str(trait).lower() in i.get("traits", ()))
                              and gap_between(g, bodies_of(bm, n), cells) <= hold_within(bm, o, rng)]
    return out


def capture(bm, infos, rng, trait=None) -> list:
    """Who holds each objective: a side with someone (with `trait`) within `rng` takes it; two
    sides there: nobody's; nobody there: unchanged. A unit takes only one at a time (the closest).
    Returns [(objective, side or None)] changed."""
    g, out = G.grid_of(bm), []
    for v in bm.get("vips") or []:
        v.setdefault("_was", [dict(c) for c in v.get("conditions") or [] if isinstance(c, dict)])
    found = []
    for o in [*(bm.get("objects") or []), *(bm.get("vips") or [])]:
        if "holdable" not in fx(bm, o):
            continue
        cells = [list(c) for c in (bodies_of(bm, o["token"]) if o.get("token") else _cells(o))]
        if not cells:
            continue
        near = {n: gap_between(g, bodies_of(bm, n), cells) for n, i in infos.items()
                if n in bm["tokens"] and i.get("side") is not None and n != o.get("token")
                and (not trait or str(trait).lower() in i.get("traits", ()))}
        near = {n: d for n, d in near.items() if d <= hold_within(bm, o, rng)}
        if near:
            found.append((min(near.values()), o, near))
    took = set()                               # one unit takes one objective at a time: the closest first
    for _, o, near in sorted(found, key=lambda f: f[0]):
        sides = {infos[n].get("side") for n in near}
        owner = next(iter(sides)) if len(sides) == 1 else None
        if owner_of(o) == owner:
            continue
        if owner is not None:
            if all(n in took for n in near):   # they've already taken another one with this move
                continue
            took.update(near)
        set_owner(o, owner, bm.get("hold"))
        out.append((o["name"], owner))
    return out
