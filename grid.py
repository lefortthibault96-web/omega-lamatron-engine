# grid.py — square and hex grids: neighbours, distance, directions, lines, layout.
#
# A grid is {"shape": "square" | "hex", "orient": "flat" | "pointy"} (orient: hex only).
# Cells are [x, y] "offset" coordinates on both: columns x and rows y, as on a square grid.
#   flat-top hexes:   odd columns sit half a hex lower  (directions N, NE, SE, S, SW, NW)
#   pointy-top hexes: odd rows sit half a hex to the right (directions NE, E, SE, SW, W, NW)
# Squares: 8 neighbours, a diagonal counts as one step (as before). North is up.

import math

SQUARE = {"shape": "square", "orient": "flat"}
COMPASS = {"north": 0, "north-east": 45, "east": 90, "south-east": 135, "south": 180,
           "south-west": 225, "west": 270, "north-west": 315}
SQUARE_DIRS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")
FLAT_DIRS = ("north", "north-east", "south-east", "south", "south-west", "north-west")
POINTY_DIRS = ("north-east", "east", "south-east", "south-west", "west", "north-west")
_CUBE = ((1, 0, -1), (1, -1, 0), (0, -1, 1), (-1, 0, 1), (-1, 1, 0), (0, 1, -1))
SQ3 = math.sqrt(3)


def grid_of(m) -> dict:
    """The grid of a map dict (its "grid"), square when it has none."""
    g = m.get("grid") if isinstance(m, dict) else None
    g = g if isinstance(g, dict) else {}
    return {"shape": "hex" if g.get("shape") == "hex" else "square",
            "orient": "pointy" if g.get("orient") == "pointy" else "flat"}


def is_hex(g) -> bool:
    return g.get("shape") == "hex"


def unit(g, n=1) -> str:
    word = "hex" if is_hex(g) else "square"
    return word + ("es" if is_hex(g) and n != 1 else "s" if n != 1 else "")


def directions(g) -> tuple:
    if not is_hex(g):
        return SQUARE_DIRS
    return FLAT_DIRS if g["orient"] == "flat" else POINTY_DIRS


# -- hex coordinates ------------------------------------------------------------
def to_cube(g, x, y):
    if g["orient"] == "flat":
        q = x
        r = y - (x - (x & 1)) // 2
    else:
        q = x - (y - (y & 1)) // 2
        r = y
    return q, r, -q - r


def from_cube(g, q, r):
    if g["orient"] == "flat":
        return [q, r + (q - (q & 1)) // 2]
    return [q + (r - (r & 1)) // 2, r]


def neighbors(g, x, y) -> list:
    if not is_hex(g):
        return [[x + dx, y + dy] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy]
    q, r, _ = to_cube(g, x, y)
    return [from_cube(g, q + dq, r + dr) for dq, dr, _ in _CUBE]


def distance(g, a, b) -> int:
    if not is_hex(g):
        return max(abs(a[0] - b[0]), abs(a[1] - b[1]))
    aq, ar, as_ = to_cube(g, a[0], a[1])
    bq, br, bs = to_cube(g, b[0], b[1])
    return max(abs(aq - bq), abs(ar - br), abs(as_ - bs))


# -- layout (cell size 1: a square is 1 wide; a hex has radius 1) ------------------------
def center(g, x, y):
    if not is_hex(g):
        return (x + 0.5, y + 0.5)
    if g["orient"] == "flat":
        return (1.5 * x + 1, SQ3 * (y + 0.5 * (x & 1)) + SQ3 / 2)
    return (SQ3 * (x + 0.5 * (y & 1)) + SQ3 / 2, 1.5 * y + 1)


def angle(g, a, b):
    """Compass angle from a to b (0 = north, 90 = east), None on the same cell."""
    if list(a) == list(b):
        return None
    (ax, ay), (bx, by) = center(g, *a), center(g, *b)
    return math.degrees(math.atan2(bx - ax, -(by - ay))) % 360


def _nearest_name(g, ang) -> str:
    names = directions(g)
    return min(names, key=lambda n: abs((COMPASS[n] - ang + 180) % 360 - 180))


def direction(g, a, b) -> str:
    """The grid's own direction from a to b ('' on the same cell)."""
    ang = angle(g, a, b)
    return "" if ang is None else _nearest_name(g, ang)


def compass(g, a, b) -> str:
    """The nearest of the 8 compass words from a to b, on any grid ('' on the same cell): for
    telling where things are."""
    ang = angle(g, a, b)
    return "" if ang is None else min(SQUARE_DIRS, key=lambda n: abs((COMPASS[n] - ang + 180) % 360 - 180))


def steer(g, start, pos, name):
    """Neighbours of `pos`, best first, for going `name` (a compass word) from `start`: the one
    that keeps the whole way closest to that line (hexes alternate to go straight east)."""
    want = math.radians(COMPASS[name])
    ux, uy = math.sin(want), -math.cos(want)
    sx, sy = center(g, *start)

    def score(q):
        qx, qy = center(g, *q)
        dx, dy = qx - sx, qy - sy
        along = dx * ux + dy * uy
        off = abs(dx * uy - dy * ux)
        return (off - along * 0.01, -along)
    px, py = center(g, *pos)
    ahead = [q for q in neighbors(g, *pos)
             if (center(g, *q)[0] - px) * ux + (center(g, *q)[1] - py) * uy > 0.2]
    return sorted(ahead, key=score)


def step(g, pos, name):
    """The neighbour of `pos` in compass direction `name` (any of the 8 words: on hexes the
    nearest of the six)."""
    want = COMPASS[name]
    return min(neighbors(g, *pos), key=lambda q: abs((angle(g, pos, q) - want + 180) % 360 - 180))


def side_steps(g, pos, name):
    """The two neighbours just either side of direction `name` (to slide along a wall)."""
    want = COMPASS[name]
    ns = sorted(neighbors(g, *pos), key=lambda q: abs((angle(g, pos, q) - want + 180) % 360 - 180))
    return ns[1:3]


def line(g, a, b) -> list:
    """The cells from a to b (both included)."""
    if not is_hex(g):
        x0, y0, x1, y1 = a[0], a[1], b[0], b[1]
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err, x, y = dx + dy, x0, y0
        out = [[x, y]]
        while (x, y) != (x1, y1):
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x += sx
            if e2 <= dx:
                err += dx
                y += sy
            out.append([x, y])
        return out
    n = distance(g, a, b)
    if n == 0:
        return [list(a)]
    aq, ar, as_ = to_cube(g, *a)
    bq, br, bs = to_cube(g, *b)
    out = []
    for i in range(n + 1):
        t = i / n
        fq, fr, fs = aq + (bq - aq) * t + 1e-6, ar + (br - ar) * t + 1e-6, as_ + (bs - as_) * t - 2e-6
        q, r, s = round(fq), round(fr), round(fs)
        dq, dr, ds = abs(q - fq), abs(r - fr), abs(s - fs)
        if dq > dr and dq > ds:
            q = -r - s
        elif dr > ds:
            r = -q - s
        cell = from_cube(g, q, r)
        if not out or out[-1] != cell:
            out.append(cell)
    return out


def by_distance(g, around, w, h) -> list:
    """Every cell of a w×h map, nearest to `around` first."""
    cells = [[x, y] for y in range(h) for x in range(w)]
    return sorted(cells, key=lambda c: (distance(g, around, c), c[1], c[0]))


def pixel_size(g, w, h):
    """(width, height) of a w×h map, in cell units (for drawing)."""
    if not is_hex(g):
        return (w, h)
    if g["orient"] == "flat":
        return (1.5 * w + 0.5, SQ3 * (h + 0.5))
    return (SQ3 * (w + 0.5), 1.5 * h + 0.5)


def cell_at(g, px, py, w=None, h=None):
    """The cell under point (px, py) in cell units."""
    if not is_hex(g):
        return [int(math.floor(px)), int(math.floor(py))]
    # nearest centre among a small neighbourhood (simple and exact for hexes)
    if g["orient"] == "flat":
        x0 = int((px - 1) / 1.5)
        y0 = int((py - SQ3 / 2) / SQ3)
    else:
        x0 = int((px - SQ3 / 2) / SQ3)
        y0 = int((py - 1) / 1.5)
    best = None
    for x in range(x0 - 2, x0 + 3):
        for y in range(y0 - 2, y0 + 3):
            cx, cy = center(g, x, y)
            d = (cx - px) ** 2 + (cy - py) ** 2
            if best is None or d < best[0]:
                best = (d, [x, y])
    return best[1]
