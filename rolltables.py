# rolltables.py — rolling things: ranges, dice, choices and tables.
#
# A roll is written as:
#   10-14                 a whole number from 10 to 14
#   2d6+3                 dice
#   angry | sleepy | sad  one of these
#   2 of a | b | c        two different ones (a list)
#   {Goblin names}        a line from the table Tables/Goblin names.md
#   {Goblin names} the {Epithets}, {1d4} teeth left    text with rolls inside { }
#
# Tables are Obsidian notes in LAMATRON/Tables: one entry per line ("- " bullets,
# numbers or plain lines; headings, frontmatter and empty lines are skipped).
# "(3) Snag" makes an entry three times as likely. Entries may use rolls themselves.
#
# Spawn rules: a base sheet's frontmatter "spawn" text, one "what: roll" per line:
#   name: {Goblin names}
#   dexterity: 10-14
#   traits: 1 of Cowardly | Greedy | Loud
#   cliches.Sneaky: 1-3
#   description: {Goblin quirks}
# "name" names the copy, "description" adds a line to its sheet, "appearance" sets
# its look; anything else is a stat (a dotted path into the ruleset's stats). A list
# stat (traits, conditions…) gets the rolled entries added. A stat the ruleset doesn't
# have becomes the copy's own stat.

import random
import re
from pathlib import Path

from dice import roll_dice

MAX_DEPTH = 8
SPECIAL = ("name", "description", "appearance")
_RANGE = re.compile(r"^\s*(-?\d+)\s*-\s*(-?\d+)\s*$")
_DICE = re.compile(r"^\s*\d*\s*d\s*\d+\s*([+-]\s*\d+\s*)*$", re.I)
_N_OF = re.compile(r"^\s*(\d+)\s+of\s+(.+)$", re.I | re.S)
_WEIGHT = re.compile(r"^\((\d+)\)\s*(.+)$")
_BRACES = re.compile(r"\{([^{}]+)\}")


class RollError(ValueError):
    pass


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------
def tables_dir() -> Path:
    from config import vault_root
    return vault_root / "Tables"


def list_tables(root: Path | None = None) -> list[str]:
    root = root or tables_dir()
    if not root.exists():
        return []
    return sorted(str(p.relative_to(root).with_suffix("")).replace("\\", "/")
                  for p in root.rglob("*.md"))


def table_entries(text: str) -> list[tuple[str, int]]:
    """[(entry, weight)] from a note's text."""
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":                     # frontmatter
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), 0)
        lines = lines[end + 1:]
    out = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(("#", ">", "%%", "|")):
            continue
        line = re.sub(r"^([-*+]|\d+[.)])\s+", "", line).strip()
        if not line:
            continue
        m = _WEIGHT.match(line)
        weight = 1
        if m:
            weight, line = max(1, int(m.group(1))), m.group(2).strip()
        out.append((line, weight))
    return out


def load_table(name: str, root: Path | None = None) -> list[tuple[str, int]]:
    root = root or tables_dir()
    want = name.strip().lower().removesuffix(".md")
    for t in list_tables(root):
        if t.lower() == want or t.lower().split("/")[-1] == want:
            entries = table_entries((root / f"{t}.md").read_text(encoding="utf-8"))
            if not entries:
                raise RollError(f"The table {t} is empty.")
            return entries
    known = ", ".join(list_tables(root)) or "none yet"
    raise RollError(f"No table called {name} in Tables (tables: {known}).")


# ----------------------------------------------------------------------
# Rolling
# ----------------------------------------------------------------------
def _split_top(text: str, sep: str = "|") -> list[str]:
    """Split on | outside { }."""
    parts, depth, cur = [], 0, ""
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts]


def _number(text):
    t = str(text).strip()
    if re.fullmatch(r"-?\d+", t):
        return int(t)
    if re.fullmatch(r"-?\d+\.\d+", t):
        return float(t)
    return text


class Roller:
    def __init__(self, rng: random.Random | None = None, root: Path | None = None):
        self.rng = rng or random.Random()
        self.root = root
        self._tables = {}

    def table(self, name):
        key = name.strip().lower()
        if key not in self._tables:
            self._tables[key] = load_table(name, self.root)
        return self._tables[key]

    def pick_weighted(self, entries):
        total = sum(w for _, w in entries)
        r = self.rng.uniform(0, total)
        for e, w in entries:
            r -= w
            if r <= 0:
                return e
        return entries[-1][0]

    def number(self, spec):
        """A range or dice spec → int, else None."""
        m = _RANGE.match(spec)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            return self.rng.randint(min(a, b), max(a, b))
        if _DICE.match(spec):
            state = random.getstate()
            random.seed(self.rng.random())          # dice.py uses the module rng: keep it reproducible
            try:
                return roll_dice(spec)["total"]
            finally:
                random.setstate(state)
        return None

    def text(self, spec: str, depth=0):
        """Roll a text spec: alternatives, then every { } inside it."""
        if depth > MAX_DEPTH:
            raise RollError("Tables refer to each other too deeply (a loop?).")
        spec = str(spec).strip()
        n = self.number(spec)
        if n is not None:
            return n
        alts = _split_top(spec)
        if len(alts) > 1:
            spec = self.rng.choice([a for a in alts if a] or [""])
            n = self.number(spec)
            if n is not None:
                return n

        def inner(m):
            body = m.group(1).strip()
            n2 = self.number(body)
            if n2 is not None:
                return str(n2)
            if "|" in body:
                return str(self.text(body, depth + 1))
            return str(self.text(self.pick_weighted(self.table(body)), depth + 1))

        out = spec
        for _ in range(MAX_DEPTH * 4):                  # expand, innermost first
            new = _BRACES.sub(inner, out)
            if new == out:
                break
            out = new
        return _number(out)

    def value(self, spec):
        """A spec as a value: a list for 'N of …', a number, or text."""
        if isinstance(spec, list):
            return self.text(self.rng.choice(spec)) if spec else ""
        spec = str(spec)
        m = _N_OF.match(spec)
        if m:
            n, rest = int(m.group(1)), m.group(2).strip()
            alts = [a for a in _split_top(rest) if a]
            if len(alts) == 1 and alts[0].startswith("{") and alts[0].endswith("}") and "|" not in alts[0]:
                pool = [e for e, _ in self.table(alts[0][1:-1])]        # "2 of {Quirks}": from the table
            else:
                pool = alts
            pool = list(dict.fromkeys(pool))
            picked = self.rng.sample(pool, min(n, len(pool)))
            return [self.text(p) for p in picked]
        return self.text(spec)


def roll(spec, rng=None, root=None):
    return Roller(rng, root).value(spec)


# ----------------------------------------------------------------------
# Spawn rules
# ----------------------------------------------------------------------
def parse_rules(text: str) -> list[tuple[str, str]]:
    """'what: roll' lines → [(what, roll)]. Raises RollError on a bad line."""
    rules = []
    for i, raw in enumerate(str(text or "").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, spec = line.partition(":")
        if not sep or not key.strip() or not spec.strip():
            raise RollError(f"Line {i}: write it as  what: roll  (e.g. dexterity: 10-14).")
        key = key.strip()
        if key.lower() in SPECIAL:
            key = key.lower()
        if key in (k for k, _ in rules):
            raise RollError(f"Line {i}: {key} is rolled twice.")
        rules.append((key, spec.strip()))
    return rules


def roll_copy(rules, base_state: dict | None, ruleset_fields: dict, rng=None, root=None,
              only: str | None = None) -> dict:
    """One rolled copy: {name, description, appearance, sets: [[path, value]], adds: [[path, [..]]],
    own: [path], items: [[rule, shown]]}. With `only`, just that rule is rolled (see merge()).
    Raises RollError (an unknown table…)."""
    if only is not None:
        rules = [(k, sp) for k, sp in rules if k == only]
        if not rules:
            raise RollError(f"There's no {only} roll any more.")
    roller = Roller(rng, root)
    out = {"name": None, "description": None, "appearance": None, "sets": [], "adds": [], "own": [],
           "items": []}
    base_state = base_state or {}
    for key, spec in rules:
        value = roller.value(spec)
        shown = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
        if key in SPECIAL:
            out[key] = shown
            out["items"].append([key, shown if key == "name" else
                                 f"looks: {shown}" if key == "appearance" else f"“{shown}”"])
            continue
        top = key.split(".")[0]
        current = base_state
        for part in key.split("."):
            current = current.get(part) if isinstance(current, dict) else None
        fdef = ruleset_fields.get(top) if isinstance(ruleset_fields.get(top), dict) else None
        is_list = isinstance(current, list) or top in ("traits", "conditions") or \
            (fdef and fdef.get("type") == "list" and "." not in key)
        if is_list:
            out["adds"].append([key, value if isinstance(value, list) else [value]])
            out["items"].append([key, f"+ {shown}"])
        else:
            out["sets"].append([key, shown if isinstance(value, list) else value])
            out["items"].append([key, f"{key} {shown}"])
            if fdef is None and top not in base_state:
                out["own"].append(top)
    return out


def merge(rolled: dict, part: dict) -> dict:
    """`rolled` with the rules rolled again in `part` (roll_copy(..., only=rule)) swapped in."""
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in rolled.items()}
    keys = {k for k, _ in part.get("items") or []}
    for k in SPECIAL:
        if k in keys:
            out[k] = part.get(k)
    for field in ("sets", "adds"):
        new = {p: v for p, v in part.get(field) or []}
        out[field] = [[p, new.pop(p) if p in new else v] for p, v in rolled.get(field) or [] if p not in keys or p in new]
        out[field] += [[p, v] for p, v in new.items()]
    out["own"] = sorted(set(rolled.get("own") or []) | set(part.get("own") or []))
    new_items = {k: t for k, t in part.get("items") or []}
    out["items"] = [[k, new_items.get(k, t)] for k, t in rolled.get("items") or []]
    out["items"] += [[k, t] for k, t in new_items.items() if k not in {k2 for k2, _ in rolled.get("items") or []}]
    return out


def summary(rolled: dict) -> str:
    """'dexterity 12 · hp 9 · + Cowardly' for previews."""
    bits = [f"{p} {v}" for p, v in rolled["sets"]]
    bits += [f"+ {', '.join(map(str, vs))}" for _, vs in rolled["adds"]]
    if rolled.get("description"):
        bits.append(f"“{rolled['description']}”")
    return " · ".join(bits)
