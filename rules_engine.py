# rules_engine.py — evaluates ruleset "spec" trees (JSON) for one action.
#
# The engine is system-agnostic: it knows dice, math, comparisons, reading and
# modifying sheet values, conditions, tables and asking the DM. What a game
# *does* with those lives entirely in the ruleset pack.
#
# Spec vocabulary (v1) — see Rulesets/FORMAT.md for full documentation:
#   constant, param, get, text, dice_roll, math, condition, logic, if,
#   sequence, set_var, var, modify, add_condition, remove_condition,
#   table, ask_dm, outcome, log

import copy
import items as itm
import math as _math
import random
import re

MAX_DEPTH = 64



# Map places and the world as sheets (places.py): the roles "place" (where the actor is),
# "target_place" and "world". The game sets SPACE_SOURCE(role, names) -> state or None when it
# starts; a state is loaded the first time an action reads or changes it.
SPACE_ROLES = ("place", "target_place", "world")
SPACE_SOURCE = lambda role, names: None   # noqa: E731

# The battle map (units.Board) an action sees, made by the game for the one acting; None: no map.
BOARD_SOURCE = lambda actor: None   # noqa: E731
STATE_SOURCE = lambda name: None   # noqa: E731   (a character's stats, by name: "retarget")
# A character's own choice in the middle of an action: (name, text, labels) -> label, or None when
# you are playing this turn (then you're asked).
# Which bodies of a group fall when its owner picks: (board, name, cells, group, n) -> the cells
# kept, or None (not asked: the outermost go).
CASUALTY_PICKS = lambda board, name, cells, group, n: None   # noqa: E731
CHARACTER_PICKS = lambda name, text, labels, prompt=None, board=None: None   # noqa: E731
MOVE_CHOICES = lambda actor: []   # noqa: E731
# The goals a move of theirs could serve: (name, action, the param's "choices") -> goals.Goals
GOAL_CHOICES = lambda actor, action, choices: []   # noqa: E731
# What someone could be ordered to do right now (orders.py): name -> labels
ORDER_CHOICES = lambda name: []   # noqa: E731
BOARD_ASKS = ("distance", "sees", "closest", "inside", "behind", "owned", "standing", "reachable", "new_targets", "targets", "threats", "objectives")
# What someone could do right now with an action: (name, action id) -> "Durg (3 squares north)", or ""
CAN_DO = lambda name, action, on="": ""   # noqa: E731

class RuleError(Exception):
    """Raised when an action cannot be resolved (bad pack, bad input...)."""


class _Stop(RuleError):
    """The "stop" step: the action ends here (what it did so far counts)."""


class _Missing(Exception):
    pass


# ----------------------------------------------------------------------
# Dice
# ----------------------------------------------------------------------
_TERM_RE = re.compile(r"([+-]?)\s*(\d*)\s*[dD]\s*(\d+)|([+-]?)\s*(\d+)")


def roll_formula(formula: str, rng=random) -> dict:
    """Roll 'NdS+K' style formulas (several terms allowed: '2d6+1d4-1')."""
    text = str(formula).replace(" ", "")
    if not text:
        raise RuleError("empty dice formula")
    pos, total, rolls = 0, 0, []
    for m in _TERM_RE.finditer(text):
        if m.start() != pos:
            raise RuleError(f"invalid dice formula: {formula!r}")
        pos = m.end()
        if m.group(3) is not None:  # dice term
            sign = -1 if m.group(1) == "-" else 1
            count = int(m.group(2) or 1)
            sides = int(m.group(3))
            if count > 200 or sides < 1:
                raise RuleError(f"unreasonable dice: {count}d{sides}")
            r = [rng.randint(1, sides) for _ in range(count)]
            rolls.extend(r if sign > 0 else [-x for x in r])
            total += sign * sum(r)
        else:
            sign = -1 if m.group(4) == "-" else 1
            total += sign * int(m.group(5))
    if pos != len(text):
        raise RuleError(f"invalid dice formula: {formula!r}")
    return {"formula": text, "rolls": rolls, "total": total}


# ----------------------------------------------------------------------
# Context
# ----------------------------------------------------------------------
class ActionContext:
    """
    Everything an action can see while it resolves.

    actor_state / target_state are deep copies of the sheets' ruleset state;
    modifications happen on the copies and are returned as `effects`, so
    nothing touches disk unless the whole action resolved successfully.
    """

    def __init__(self, ruleset, action, actor_name, actor_state,
                 target_name=None, target_state=None, args=None,
                 ask=None, rng=random, prior_answers=None, ground=None, fill=None):
        self.ruleset = ruleset
        # Roles ("actor"/"target") whose sheets are filled in as play needs them:
        # a missing stat is asked once and written into the sheet.
        self.fill = set(fill or ())
        # Items lying around in the scene (dropped by disarms): {name: entry}
        self.ground = copy.deepcopy(ground) if isinstance(ground, dict) else {}
        self.action = action
        self.names = {"actor": actor_name, "target": target_name}
        actor_copy = copy.deepcopy(actor_state) if actor_state is not None else None
        if target_state is not None and target_state is actor_state:
            target_copy = actor_copy          # acting on oneself: one shared state
        else:
            target_copy = copy.deepcopy(target_state) if target_state is not None else None
        self.states = {"actor": actor_copy, "target": target_copy}
        self.space_orig = {}    # places / the world as they were when first read (places.py)
        self.args = dict(args or {})
        self.ask_fn = ask
        self.rng = rng
        self.prior_answers = dict(prior_answers or {})
        self.answers = {}       # every DM answer, keyed — reused as defaults on retry

        self.params = {}        # resolved params (lazy)
        self.vars = {}
        self.rolls = []         # [{label, formula, rolls, total}]
        self.dm_inputs = {}     # {label: value}
        self.effects = []       # [{who, name, kind, path/condition, before, after, manual}]
        self.logs = []
        self.tells = []          # [(name, text)]: what happened, in plain words, for that character
        self.mod_notes = []     # "Blarg damage_reduction: Stoneskin +2, Thick-skinned +1"
        self.self_stack = []    # whose modifiers are being evaluated ("self" in paths)
        self.deriving = []      # calculated stats being worked out (to catch loops)
        self.modding = set()    # stats whose modifiers are being added up (a modifier reading its own stat sees the base)
        self.apply_mods = True  # False: read stats without their modifiers (to show "without modifiers")
        self.outcome = None
        self._board = ...         # the battle map, loaded the first time it's needed (units.Board)
        self.retargeted = False
        self.side = None          # a group of the ruleset, for formulas about a whole side (phases)

    @property
    def board(self):
        """The battle map as this action sees it, with the bodies its sheets say (casualties)."""
        if self._board is ...:
            self._board = BOARD_SOURCE(self.names["actor"])
            if self._board is not None and self.ask_fn is not None:      # a real action, not a look ahead
                self._board.choose = CASUALTY_PICKS
        if self._board is not None:
            for role, other in (("target", "actor"), ("actor", "target")):
                if self.states.get(role) is not None and self.names.get(role):
                    self._board.sync(self.names[role], self.states[role], self.names.get(other))
        return self._board

    def who(self, role):
        """A role (actor, target, self) or a name → the name."""
        if role == "self" and self.self_stack:
            role = self.self_stack[-1]
        return self.names.get(role) or role

    # -- DM questions --------------------------------------------------
    def ask(self, key, prompt, kind="number", default=None, choices=None):
        if key in self.prior_answers and default is None:
            default = self.prior_answers[key]
        if self.ask_fn is None:
            if default is not None:
                return coerce(default, kind)
            raise RuleError(f"needs DM input ({prompt}) but no DM is available")
        value = coerce(self.ask_fn(prompt, kind, default, choices), kind)
        self.answers[key] = value
        return value

    # -- params ----------------------------------------------------------
    def param(self, name):
        if name in self.params:
            return self.params[name]
        pdef = self.action.params.get(name)
        if pdef is None:
            raise _Missing(name)
        kind = pdef.get("type", "text")
        label = pdef.get("label", name)
        from_sheet = False
        choices = self.choices_for(name)

        if pdef.get("source", "llm") == "llm" and self.args.get(name) not in (None, ""):
            value = self.args[name]
            if choices and value in getattr(choices, "round", {}).values():
                choices = None                 # the same goal, going round bad ground
            elif choices and not _is_move(self, pdef.get("choices"), value):
                value = match_choice(value, choices)
            elif choices:
                choices = None
            if value is None or (choices and value not in choices):
                value = self.ask(name, f"{self.names['actor']} picked {self.args[name]!r} for "
                                       f"{label}, which isn't valid. Choose", "choice",
                                 None, choices)
        elif pdef.get("source") == "sheet":
            # Read it from the sheet; ask the GM only if it isn't there (e.g. an NPC)
            from_sheet = True
            try:
                value = self.resolve_path(pdef.get("path", ""))
            except (_Missing, RuleError):
                value = None
            if value in (None, "") or isinstance(value, (dict, list)):
                from_sheet = False
                prompt = pdef.get("prompt") or f"{label} for {{actor}}? (not on the sheet)"
                value = self.ask(name, self.render(prompt), "choice" if choices else kind,
                                 pdef.get("default"), choices)
        else:
            prompt = pdef.get("prompt") or f"{label} for {self.action.name}"
            prompt = self.render(prompt)
            value = self.ask(name, prompt, "choice" if choices else kind,
                             pdef.get("default"), choices)

        value = coerce(value, kind) if kind != "choice" else value
        self.params[name] = value
        if pdef.get("source") == "dm" or (pdef.get("source") == "sheet" and not from_sheet):
            self.dm_inputs[label] = value
        return value

    def choices_for(self, pname):
        pdef = self.action.params.get(pname, {})
        spec = pdef.get("choices")
        if not spec:
            return None
        if isinstance(spec, list):
            return list(spec)
        if isinstance(spec, dict) and spec.get("moves"):      # everywhere the actor can head to
            return MOVE_CHOICES(self.names["actor"]) or None
        if isinstance(spec, dict) and spec.get("goals"):      # what they could be up to with a move (goals.py)
            return GOAL_CHOICES(self.names["actor"], self.action, spec) or MOVE_CHOICES(self.names["actor"]) or None
        if isinstance(spec, dict) and spec.get("orders_for"):  # one of the target's own actions (orders.py)
            who = self.names.get(str(spec["orders_for"]))
            return (ORDER_CHOICES(who) or None) if who else None
        if isinstance(spec, dict) and "keys_of" in spec:
            try:
                obj = self.resolve_path(spec["keys_of"])
            except _Missing:
                return []
            return list(obj.keys()) if isinstance(obj, dict) else []
        if isinstance(spec, dict) and "list_at" in spec:
            try:
                obj = self.resolve_path(spec["list_at"])
            except _Missing:
                return []
            return list(obj) if isinstance(obj, list) else []
        return None

    # -- paths -------------------------------------------------------------
    def render(self, template):
        """Replace {name} / {path.to.value} placeholders."""
        if not isinstance(template, str) or "{" not in template:
            return template

        def repl(m):
            key = m.group(1).strip()
            return str(self.lookup_name(key))

        out = re.sub(r"\{([^{}]+)\}", repl, template)
        if "{{" in template:                  # "{{who}.name}": the inner one first, then the outer
            out = re.sub(r"\{([^{}]+)\}", repl, out)
        return out

    def lookup_name(self, key):
        if key in ("actor.name", "actor"):
            return self.names["actor"]
        if key in ("target.name", "target"):
            return self.names["target"] or "the target"
        if key in ("self.name", "self") and self.self_stack:
            return self.names[self.self_stack[-1]]
        if key == "outcome":
            return self.outcome or ""
        if key in self.vars:                  # remembered values / formula inputs come first
            return self.vars[key]
        if key in self.action.params or key in self.args:
            return self.param(key)
        return self.resolve_path(key)

    def resolve_path(self, path):
        """Read a value. A number stat read from a sheet (actor.str, target.hp…) includes the
        modifiers of the same name from conditions, traits and equipped items, unless the
        ruleset adds those up itself (see Ruleset.auto_mod)."""
        value = self._resolve_path_raw(path)
        if not self.apply_mods:
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return value
        parts = [p for p in str(self.render(path)).split(".") if p != ""]
        if len(parts) != 2:
            return value
        role, field = parts
        if role == "self":
            if not self.self_stack:
                return value
            role = self.self_stack[-1]
        if role not in ("actor", "target") or self.states.get(role) is None:
            return value
        fdef = _ci_get(self.ruleset.sheet_fields, field)
        if not isinstance(fdef, dict) or fdef.get("type") != "number":
            return value
        if hasattr(self.ruleset, "auto_mod") and not self.ruleset.auto_mod(field, True):
            return value
        key = (role, field.lower())
        if key in self.modding:            # a modifier that reads its own stat sees the base value
            return value
        self.modding.add(key)
        try:
            parts_ = modifier_parts(self, role, field, with_percent=True)
        finally:
            self.modding.discard(key)
        if not parts_:
            return value
        note = f"{self.names.get(role) or role} {field} {value:g}: " + parts_text(parts_)
        if note not in self.mod_notes:
            self.mod_notes.append(note)
        return apply_parts(value, parts_)

    def _resolve_path_raw(self, path):
        path = self.render(path)
        parts = [p for p in str(path).split(".") if p != ""]
        if not parts:
            raise _Missing(path)
        root, rest = parts[0], parts[1:]
        if root == "self":                     # the bearer of a condition/trait
            if not self.self_stack:
                raise _Missing(path)
            root = self.self_stack[-1]
        if root in ("actor", "target"):
            if rest == ["name"]:
                return self.names[root]
            obj = self.states[root]
            if obj is None:
                raise _Missing(path)
            fdef = self.derived_def(rest[0]) if rest else None
            if fdef is not None:               # a calculated stat: work it out now
                obj, rest = self.derive(root, rest[0], fdef), rest[1:]
                for part in rest:
                    obj = _get_key(obj, part)
                return obj
            if root in self.fill and rest:
                return self._get_or_fill(root, obj, rest)
        elif root == "params":
            if not rest:
                raise _Missing(path)
            obj, rest = self.param(rest[0]), rest[1:]
        elif root == "vars":
            obj = self.vars
        elif root == "ground":
            obj = self.ground
        elif root == "rules":                  # a house rule (the ruleset's "house_rules")
            hr = (self.ruleset.data.get("house_rules") or {}).get(rest[0]) if len(rest) == 1 else None
            if not isinstance(hr, dict):
                raise _Missing(path)
            return house_rule(hr)
        elif root in SPACE_ROLES:              # a map place, the world (places.py)
            obj = self.space(root)
            if obj is None:
                raise _Missing(path)
            if rest == ["name"]:
                return self.names.get(root) or root
        else:
            raise _Missing(path)
        for part in rest:
            obj = _get_key(obj, part)
        return obj

    def _get_or_fill(self, root, state, rest):
        """Read a stat; if a filled-in-during-play sheet doesn't have it yet, ask once and keep it."""
        try:
            v = state
            for part in rest:
                v = _get_key(v, part)
            if v is not None and v != "":
                return v
        except _Missing:
            pass
        field = rest[0]
        fdef = _ci_get(self.ruleset.sheet_fields, field)
        if not isinstance(fdef, dict):
            raise _Missing(".".join(rest))           # not a sheet stat (items, vars…)
        ftype = fdef.get("type", "text")
        default = copy.deepcopy(fdef.get("default"))
        if ftype in ("map", "list") or len(rest) > 1:
            # Structure (limbs, cliches, lists): start from the defaults silently.
            if field not in state or not isinstance(state.get(field), (dict, list)):
                state[field] = default if default is not None else ({} if ftype == "map" else [])
            v = state
            for part in rest:
                v = _get_key(v, part)            # still missing → normal handling
            return v
        name = self.names.get(root) or root
        kind = "number" if ftype == "number" else "bool" if ftype == "bool" else "text"
        value = self.ask(f"fill:{root}:{field}", f"{name}'s {field}?", kind, default)
        state[field] = value
        self.effects.append({"kind": "note", "manual": False,
                             "text": f"📝 {name}'s sheet: {field} = {value}"})
        return value

    # -- calculated stats ----------------------------------------------
    def derived_def(self, field):
        fdef = _ci_get(self.ruleset.sheet_fields, field)
        return fdef if isinstance(fdef, dict) and fdef.get("type") == "derived" else None

    def derive(self, role, field, fdef):
        """Value of a calculated stat (sheet.fields.<x>.type = "derived") for actor/target."""
        key = (role, field.lower())
        if key in self.deriving:
            raise RuleError(f"{field} is calculated from itself")
        self.deriving.append(key)
        self.self_stack.append(role)
        try:
            return evaluate(fdef.get("body"), self)
        finally:
            self.self_stack.pop()
            self.deriving.pop()

    # -- state changes -------------------------------------------------
    def state_of(self, who):
        if who in SPACE_ROLES:
            return self.space(who)
        if who not in ("actor", "target"):
            raise RuleError(f"modify target must be 'actor', 'target', 'place', 'target_place' or 'world', not {who!r}")
        return self.states[who]

    def space(self, role):
        """A map place / the world, loaded the first time it's needed (None: there's none)."""
        if role not in self.states:
            st = SPACE_SOURCE(role, dict(self.names))
            self.states[role] = copy.deepcopy(st) if isinstance(st, dict) else None
            self.space_orig[role] = copy.deepcopy(self.states[role])
            if isinstance(st, dict):
                self.names[role] = st.get("_name") or role
        return self.states[role]


def house_rule(hr):
    """The choice in force: its value, else the first of its choices."""
    v = hr.get("value")
    return v if v is not None else next(iter(hr.get("choices") or {}), None)


def _ci_get(d, key, default=None):
    """Case-insensitive dict lookup (names typed by people vary in case)."""
    if not isinstance(d, dict):
        return default
    if key in d:
        return d[key]
    low = str(key).lower()
    for k, v in d.items():
        if str(k).lower() == low:
            return v
    return default


def _get_key(obj, part):
    if isinstance(obj, dict):
        if part in obj:
            return obj[part]
        low = part.lower()
        for k in obj:
            if str(k).lower() == low:
                return obj[k]
        raise _Missing(part)
    if isinstance(obj, list):
        try:
            return obj[int(part)]
        except (ValueError, IndexError):
            raise _Missing(part)
    raise _Missing(part)


def _set_path(state, parts, value):
    obj = state
    for part in parts[:-1]:
        nxt = None
        if isinstance(obj, dict):
            for k in obj:
                if str(k).lower() == part.lower():
                    nxt = obj[k]
                    break
        if not isinstance(nxt, dict):
            raise _Missing(part)
        obj = nxt
    last = parts[-1]
    for k in list(obj.keys()):
        if str(k).lower() == last.lower():
            obj[k] = value
            return
    obj[last] = value


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def coerce(value, kind):
    if kind in ("number", "int", "float"):
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float)):
            return value
        try:
            f = float(str(value).strip())
        except ValueError:
            raise RuleError(f"expected a number, got {value!r}")
        return int(f) if f.is_integer() else f
    if kind == "bool":
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("y", "yes", "true", "1", "oui")
    return value


def _is_move(ctx, spec, value) -> bool:
    """A move you gave yourself instead of one of the options: a square picked on the map, or with
    goals also "toward X", "away from X" or a direction."""
    if not isinstance(spec, dict) or not (spec.get("moves") or spec.get("goals")):
        return False
    v = str(value).strip()
    if re.fullmatch(r"to \d+\s*,\s*\d+", v):
        return True
    if not spec.get("goals"):
        return False
    import goals                  # (a goal that isn't offered any more, e.g. an order given a moment ago, still stands)
    return v in MOVE_CHOICES(ctx.names["actor"]) or (ctx.board is not None and goals.find(ctx.ruleset, ctx.board, v) is not None)


def match_choice(value, choices):
    """Case-insensitive / prefix / fuzzy match of an LLM answer to valid choices."""
    if value in choices:
        return value
    v = str(value).strip().lower()
    for c in choices:
        if str(c).lower() == v:
            return c
    starts = [c for c in choices if str(c).lower().startswith(v) or v.startswith(str(c).lower())]
    if len(starts) == 1:
        return starts[0]
    contains = [c for c in choices if v in str(c).lower() or str(c).lower() in v]
    if len(contains) == 1:
        return contains[0]
    import difflib
    close = difflib.get_close_matches(v, [str(c).lower() for c in choices], n=1, cutoff=0.75)
    if close:
        for c in choices:
            if str(c).lower() == close[0]:
                return c
    return None


_CMP = {
    ">=": lambda a, b: a >= b, "gte": lambda a, b: a >= b,
    ">": lambda a, b: a > b, "gt": lambda a, b: a > b,
    "<=": lambda a, b: a <= b, "lte": lambda a, b: a <= b,
    "<": lambda a, b: a < b, "lt": lambda a, b: a < b,
    "==": lambda a, b: a == b, "eq": lambda a, b: a == b,
    "!=": lambda a, b: a != b, "neq": lambda a, b: a != b,
}


def _num(v):
    return coerce(v, "number")


# ----------------------------------------------------------------------
# Evaluator
# ----------------------------------------------------------------------
def is_percent(mod_spec) -> bool:
    """A percentage modifier: {"percent": 20} (or a calculation in place of 20)."""
    return isinstance(mod_spec, dict) and "percent" in mod_spec and "type" not in mod_spec


def modifier_parts(ctx, who, key, depth=0, with_percent=False):
    """[(label, value)] for every modifier called `key` on who's conditions, traits and equipped items.
    with_percent=True → [(label, value, is_percent)], percentages included."""
    state = ctx.states.get(who) if who in ("actor", "target") else None
    if not isinstance(state, dict) or not key:
        return []
    found = []
    for list_key, catalog in (("conditions", ctx.ruleset.conditions),
                              ("traits", getattr(ctx.ruleset, "traits", {}) or {})):
        for name in state.get(list_key) or []:
            entry = _ci_get(catalog, name)
            mods = entry.get("modifiers") if isinstance(entry, dict) else None
            if isinstance(mods, dict):
                mod_spec = _ci_get(mods, key, None)
                if mod_spec is not None:
                    found.append((name, mod_spec))
    for ikey, ientry in itm.equipped_all(ctx.ruleset, state):
        d = itm.definition(ctx.ruleset, ientry)
        for label, mods in itm.modifiers(d, ientry):
            mod_spec = _ci_get(mods, key, None)
            if mod_spec is not None:
                found.append((label, mod_spec))
    out = []
    for label, mod_spec in found:
        pct = is_percent(mod_spec)
        if pct and not with_percent:
            continue                       # bonus() adds up flat amounts only
        ctx.self_stack.append(who)
        try:
            v = _num(evaluate(mod_spec["percent"] if pct else mod_spec, ctx, depth + 1))
        finally:
            ctx.self_stack.pop()
        out.append((label, v, pct) if with_percent else (label, v))
    return out


def apply_parts(value, parts):
    """value + flat modifiers, then × (1 + percentages); whole numbers stay whole (rounded)."""
    flat = sum(v for _, v, p in parts if not p)
    pct = sum(v for _, v, p in parts if p)
    total = value + flat
    if pct:
        total = total * (1 + pct / 100)
        if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
            total = int(total + 0.5) if total >= 0 else -int(-total + 0.5)
    return int(total) if isinstance(total, float) and total.is_integer() else total


def parts_text(parts):
    return ", ".join(f"{n} {v:+g}%" if p else f"{n} {v:+g}" for n, v, p in parts)


def evaluate(spec, ctx: ActionContext, depth=0):
    if depth > MAX_DEPTH:
        raise RuleError("spec too deeply nested")
    if spec is None or isinstance(spec, (int, float, bool)):
        return spec
    if isinstance(spec, str):
        return ctx.render(spec)
    if isinstance(spec, list):
        out = None
        for s in spec:
            out = evaluate(s, ctx, depth + 1)
        return out
    if not isinstance(spec, dict):
        raise RuleError(f"invalid spec: {spec!r}")

    ev = lambda s: evaluate(s, ctx, depth + 1)  # noqa: E731
    t = spec.get("type")

    if t == "constant":
        return spec.get("value")

    if t == "text":
        return ctx.render(spec.get("template", ""))

    if t == "param":
        return ctx.param(spec["name"])

    if t == "get":
        path = ctx.render(spec["path"])
        try:
            return ctx.resolve_path(path)
        except _Missing:
            if "default" in spec:
                return ev(spec["default"])
            who = path.split(".")[0]
            name = ctx.names.get(who) or who
            field = ".".join(path.split(".")[1:]) or path
            return ctx.ask(f"get:{path}", f"{field} of {name}?",
                           spec.get("kind", "number"), None)

    if t == "var":
        name = spec["name"]
        if name not in ctx.vars:
            raise RuleError(f"variable {name!r} used before being set")
        return ctx.vars[name]

    if t == "set_var":
        name = spec["name"]
        value = ev(spec.get("value"))
        # A modifier named like this value (e.g. "total_damage": 2) is added now, for the one acting.
        if (ctx.apply_mods and isinstance(value, (int, float)) and not isinstance(value, bool)
                and ctx.states.get("actor") is not None and hasattr(ctx.ruleset, "auto_mod")
                and ctx.ruleset.auto_mod(name, False) and ("actor", "=" + name.lower()) not in ctx.modding):
            ctx.modding.add(("actor", "=" + name.lower()))
            try:
                parts = modifier_parts(ctx, "actor", name, depth, with_percent=True)
            finally:
                ctx.modding.discard(("actor", "=" + name.lower()))
            if parts:
                note = f"{ctx.names.get('actor') or 'actor'} {name} {value:g}: " + parts_text(parts)
                if note not in ctx.mod_notes:
                    ctx.mod_notes.append(note)
                value = apply_parts(value, parts)
        ctx.vars[name] = value
        return value

    if t == "dice_roll":
        if "formula" in spec:
            formula = str(ev(spec["formula"]))
        else:
            count = int(_num(ev(spec.get("count", 1))))
            sides = int(_num(ev(spec.get("sides", 6))))
            mod = int(_num(ev(spec.get("modifier", 0))))
            formula = f"{count}d{sides}" + (f"{mod:+d}" if mod else "")
            if count <= 0:
                formula = f"{mod}" if mod else "0"
        res = roll_formula(formula, ctx.rng)
        label = ctx.render(spec.get("label", "roll"))
        ctx.rolls.append({"label": label, **res})
        return res["total"]

    if t == "dice_pool":
        return _dice_pool(spec, ctx, ev)

    if t == "repeat":
        # The steps again and again: at least once, until the condition holds (or `max` times).
        most = int(_num(ev(spec.get("max", 20))))
        if not 1 <= most <= 200:
            raise RuleError("repeat: max must be 1 to 200")
        out = None
        for _ in range(most):
            for s in spec.get("steps") or []:
                out = ev(s)
            if spec.get("until") is not None and ev(spec["until"]):
                break
        return out

    if t == "board":
        return _ask_board(spec, ctx, ev)

    if t == "ask_character":
        name = ctx.who(str(ev(spec.get("who", "actor"))))
        mover = ctx.who(str(ev(spec["for"]))) if spec.get("for") else name      # (an officer deciding for a unit)
        ch, spec_text = spec.get("choices") or [], ""
        moves = isinstance(ch, dict) and bool(ch.get("moves"))     # everywhere they can go, + "also"
        if isinstance(ch, dict) and ch.get("goals"):           # what they could be up to from here, + "also"
            import goals
            moves, found = True, goals.Goals()
            if ctx.board is not None:
                spec_ch = {k: (v if k == "goals" else ev(v)) for k, v in ch.items() if k != "also"}
                found = goals.options(ctx.ruleset, ctx.action, spec_ch, ctx.board, mover, lambda n: _state_by_name(ctx, n))
                ctx.board.facts = getattr(found, "facts", {})
            labels = [str(ctx.render(c)) for c in ch.get("also") or []] + list(found)
        elif isinstance(ch, dict) and ch.get("targets") is not None:       # whom to shoot, among those in sight and in range
            far, found = _num(ev(ch["targets"])), []
            if ctx.board is not None:
                found = sorted((ctx.board.distance(mover, n), n) for n in ctx.board.foes(mover)
                               if ctx.board.distance(mover, n) <= far and ctx.board.sees(mover, n))
            labels, like = [n for _, n in found], str(ev(ch["prefer"]) or "") if ch.get("prefer") is not None else ""
            if len(labels) < 2 or like in labels:          # nothing to ask
                return like if like in labels else "".join(labels)
            def about(n):                      # "info": what's said of each (a formula; target: that one)
                was = ctx.names["target"], ctx.states["target"]
                ctx.names["target"], ctx.states["target"] = n, copy.deepcopy(_state_by_name(ctx, n))
                try:
                    said = str(ev(ch["info"]) or "").strip() if ch.get("info") is not None else ""
                finally:
                    ctx.names["target"], ctx.states["target"] = was
                return f"; {said}" if said else ""
            spec_text = "\n".join(f"- {n}: {d} squares away{about(n)}" for d, n in found)
        elif moves:
            labels = [str(ctx.render(c)) for c in ch.get("also") or []] \
                + (ctx.board.move_choices(mover) if ctx.board is not None else [])
        else:
            labels = [str(ctx.render(c)) for c in ch]
        if not labels:
            raise RuleError("ask_character needs choices")
        text = ctx.render(spec.get("text", "")) + (f"\n{spec_text}" if spec_text else "")
        if ctx.ask_fn is None:                    # only looking (no one to ask): the first choice
            return labels[0]
        pick = CHARACTER_PICKS(name, text, labels, spec.get("prompt"), ctx.board if moves else None)
        if pick not in labels and not (moves and re.fullmatch(r"to \d+\s*,\s*\d+", str(pick or ""))):
            pick = ctx.ask(f"choice:{name}:{spec.get('text', '')}", f"{name}: {text}", "choice", None, labels)
        ctx.logs.append(f"{name} chooses: {pick}")
        return pick

    if t == "can":
        return CAN_DO(ctx.who(str(ev(spec.get("who", "actor")))), str(spec.get("action") or ""),
                      ctx.who(str(ev(spec["on"]))) if spec.get("on") is not None else "")

    if t == "retarget":
        # Aim at someone else, e.g. whoever is closest after a move. "" when nobody fits.
        names = ctx.board.nearest(ctx.names["actor"]) if ctx.board is not None else []
        like = str(ev(spec["prefer"]) or "") if spec.get("prefer") is not None else ""
        if like and like not in names and spec.get("any") is not None and ev(spec["any"]) and ctx.board is not None:
            me, far = ctx.names["actor"], None if spec.get("range") is None else _num(ev(spec["range"]))      # not only the closest
            if like in ctx.board.foes(me) and ctx.board.sees(me, like) and (far is None or ctx.board.distance(me, like) <= far):
                names = [like]
        name = like if like in names else names[0] if names else ""      # (several equally close: the one they went for)
        if name and name != ctx.names["target"]:
            if any(e.get("who") == "target" for e in ctx.effects):
                raise RuleError("retarget: the first target was already changed by this action")
            ctx.names["target"], ctx.states["target"] = name, copy.deepcopy(STATE_SOURCE(name))
            ctx.retargeted = True
        return name

    if t in ("walk", "flee"):
        return _move_on_board(t, spec, ctx, ev)

    if t == "tell":
        ctx.tells.append((ctx.who(str(ev(spec.get("who", "actor")))), ctx.render(str(ev(spec.get("text", "")) or ""))))
        return None

    if t == "stop":
        if spec.get("label"):
            ctx.outcome = ctx.render(spec["label"])
        raise _Stop()

    if t == "activate":
        # Someone else takes the next turn (an order given): phases.py reads the effect.
        name = ctx.who(str(ev(spec.get("target", "target"))))
        ctx.effects.append({"kind": "activate", "who": spec.get("target", "target"), "name": name, "manual": False,
                            "order": ev(spec["order"]) if spec.get("order") is not None else None,
                            "text": f"{name} acts next"})
        return name

    if t == "math":
        op = spec.get("op", "add")
        args = [_num(ev(a)) for a in spec.get("args", [])]
        if not args:
            raise RuleError("math needs args")
        if op == "add":
            return sum(args)
        if op == "sub":
            return args[0] - sum(args[1:])
        if op == "mul":
            out = 1
            for a in args:
                out *= a
            return out
        if op == "div":
            return args[0] / args[1]
        if op == "floor_div":
            return _math.floor(args[0] / args[1])
        if op == "mod":
            return args[0] % args[1]
        if op == "min":
            return min(args)
        if op == "max":
            return max(args)
        if op == "abs":
            return abs(args[0])
        raise RuleError(f"unknown math op {op!r}")

    if t == "condition":
        op = spec.get("op", ">=")
        if op not in _CMP:
            raise RuleError(f"unknown comparison {op!r}")
        a, b = ev(spec.get("left")), ev(spec.get("right"))
        try:
            a, b = _num(a), _num(b)
        except RuleError:
            pass  # compare as-is (strings)
        return _CMP[op](a, b)

    if t == "logic":
        op = spec.get("op", "and")
        args = spec.get("args", [])
        if op == "not":
            return not ev(args[0])
        if op == "and":
            return all(ev(a) for a in args)
        if op == "or":
            return any(ev(a) for a in args)
        raise RuleError(f"unknown logic op {op!r}")

    if t == "if":
        return ev(spec.get("then")) if ev(spec.get("condition")) else ev(spec.get("else"))

    if t == "sequence":
        out = None
        for s in spec.get("steps", []):
            out = ev(s)
        return out

    if t == "ask_dm":
        key = spec.get("key") or spec.get("prompt", "value")
        prompt = ctx.render(spec.get("prompt", "Value?"))
        value = ctx.ask(key, prompt, spec.get("kind", "number"), spec.get("default"),
                        spec.get("choices"))
        ctx.dm_inputs[ctx.render(spec.get("label", prompt.rstrip("?")))] = value
        return value

    if t == "table":
        table = ctx.ruleset.tables.get(spec.get("table"))
        if table is None:
            raise RuleError(f"unknown table {spec.get('table')!r}")
        key = str(ev(spec.get("key")))
        rows = table.get("rows", {})
        row = rows.get(key)
        if row is None:
            for k, r in rows.items():
                if k.lower() == key.lower():
                    row = r
                    break
        if row is None:
            if "default" in spec:
                return ev(spec["default"])
            raise RuleError(f"table {spec.get('table')}: no row {key!r}")
        col = spec.get("column")
        return row.get(col) if col else row

    if t == "modify":
        who = ctx.render(spec.get("target", "actor"))
        op = spec.get("op", "add")
        state = ctx.state_of(who)
        name = ctx.names.get(who) or who
        if state is None:
            # No sheet (an NPC the GM runs): report it, don't ask about sheet paths.
            value = ev(spec.get("value", 0))
            label = spec.get("manual_label")
            ctx.effects.append({"who": who, "name": name, "kind": "modify",
                                "path": re.sub(r"\{[^{}]+\}", "…", spec.get("path", "")),
                                "label": ctx.render(label) if label else None,
                                "op": op, "value": value, "manual": True})
            return None
        path = ctx.render(spec.get("path", ""))
        value = ev(spec.get("value", 0))
        parts = path.split(".")
        try:
            before = ctx.resolve_path(f"{who}.{path}")
        except _Missing:
            before = None
        if op == "set":
            after = value
        else:
            base = _num(before) if before is not None else 0
            delta = _num(value)
            after = base + delta if op == "add" else base - delta if op == "sub" else None
            if after is None:
                raise RuleError(f"unknown modify op {op!r}")
            if "min" in spec:
                after = max(_num(ev(spec["min"])), after)
            if "max" in spec:
                after = min(_num(ev(spec["max"])), after)
        try:
            _set_path(state, parts, after)
        except _Missing:
            raise RuleError(f"{name} has no {path!r} on their sheet")
        if before == after:
            return after                    # unchanged: nothing to report
        ctx.effects.append({"who": who, "name": name, "kind": "modify", "path": path,
                            "op": op, "before": before, "after": after, "manual": False})
        return after

    if t in ("add_condition", "remove_condition"):
        who = ctx.render(spec.get("target", "actor"))
        cond = str(ev(spec.get("condition")))
        state = ctx.state_of(who)
        name = ctx.names.get(who) or who
        if state is None:
            ctx.effects.append({"who": who, "name": name, "kind": t, "condition": cond,
                                "manual": True})
            return None
        conds = state.setdefault("traits" if who in SPACE_ROLES else "conditions", [])
        if t == "add_condition" and cond not in conds:
            conds.append(cond)
        elif t == "remove_condition" and cond in conds:
            conds.remove(cond)
        else:
            return cond                     # nothing changed: nothing to report
        ctx.effects.append({"who": who, "name": name, "kind": t, "condition": cond,
                            "manual": False})
        return cond

    if t == "outcome":
        ctx.outcome = ctx.render(spec.get("label", ""))
        if spec.get("text"):
            ctx.logs.append(ctx.render(spec["text"]))
        return ctx.outcome

    if t == "formula":
        # A shared calculation from the ruleset's "formulas": its inputs become
        # variables in a fresh scope while the body runs.
        name = spec.get("name")
        fdef = (getattr(ctx.ruleset, "formulas", {}) or {}).get(name)
        if not isinstance(fdef, dict):
            raise RuleError(f"unknown formula {name!r}")
        args = {k: ev(v) for k, v in (spec.get("args") or {}).items()}
        missing = [i for i in fdef.get("inputs", []) or [] if i not in args]
        if missing:
            raise RuleError(f"formula {name} needs {', '.join(missing)}")
        saved = ctx.vars
        ctx.vars = dict(args)
        try:
            return evaluate(fdef.get("body"), ctx, depth + 1)
        finally:
            ctx.vars = saved

    if t == "modifier_total":
        # Sum every modifier called `key` on someone's active conditions, traits and equipped items.
        who = ctx.render(spec.get("target", "actor"))
        if who == "self" and ctx.self_stack:
            who = ctx.self_stack[-1]
        key = ctx.render(spec.get("key", ""))
        if who in SPACE_ROLES:
            return 0                      # places and the world have no modifiers
        state = ctx.state_of(who)
        if state is None or not key:
            return 0                      # an NPC without a sheet has nothing tracked
        parts = modifier_parts(ctx, who, key, depth)
        if parts:
            note = f"{ctx.names.get(who) or who} {key}: " + ", ".join(f"{n} {v:+g}" for n, v in parts)
            if note not in ctx.mod_notes:
                ctx.mod_notes.append(note)
        return sum(v for _, v in parts)

    if t == "has":
        # Does someone currently have a condition / trait?
        who = ctx.render(spec.get("target", "actor"))
        kind = spec.get("kind", "condition")
        name = str(ctx.render(spec.get("name", "")))
        state = ctx.state_of(who)
        if state is None and who in SPACE_ROLES:
            return False                  # no map: no place, no trait
        if state is None:
            return coerce(ctx.ask(f"has:{who}:{kind}:{name}",
                                  f"Does {ctx.names.get(who) or who} have {name}? (yes/no)", "bool", None), "bool")
        if kind == "item":          # carries it (by name or catalog id)
            return itm.find(itm.carried(state), name) is not None
        if kind == "equipped":      # has a working item in that slot
            _k, e = itm.equipped_in(ctx.ruleset, state, name)
            return e is not None and not itm.state_of(itm.definition(ctx.ruleset, e), e)[2]
        items = state.get("traits" if kind == "trait" or who in SPACE_ROLES else "conditions") or []
        return any(str(i).lower() == name.lower() for i in items)

    if t == "item_stat":
        # A stat of the item someone has equipped in a slot (scaled by its durability).
        who = ctx.render(spec.get("target", "actor"))
        slot = str(ctx.render(spec.get("slot", "")))
        st_name = str(ctx.render(spec.get("stat", "")))
        state = ctx.state_of(who)
        has_default = "default" in spec
        if state is None:
            if has_default:
                return ev(spec["default"])
            return ctx.ask(f"item:{who}:{slot}:{st_name}",
                           f"{ctx.names.get(who) or who}'s {slot}: {st_name}?", "text", None)
        key, entry = itm.equipped_in(ctx.ruleset, state, slot)
        v = itm.stat(itm.definition(ctx.ruleset, entry), entry, st_name) if entry is not None else None
        if v is None or v == "":
            return ev(spec["default"]) if has_default else 0
        return v

    if t == "wear":
        # Lower the durability of the item in a slot.
        who = ctx.render(spec.get("target", "actor"))
        slot = str(ctx.render(spec.get("slot", "")))
        amount = _num(ev(spec.get("amount", 1)))
        state = ctx.state_of(who)
        name = ctx.names.get(who) or who
        if state is None:
            if amount:
                ctx.effects.append({"kind": "note", "manual": True,
                                    "text": f"⚠ {name}'s {slot} takes {amount:g} wear (no sheet — track it yourself)"})
            return None
        key, entry = itm.equipped_in(ctx.ruleset, state, slot)
        if entry is None or amount <= 0:
            return None
        d = itm.definition(ctx.ruleset, entry)
        before = itm.current_durability(d, entry)
        if before is None:
            return None                       # indestructible
        after = max(0, before - amount)
        entry["durability"] = int(after) if float(after).is_integer() else after
        ctx.effects.append({"kind": "note", "manual": False,
                            "text": itm.describe_change(name, key, d, before, after, entry)})
        return after

    if t == "disarm":
        # Take the item out of someone's slot: to the ground, to the actor, or back in their bag.
        who = ctx.render(spec.get("target", "target"))
        slot = str(ctx.render(spec.get("slot", "weapon")))
        dest = spec.get("to", "ground")
        state = ctx.state_of(who)
        name = ctx.names.get(who) or who
        actor = ctx.names.get("actor") or "actor"
        if state is None:                    # no sheet: describe it, track a generic item
            label = f"{name}'s {slot}"
            if dest == "ground":
                gk = itm.unique_name(ctx.ground, label)
                ctx.ground[gk] = {"slot": slot, "from": name}
                where = "drops it"
            elif dest == "actor" and ctx.states.get("actor") is not None and who != "actor":
                inv = ctx.states["actor"].setdefault("items", {})
                gk = itm.unique_name(inv, label)
                inv[gk] = {"slot": slot, "from": name}
                where = f"{actor} takes it"
            else:
                gk, where = label, "it's out of their hands"
            ctx.effects.append({"kind": "note", "manual": True,
                                "text": f"⚠ {name} is disarmed ({slot}): {where} (no sheet — track it yourself)"})
            return gk
        key, entry = itm.equipped_in(ctx.ruleset, state, slot)
        if entry is None:
            return ""
        if dest == "bag":
            entry["equipped"] = False
            text = f"{name}: {key} knocked out of hand (back in the bag)"
            moved = key
        else:
            del state["items"][key]
            entry = dict(entry)
            entry.pop("equipped", None)
            if dest == "actor" and ctx.states.get("actor") is not None and who != "actor":
                inv = ctx.states["actor"].setdefault("items", {})
                moved = itm.unique_name(inv, key)
                inv[moved] = entry
                text = f"{name}: {key} taken by {actor}"
            else:
                entry["from"] = name
                moved = itm.unique_name(ctx.ground, key)
                ctx.ground[moved] = entry
                text = f"{name}: {key} dropped on the ground"
        ctx.effects.append({"kind": "note", "manual": False, "text": text})
        return moved

    if t == "leave_table":
        # Someone leaves the scene (a mob flees): their sheet goes off the table after the action.
        who = ctx.render(spec.get("target", "target"))
        name = ctx.names.get(who) or who
        if ctx.state_of(who) is None:
            ctx.effects.append({"kind": "note", "manual": True,
                                "text": f"⚠ {name} leaves the scene (no sheet — take them out yourself)"})
        else:
            ctx.effects.append({"kind": "leave", "who": who, "name": name, "manual": False,
                                "text": f"{name} leaves the scene"})
        return name

    if t in ("equip", "pick_up"):
        # equip: ready one of your own items (others in that slot go back in the bag)
        # pick_up: take an item from the ground (and equip it if "equip" is true)
        who = ctx.render(spec.get("target", "actor"))
        wanted = str(ev(spec.get("item", "")))
        state = ctx.state_of(who)
        name = ctx.names.get(who) or who
        if state is None:
            ctx.effects.append({"kind": "note", "manual": True,
                                "text": f"⚠ {name}: {'picks up' if t == 'pick_up' else 'readies'} {wanted} (no sheet — track it yourself)"})
            return wanted
        inv = state.setdefault("items", {})
        if t == "pick_up":
            gk = itm.find(ctx.ground, wanted)
            if gk is None:
                raise RuleError(f"there's no {wanted!r} on the ground")
            entry = ctx.ground.pop(gk)
            entry.pop("from", None)
            key = itm.unique_name(inv, gk)
            inv[key] = entry
            ctx.effects.append({"kind": "note", "manual": False, "text": f"{name} picks up {gk}"})
            if str(spec.get("equip", True)).strip().lower() in ("false", "0", "no"):
                return key
        else:
            key = itm.find(inv, wanted)
            if key is None:
                raise RuleError(f"{name} doesn't carry {wanted!r}")
        entry = inv[key]
        slot = itm.slot_of(ctx.ruleset, entry)
        if slot:
            for k2, e2 in inv.items():
                if k2 != key and isinstance(e2, dict) and e2.get("equipped") and itm.slot_of(ctx.ruleset, e2) == slot:
                    e2["equipped"] = False
        if not entry.get("equipped"):
            entry["equipped"] = True
            ctx.effects.append({"kind": "note", "manual": False, "text": f"{name} readies {key}"})
        return key

    if t == "log":
        ctx.logs.append(ctx.render(spec.get("text", "")))
        return None

    raise RuleError(f"unknown spec type {t!r}")


# ----------------------------------------------------------------------
# Dice pools and the battle map
# ----------------------------------------------------------------------
def _dice_pool(spec, ctx, ev):
    """Roll `count` dice, count the successes: each die that shows `at_least` or more.
    A 1 always fails. at_least above the sides ("7+"): with `beyond`, a die on its highest face is
    rolled again and succeeds on `beyond` or more; without it, nothing succeeds.
    `ones`: a variable that remembers how many dice showed an unmodified 1."""
    count = int(_num(ev(spec.get("count", 1))))
    sides = int(_num(ev(spec.get("sides", 6))))
    need = _num(ev(spec.get("at_least", sides)))
    if count > 500 or sides < 2:
        raise RuleError(f"unreasonable dice: {count}d{sides}")
    rolls = [ctx.rng.randint(1, sides) for _ in range(max(0, count))]
    need = max(2, need)
    if need > sides and spec.get("beyond") is not None:
        again = _num(ev(spec["beyond"]))
        second = [ctx.rng.randint(1, sides) for r in rolls if r == sides]
        hits = sum(1 for r in second if r >= again)
        shown = f"{sides}, then ≥{again:g}" + (f" on {second}" if second else "")
    else:
        hits = sum(1 for r in rolls if r >= need)
        shown = f"≥{need:g}"
    if spec.get("ones"):
        ctx.vars[str(spec["ones"])] = sum(1 for r in rolls if r == 1)
    if count > 0:
        ctx.rolls.append({"label": ctx.render(spec.get("label", "dice")), "formula": f"{count}d{sides} {shown}",
                          "rolls": rolls, "total": hits, "pool": True})
    return hits


def _ask_board(spec, ctx, ev):
    """What the battle map says: see units.Board. No battle map: `default`, else a neutral answer."""
    ask = spec.get("ask", "distance")
    board = ctx.board
    if ask in ("owned", "standing"):
        side = str(ev(spec.get("side") or "")) or ctx.side
        if not side and board is not None:
            side = (board.infos.get(ctx.names["actor"]) or {}).get("side")
        if board is None:
            return ev(spec["default"]) if "default" in spec else 0
        return board.owned(side) if ask == "owned" else len(board.names(side, spec.get("trait")))
    a, b = ctx.who(str(ev(spec.get("from", "actor")))), ctx.who(str(ev(spec.get("to", "target"))))
    if board is None or not a or not board.has(a):
        if "default" in spec:
            return ev(spec["default"])
        return {"sees": True, "closest": True, "distance": 0, "reachable": "", "new_targets": "", "threats": "", "targets": "", "objectives": ""}.get(ask, 0)
    if ask == "distance":
        d = board.distance(a, b) if b else None
        if d is None:
            return ev(spec["default"]) if "default" in spec else 0
        return d
    if ask == "sees":
        return bool(b) and board.sees(a, b)
    if ask == "threats":
        from threats import Threats
        closest, pick = Threats(ctx.ruleset, a, lambda n: _state_by_name(ctx, n)).of(board)
        return ", ".join(pick if spec.get("any") is not None and ev(spec["any"]) else closest)
    if ask == "objectives":                      # what they'd take (or contest) from here, or after a charge
        cap = (ctx.ruleset.data.get("battlemap") or {}).get("capture") or {}
        who = lambda k: ctx.who(str(ev(spec[k]))) if spec.get(k) is not None else None        # noqa: E731
        hit = who("charge")
        if hit == "closest":
            hit = next(iter(board.nearest(a)), None)
        gone = who("gone")
        gone = hit if gone == "closest" else gone
        take, contest = board.stakes(a, cap.get("range", 1), cap.get("trait"), hit,
                                     _num(ev(spec["distance"])) if spec.get("distance") is not None else 99, (gone,)) if cap else ({}, {})
        return ", ".join(contest if spec.get("contested") is not None and ev(spec["contested"]) else take)
    if ask == "targets":
        far = _num(ev(spec.get("distance") if spec.get("distance") is not None else 999))
        hit = sorted((board.distance(a, n), n) for n in board.foes(a) if board.distance(a, n) <= far and board.sees(a, n))
        return ", ".join(f"{n} ({d} {'square' if d == 1 else 'squares'} away)" for d, n in hit)
    if ask == "reachable":
        num = lambda k: None if spec.get(k) is None else _num(ev(spec[k]))                 # noqa: E731
        return ", ".join(board.reachable(a, int(num("distance") or 0), spec.get("kind"), spec.get("trait"),
                                         1 if num("within") is None else num("within"), num("beyond"), num("most"),
                                         spec.get("held") is None or bool(ev(spec["held"])),
                                         None if spec.get("contested") is None else bool(ev(spec["contested"])),
                                         (ctx.ruleset.data.get("battlemap") or {}).get("capture")))
    if ask == "new_targets":
        return ", ".join(board.new_targets(a, int(_num(ev(spec.get("distance", 0)))), _num(ev(spec.get("within", 999)))))
    if ask == "closest":
        return b in board.nearest(a)
    if ask == "inside":
        return board.inside(a, spec.get("trait"))
    if ask == "behind":
        return board.behind(a, b, spec.get("trait"), _num(ev(spec.get("within", 3)))) if b else 0
    raise RuleError(f"unknown question to the battle map {ask!r}")


def _state_by_name(ctx, name):
    """Someone's stats as this action has left them so far."""
    role = next((r for r in ("actor", "target") if ctx.names.get(r) == name), None)
    return ctx.states.get(role) if role and ctx.states.get(role) is not None else STATE_SOURCE(name)


def _move_on_board(t, spec, ctx, ev):
    """walk / flee: moves someone on the battle map. Remembers `moved` (cells), `contact` (a charge
    reached its target), `crossed` (how many objects with the trait `trait` it crossed), and for
    flee `crossed_groups` (groups run through) and `edge` (it hit the map's edge or a wall)."""
    import battlemap
    who = ctx.who(str(ev(spec.get("who", "actor"))))
    steps = int(_num(ev(spec.get("distance", 0))))
    board = ctx.board
    out = {"moved": 0, "contact": False, "crossed": [], "crossed_groups": [], "edge": False, "text": "", "met": True, "toward": ""}
    if board is None or not board.has(who):
        ctx.effects.append({"kind": "note", "manual": True,
                            "text": f"⚠ {who} {'runs' if t == 'flee' else 'moves'} up to {steps} (no battle map — move them yourself)"})
        if t == "walk" and spec.get("charge"):
            out["contact"] = True                 # without a map a charge arrives
    elif t == "flee":
        out.update(board.flee(who, ctx.who(str(ev(spec.get("from", "target")))), steps))
    else:
        charge = ctx.who(str(ev(spec["charge"]))) if spec.get("charge") else None
        how = f"toward {charge}" if charge else str(ev(spec.get("how", "")))
        try:
            import goals
            done = None if charge else goals.carry_out(ctx.ruleset, ctx.action, board, who, how, steps, lambda n: _state_by_name(ctx, n))
            out.update(done or board.go(who, how, steps, charge=charge))
        except battlemap.BattleError as e:
            raise RuleError(str(e))
    trait = spec.get("trait", "dangerous")
    ctx.vars.update(moved=out["moved"], contact=out["contact"],
                    crossed=sum(1 for o in out["crossed"] if trait in o["traits"]),
                    crossed_groups=len(out["crossed_groups"]), edge=out["edge"], met=bool(out.get("met", True)), toward=str(out.get("toward") or ""))
    if out["text"]:
        ctx.effects.append({"kind": "note", "manual": False, "text": out["text"]})
    return out["moved"]


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
class ActionResult:
    def __init__(self, ctx: ActionContext, value):
        self.action = ctx.action
        self.ruleset = ctx.ruleset
        self.actor = ctx.names["actor"]
        self.target = ctx.names["target"]
        self.value = value
        self.params = ctx.params
        self.rolls = ctx.rolls
        self.dm_inputs = ctx.dm_inputs
        self.effects = ctx.effects
        self.logs = ctx.logs
        self.tells = ctx.tells
        self.outcome = ctx.outcome
        self.answers = ctx.answers
        self.mod_notes = ctx.mod_notes
        self.actor_state = ctx.states["actor"]
        self.target_state = ctx.states["target"]
        # places / the world the action changed: {role: state} (places.py saves them)
        self.spaces = {r: ctx.states[r] for r, before in ctx.space_orig.items()
                       if ctx.states.get(r) is not None and ctx.states[r] != before}
        self.ground = ctx.ground
        board = ctx.board if any(e.get("kind") == "modify" for e in ctx.effects) or ctx._board not in (..., None) else None
        self.retargeted = ctx.retargeted
        self.board = board if board is not None and board.changed else None      # saved by the game

    def report(self) -> str:
        """One readable scene line, e.g.
        🎲 Blarg — Use a Cliché (cliche: Barbarian) → Goblin: Barbarian 4d6 [5,4,6,2] = 17 · TN 12 → Success
        """
        head = f"🎲 {self.actor} — {self.action.name}"
        shown = {k: v for k, v in self.params.items()
                 if self.action.params.get(k, {}).get("source", "llm") == "llm"}
        if shown:
            head += " (" + ", ".join(f"{v}" for v in shown.values()) + ")"
        if self.target:
            head += f" → {self.target}"
        parts = []
        for r in self.rolls:
            dice = f" [{', '.join(map(str, r['rolls']))}]" if r["rolls"] else ""
            parts.append(f"{r['label']} {r['formula']}{dice} = {r['total']}")
        for label, v in self.dm_inputs.items():
            parts.append(f"{label} {v}")
        line = head + (": " + " · ".join(parts) if parts else "")
        if self.outcome:
            line += f" → **{self.outcome}**"
        extra = list(self.logs) + list(self.mod_notes)
        quiet = getattr(self.ruleset, "quiet", set)()          # bookkeeping: fields and conditions with "in_log": false
        for e in self.effects:
            if e.get("path") in quiet or e.get("condition") in quiet or (e["kind"] == "activate" and "activate" in quiet):
                continue
            extra.append(describe_effect(e))
        if extra:
            line += "\n" + "\n".join(f"   {x}" for x in extra if x)
        return line


def describe_effect(e) -> str:
    if e["kind"] in ("note", "leave", "activate"):
        return e["text"]
    if e["kind"] == "modify":
        if e.get("manual") and e.get("label"):
            return f"⚠ {e['name']}: {e['label']} (no sheet — track it yourself)"
        if e.get("manual"):
            verb = {"add": "+", "sub": "-", "set": "="}.get(e["op"], e["op"])
            return f"⚠ {e['name']}: {e['path']} {verb}{e['value']} (no sheet — track it yourself)"
        return f"{e['name']}: {e['path']} {e['before']} → {e['after']}"
    sign = "+" if e["kind"] == "add_condition" else "−"
    suffix = " (no sheet — track it yourself)" if e.get("manual") else ""
    return f"{e['name']}: {sign}{e['condition']}{suffix}"


def requirement_met(action, ctx) -> bool:
    """Evaluate the action's "requires" spec on a scratch copy (no effects kept)."""
    if action.requires is None:
        return True
    saved = (ctx.vars, list(ctx.rolls), list(ctx.effects), list(ctx.logs), list(ctx.mod_notes),
             copy.deepcopy(ctx.states), copy.deepcopy(ctx.ground), ctx._board)
    try:
        return bool(evaluate(action.requires, ctx))
    finally:
        ctx.vars = saved[0]
        ctx.rolls[:], ctx.effects[:], ctx.logs[:], ctx.mod_notes[:] = saved[1], saved[2], saved[3], saved[4]
        ctx.states, ctx.ground = saved[5], saved[6]
        if saved[7] is ... and ctx._board is not ... and ctx._board is not None and ctx._board.moves:
            ctx._board = ...                  # (a requirement never moves anyone)


def check_requirement(ruleset, action, actor_name, actor_state, target_name=None, target_state=None):
    """True / False, or None when it can't be told without asking the GM."""
    if action.requires is None:
        return True
    ctx = ActionContext(ruleset, action, actor_name, actor_state, target_name, target_state)
    try:
        return requirement_met(action, ctx)
    except (RuleError, _Missing, ZeroDivisionError, TypeError, KeyError):
        return None


def value_of(ruleset, action, spec, actor_name, actor_state, target_name=None, target_state=None, side=None):
    """A spec's value for this actor/target, worked out on a scratch copy (nothing kept; dice
    are rolled). None when it can't be told without asking the GM (a stat nobody has)."""
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return spec
    ctx = ActionContext(ruleset, action, actor_name, copy.deepcopy(actor_state),
                        target_name, copy.deepcopy(target_state))
    ctx.side = side
    try:
        return evaluate(spec, ctx)
    except (RuleError, _Missing, ZeroDivisionError, TypeError, KeyError, ValueError):
        return None


def resolve_action(ruleset, action, actor_name, actor_state, target_name=None,
                   target_state=None, args=None, ask=None, rng=random,
                   prior_answers=None, ground=None, fill=None) -> ActionResult:
    ctx = ActionContext(ruleset, action, actor_name, actor_state, target_name,
                        target_state, args, ask, rng, prior_answers, ground, fill)
    try:
        if action.requires is not None and not requirement_met(action, ctx):
            ctx.outcome = "Not possible"
            why = action.requires_text or "its requirement isn't met"
            ctx.logs.append(f"{action.name} needs {ctx.render(why)}")
            return ActionResult(ctx, None)
        try:
            value = evaluate(action.resolve, ctx)
        except _Stop:
            return ActionResult(ctx, ctx.outcome)
        # Resolve any params that were never referenced but were provided
        for pname in action.llm_params():
            if pname in ctx.args and pname not in ctx.params:
                try:
                    ctx.param(pname)
                except _Missing:
                    pass
    except _Missing as m:
        raise RuleError(f"{action.id}: could not resolve {m}")
    except (ZeroDivisionError, TypeError, KeyError) as e:
        raise RuleError(f"{action.id}: {type(e).__name__}: {e}")
    return ActionResult(ctx, value)


# ----------------------------------------------------------------------
# Calculated stats, for display (party panel, prompts, character editor)
# ----------------------------------------------------------------------
def _has_dice(spec) -> bool:
    if isinstance(spec, dict):
        return spec.get("type") == "dice_roll" or any(_has_dice(v) for v in spec.values())
    if isinstance(spec, list):
        return any(_has_dice(v) for v in spec)
    return False


def derived_values(ruleset, name, state) -> dict:
    """{field: value} for every calculated stat this character has. A stat that can't be
    worked out without asking the GM (a missing input) or that rolls dice is None."""
    fields = {k: f for k, f in (getattr(ruleset, "sheet_fields", {}) or {}).items()
              if isinstance(f, dict) and f.get("type") == "derived"}
    if not fields or not isinstance(state, dict):
        return {}
    allowed = ruleset.fields_for(ruleset.category_of(state))
    from ruleset import Action
    out = {}
    for k, f in fields.items():
        if k not in allowed:
            continue
        if _has_dice(f.get("body")):
            out[k] = None
            continue
        ctx = ActionContext(ruleset, Action("_stats", {"name": "stats"}), name, state)
        try:
            v = ctx.derive("actor", k, f)
            out[k] = int(v) if isinstance(v, float) and v.is_integer() else v
        except Exception:
            out[k] = None
    return out


def _fmt(v):
    return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def _signed(v):
    return ("+" if v >= 0 else "−") + _fmt(abs(v))


def stat_view(ruleset, name, state) -> dict:
    """For the party panel and prompts: every number or calculated stat that modifiers change.
    {field: {"base": n, "value": n, "tip": "Base 14\nbleeding −2\n= 12"}}.
    """
    if not isinstance(state, dict):
        return {}
    from ruleset import Action
    allowed = ruleset.fields_for(ruleset.category_of(state))
    out = {}

    def fresh():
        return ActionContext(ruleset, Action("_stats", {"name": "stats"}), name, state)

    for k, f in allowed.items():
        if not isinstance(f, dict):
            continue
        t = f.get("type")
        try:
            if t == "number":
                if hasattr(ruleset, "auto_mod") and not ruleset.auto_mod(k, True):
                    continue
                base = state.get(k)
                if isinstance(base, bool) or not isinstance(base, (int, float)):
                    continue
                ctx = fresh()
                ctx.modding.add(("actor", k.lower()))     # same rule as in play: a modifier reading its own stat sees the base
                parts = modifier_parts(ctx, "actor", k, with_percent=True)
                if parts:
                    total = apply_parts(base, parts)
                    tip = [f"Base {_fmt(base)}"] + [f"{n} {_signed(v)}" for n, v, p in parts if not p] \
                        + [f"{n} {_signed(v)}%" for n, v, p in parts if p] + [f"= {_fmt(total)}"]
                    out[k] = {"base": base, "value": total, "tip": "\n".join(tip)}
            elif t == "derived" and not _has_dice(f.get("body")):
                ctx = fresh()
                value = ctx.derive("actor", k, f)
                plain = fresh()
                plain.apply_mods = False
                without = plain.derive("actor", k, f)
                if value != without:
                    value = int(value) if isinstance(value, float) and value.is_integer() else value
                    without = int(without) if isinstance(without, float) and without.is_integer() else without
                    lines = [f"Calculated: {f.get('expr') or k}", f"{_fmt(without)} without modifiers"]
                    for note in ctx.mod_notes:      # "Jane strength 14: bleeding -2"
                        who_stat, mods = note.split(": ", 1)
                        lines.append(f"{who_stat.split(' ', 1)[1] if ' ' in who_stat else who_stat}: {mods}")
                    lines.append(f"= {_fmt(value)}")
                    out[k] = {"base": without, "value": value, "tip": "\n".join(lines)}
        except Exception:
            continue
    return out
