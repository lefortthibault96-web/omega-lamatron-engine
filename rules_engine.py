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

import catalog
import copy
import modifiers
import items as itm
import math as _math
import json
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
# The group entity (faction) someone belongs to, by name (themselves if they are one), or None: "side.…".
GROUP_OF = lambda name: None   # noqa: E731
GROUP_NAMES = lambda: []   # noqa: E731   (every group entity at the table)
# Bring a list's entries into play: (owner name, [entries], where, near) -> [names made]. Set by the game.
BRING_IN = lambda owner, entries, where, near: []   # noqa: E731
# The running phase, as values formulas read (phase.id, phase.round, phase.last_turn…): () -> dict, or None (no phase).
PHASE_SOURCE = lambda: None   # noqa: E731
# Who a "list" spec can list: (asker) -> [{"name", "state", "relation" ("friend"/"foe"/None), "group", "description"}].
LIST_SOURCE = lambda asker: []   # noqa: E731
# A character's own choice in the middle of an action: (name, text, labels) -> label, or None when
# you are playing this turn (then you're asked).
# Which bodies of a group fall when its owner picks: (board, name, cells, group, n) -> the cells
# kept, or None (not asked: the outermost go).
CASUALTY_PICKS = lambda board, name, cells, group, n: None   # noqa: E731
CHARACTER_PICKS = lambda name, text, labels, prompt=None, board=None, mode=None: None   # noqa: E731
MOVE_CHOICES = lambda actor: []   # noqa: E731
# The goals a move of theirs could serve: (name, action, the param's "choices") -> goals.Goals
GOAL_CHOICES = lambda actor, action, choices: []   # noqa: E731
# What someone could be ordered to do right now (orders.py): name -> labels
ORDER_CHOICES = lambda name: []   # noqa: E731
BOARD_ASKS = catalog.choices_of("board", "ask")   # what the battle map can be asked (catalog.py)
# What someone could do right now with an action: (name, action id) -> "Durg (3 squares north)", or ""
CAN_DO = lambda name, action, on="": ""   # noqa: E731

class RuleError(Exception):
    """Raised when an action cannot be resolved (bad pack, bad input...)."""


class _Stop(RuleError):
    """The "stop" step: the action ends here (what it did so far counts)."""


class _Skip(Exception):
    """"Don't offer it": a goal's steps drop the candidate they are about."""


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
        self.stories = []        # what happened, in plain words, for everyone ("story" steps)
        self.mod_notes = []     # "Blarg damage_reduction: Stoneskin +2, Thick-skinned +1"
        self.self_stack = []    # whose modifiers are being evaluated ("self" in paths)
        self.deriving = []      # calculated stats being worked out (to catch loops)
        self.modding = set()    # stats whose modifiers are being added up (a modifier reading its own stat sees the base)
        self.apply_mods = True  # False: read stats without their modifiers (to show "without modifiers")
        self.outcome = None
        self._board = ...         # the battle map, loaded the first time it's needed (units.Board)
        self.retargeted = False
        self.preview = False      # only looking ahead (a goal's option line): plan_move moves nobody
        self.there = None         # the board after the last plan_move ("from": "there")
        self.said = []            # "say" steps: lines for the prompt block being built
        self.goal_look = None     # inside a goal: the mover's view of the board (goals._Look)
        self.last_plan = None     # the last plan_move: (board after, report, met, what, look)
        self.side = None          # a group of the ruleset, for formulas about a whole side (phases)
        # reactions (reactions.py): the action, then the formulas being worked out; reactions running now
        self.frames = [action.id] if action is not None and getattr(action, "id", None) else []
        self.reacting = set()
        self.reacting_on = True
        self.names.setdefault("reactor", None)
        self.others = {}          # sheets of others who reacted (nearby): {name: state}, saved with the action
        self.answer_mode = None   # inside a reaction: who answers its "Ask a character"
        self.answer_table = None
        self.reaction_card = None
        self.cur_roll = None      # the roll whose moment is running: "Roll again" replaces it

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
        """A role (actor, target, self, side) or a name → the name."""
        if role == "self" and self.self_stack:
            role = self.self_stack[-1]
        if role == "side":
            self.side_state()
        return self.names.get(role) or role

    def side_state(self):
        """The actor's group entity (their faction), loaded once; changes to it are saved with the action."""
        if "side" not in self.states:
            name = GROUP_OF(self.names.get("actor"))
            role = next((r for r in ("actor", "target") if name and self.names.get(r) == name), None)
            if role:
                st = self.states.get(role)
            else:
                st = copy.deepcopy(STATE_SOURCE(name)) if name else None
                if isinstance(st, dict):
                    self.others[name] = st
            self.states["side"] = st if isinstance(st, dict) else None
            if name:
                self.names["side"] = name
        return self.states["side"]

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
        if key in ("reactor.name", "reactor") and self.names.get("reactor"):
            return self.names["reactor"]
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
        ruleset adds those up itself (see Ruleset.auto_mod). A card's "Set a value" wins over the sheet."""
        got = self._card_set(path)
        if got is not _NOSET:
            return got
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

    def _card_set(self, path):
        """The value a held card sets for actor.<name> / target.<name> ("set" modifiers), or _NOSET."""
        names = getattr(self.ruleset, "set_names", None)
        if not names:
            return _NOSET
        parts = [p for p in str(self.render(path)).split(".") if p != ""]
        if len(parts) != 2 or parts[1].lower() not in names:
            return _NOSET
        role = parts[0]
        if role == "self":
            if not self.self_stack:
                return _NOSET
            role = self.self_stack[-1]
        if role not in ("actor", "target", "reactor"):
            return _NOSET
        state = self.states.get(role)
        if not isinstance(state, dict):
            return _NOSET
        key = ("set", role, parts[1].lower())
        if key in self.modding:
            return _NOSET
        self.modding.add(key)
        try:
            for _kind, _id, d in held_cards(self.ruleset, state):
                for s in ((d.get("sets") or {}).get(parts[1].lower()) or []):
                    self.self_stack.append(role)
                    try:
                        if s.get("if") is not None and not evaluate(s["if"], self):
                            continue
                        return evaluate(s.get("value"), self)
                    finally:
                        self.self_stack.pop()
        finally:
            self.modding.discard(key)
        return _NOSET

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
        if root in ("entry", "option") and isinstance(self.vars.get(root), dict):   # a list entry being read
            obj = self.vars[root]
            for part in rest:                  # (a value the entry doesn't have: none)
                obj = obj.get(part) if isinstance(obj, dict) else None
            return obj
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
        elif root == "side":                   # the actor's faction (a group entity)
            obj = self.side_state()
            if obj is None:
                raise _Missing(path)
            if rest == ["name"]:
                return self.names.get("side")
        elif root == "params":
            if not rest:
                raise _Missing(path)
            obj, rest = self.param(rest[0]), rest[1:]
        elif root == "vars":
            obj = self.vars
        elif root == "ground":
            obj = self.ground
        elif root == "phase":                  # the running phase (PHASE_SOURCE): id, name, round, rounds, last_round, turn, turns, last_turn
            obj = PHASE_SOURCE()
            if obj is None:
                raise _Missing(path)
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
        for i, part in enumerate(rest):
            obj = _get_key(obj, part)
            if i < len(rest) - 1 and isinstance(obj, str) and obj and self._is_link(part):
                if rest[i + 1] == "name":          # a link: actor.commander.command reads the one it points at
                    return obj
                linked = _state_by_name(self, obj)
                if linked is None:
                    raise _Missing(path)
                obj = linked
        return obj

    def _is_link(self, field):
        fdef = _ci_get(getattr(self.ruleset, "sheet_fields", None) or {}, field)
        return isinstance(fdef, dict) and fdef.get("type") == "link"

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
        if who == "self" and self.self_stack:   # the bearer, in a calculated stat or a modifier
            who = self.self_stack[-1]
        if who in SPACE_ROLES:
            return self.space(who)
        if who == "reactor":
            return self.states.get("reactor")
        if who == "side":
            return self.side_state()
        if who not in ("actor", "target"):
            raise RuleError(f"modify target must be 'actor', 'target', 'reactor', 'place', 'target_place' or 'world', not {who!r}")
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
    "contains": lambda a, b: b in a if isinstance(a, (list, tuple, set)) else str(b) in str(a),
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
        for name in (ctx.ruleset.traits_of(state) if list_key == "traits" and hasattr(ctx.ruleset, "traits_of") else state.get(list_key) or []):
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
        if ctx.frames:
            import reactions
            reactions.fire(ctx, "value:" + str(name), depth)
            return ctx.vars.get(name, value)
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
        if ctx.frames:
            import reactions
            was, had, kept = ctx.cur_roll, "roll" in ctx.vars, ctx.vars.get("roll")
            ctx.cur_roll = {"label": label, "formula": formula, "total": res["total"]}
            ctx.vars["roll"] = res["total"]
            try:
                reactions.fire(ctx, "roll:" + str(spec.get("label", "roll")), depth)
                return ctx.cur_roll["total"]
            finally:
                ctx.cur_roll = was
                if had:
                    ctx.vars["roll"] = kept
                else:
                    ctx.vars.pop("roll", None)
        return res["total"]

    if t == "dice_pool":
        return _dice_pool(spec, ctx, ev)

    if t == "choose":                  # pick one option from a list; who decides: the player, their model, the GM or a table
        return _choose(spec, ctx, ev)

    if t == "rules_hold":              # do their "Must hold" rules hold? (who: a role/name, or "groups": every faction)
        whom = str(ev(spec.get("who", "actor")))
        names = list(GROUP_NAMES()) if whom == "groups" else [ctx.who(whom)]
        when = spec.get("when") or None
        return all(not broken_rules(ctx.ruleset, n, _state_by_name(ctx, n), when) for n in names if n)

    if t == "bring_in":                # each entry of a list becomes someone at the table, placed on the map
        path, items = _list_at(spec, ctx, ev)
        owner = ctx.who(path.split(".")[0]) if path.split(".")[0] in ("actor", "target", "side") else ctx.names.get("actor")
        if spec.get("if") is not None:
            items = [e for e in items if _entry_fits(spec, ctx, ev, e)]
        made = BRING_IN(owner, items, str(ctx.render(str(ev(spec.get("where", "")) or ""))),
                        str(ctx.render(str(ev(spec.get("near", "")) or ""))))
        if made:
            ctx.logs.append(f"Brought in: {', '.join(made)}")
        return made

    if t == "in_list":                 # read a list stat: how many entries fit, a total, or the entries
        return _in_list(spec, ctx, ev)

    if t in ("add_to_list", "remove_from_list"):
        return _change_list(t, spec, ctx, ev)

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
        mode = ctx.answer_mode                   # inside a reaction: who answers (reactions.py)
        if mode == "gm":
            pick = None
        elif mode == "table":
            pick = _table_pick(ctx, ctx.answer_table, labels)
        elif mode:
            pick = CHARACTER_PICKS(name, text, labels, spec.get("prompt"), ctx.board if moves else None, mode=mode)
        else:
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
        like = str(ev(spec["prefer"]) or "") if spec.get("prefer") is not None else ""
        name = closest_target(ctx.board, ctx.names["actor"], like, spec.get("any") is not None and bool(ev(spec["any"])),
                              None if spec.get("range") is None else _num(ev(spec["range"]))) if ctx.board is not None else ""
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
                            "again": str(ev(spec.get("again", ""))).lower() in ("true", "yes", "1"),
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
        fdef = (getattr(ctx.ruleset, "sheet_fields", None) or {}).get(path) if len(parts) == 1 else None
        if isinstance(fdef, dict) and isinstance(after, (int, float)) and not isinstance(after, bool):
            if fdef.get("min") is not None:           # the stat's own limits ("never below / above"), whatever changes it
                after = max(_num(fdef["min"]), after)
            if fdef.get("max") is not None:
                after = min(_num(fdef["max"]), after)
        try:
            _set_path(state, parts, after)
        except _Missing:
            raise RuleError(f"{name} has no {path!r} on their sheet")
        if before == after:
            return after                    # unchanged: nothing to report
        ctx.effects.append({"who": who, "name": name, "kind": "modify", "path": path,
                            "op": op, "before": before, "after": after, "manual": False})
        return after

    if t in ("add_condition", "remove_condition", "add_trait", "remove_trait"):
        who = ctx.render(spec.get("target", "actor"))
        trait = t.endswith("_trait")
        cond = str(ev(spec.get("trait" if trait else "condition")))
        state = ctx.state_of(who)
        name = ctx.names.get(who) or who
        if state is None:
            ctx.effects.append({"who": who, "name": name, "kind": t, "condition": cond,
                                "manual": True})
            return None
        conds = state.setdefault("traits" if (trait or who in SPACE_ROLES) else "conditions", [])
        if t.startswith("add_") and cond not in conds:
            conds.append(cond)
        elif t.startswith("remove_") and cond in conds:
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
        if ctx.frames:
            import reactions
            reactions.fire(ctx, "outcome:" + str(spec.get("label", "")), depth)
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
        ctx.vars = {**saved, **args} if fdef.get("shared_variables") else dict(args)   # (its own changes stay inside)
        ctx.frames.append(name)
        try:
            import reactions
            reactions.fire(ctx, "start", depth)
            out = evaluate(fdef.get("body"), ctx, depth + 1)
            reactions.fire(ctx, "end", depth)
            return out
        finally:
            ctx.frames.pop()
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

    if t == "target_is":
        # Who the action can be aimed at: "foes", "friends" (themselves too), "nearest" (of the foes in sight,
        # only the closest: the battle map decides, see Ruleset._target_rules), or a group id.
        what = str(ctx.render(spec.get("what", "foes")))
        rs = ctx.ruleset
        tgt, act = ctx.states.get("target"), ctx.states.get("actor")
        if what == "nearest" or not isinstance(tgt, dict):
            return True
        if what in ("foes", "friends"):
            if not getattr(rs, "categories", None):
                return True
            same = ctx.names.get("target") == ctx.names.get("actor") or rs.same_side(rs.category_of(act), rs.category_of(tgt))
            return same if what == "friends" else not same
        return rs.category_of(tgt) == what

    if t == "tagged":
        # Does the action being worked out have this tag? (goals' and warnings' "applies_to")
        tag = str(ctx.render(spec.get("tag", ""))).lower()
        return tag in {str(x).lower() for x in ((ctx.action.raw if ctx.action else {}) or {}).get("tags") or []}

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
        if kind == "wears":         # has that item equipped and working (by name or catalog id)
            low = name.lower()
            for k, e in itm.equipped_all(ctx.ruleset, state):
                if low in (str(k).lower(), str(e.get("item") or "").lower()) and not itm.state_of(itm.definition(ctx.ruleset, e), e)[2]:
                    return True
            return False
        if kind == "equipped":      # has a working item in that slot
            _k, e = itm.equipped_in(ctx.ruleset, state, name)
            return e is not None and not itm.state_of(itm.definition(ctx.ruleset, e), e)[2]
        if kind == "trait" and who not in SPACE_ROLES and hasattr(ctx.ruleset, "traits_of"):
            items = ctx.ruleset.traits_of(state)
        else:
            items = state.get("traits" if kind == "trait" or who in SPACE_ROLES else "conditions") or []
        return any(str(i).lower() == name.lower() for i in items)

    if t == "item_stat":
        # A stat of the item someone has equipped in a slot.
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
        if not itm.allowed(ctx.ruleset, entry, name, state):
            d = itm.definition(ctx.ruleset, entry)
            raise RuleError(f"{name} can't use {d.get('name') or key}" + (f": {d['who_text']}" if d.get("who_text") else ""))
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

    if t == "list":                   # the characters (or map objects) that fit, each written with "text", joined
        return _list_spec(spec, ctx)

    if t == "say":                    # a line for the prompt block being built (goal, warning, Around you…)
        for line in str(ctx.render(str(ev(spec.get("text", "")) or ""))).split("\n"):    # (each line its own)
            if line.strip():
                ctx.said.append(line.strip())
        return None

    if t == "skip":                   # in a goal: don't offer this one (elsewhere: nothing)
        if ctx.goal_look is not None:
            raise _Skip()
        return None

    if t == "there":                  # the steps, standing where the last planned move ends
        keep = ctx._board
        if ctx.there is not None:
            ctx._board = ctx.there
        try:
            return evaluate({"type": "sequence", "steps": spec.get("steps") or []}, ctx)
        finally:
            ctx._board = keep

    if t == "with_target":            # a value worked out with someone else as the target
        name = ctx.who(str(ev(spec.get("target", "target"))))
        sub = ActionContext(ctx.ruleset, ctx.action, ctx.names.get("actor"), ctx.states.get("actor"), name, _state_by_name(ctx, name))
        sub.vars.update(ctx.vars)
        sub._board, sub.preview, sub.there, sub.goal_look = ctx._board, ctx.preview, ctx.there, ctx.goal_look
        return evaluate(spec.get("value"), sub)

    if t == "say_warnings":           # the warnings that standing here would bring (see "warnings")
        import goals
        look = ctx.goal_look or (goals._Look(ctx.ruleset, ctx.action, ctx.board, ctx.names.get("actor"), lambda n: _state_by_name(ctx, n))
                                 if ctx.board is not None and ctx.board.has(ctx.names.get("actor")) else None)
        if look is not None and look.threats.on:
            ctx.said.extend(look.threats.after(look.before, ctx.board, look.board))
        return None

    if t == "threat_reach":           # how far `who` can go for `on`, with the actions that fit
        return _threat_reach(spec, ctx, ev)

    if t == "could_use":              # the actions (that fit "actions") the actor could use on someone now
        return _could_use(spec, ctx, ev)

    if t == "plan_move":              # a move for a reason: reach, aim, cover, inside, away, stay
        return _plan_move(spec, ctx, ev)

    if t == "story":                  # a line of what happened, in plain words: what characters read with "story only"
        said = ctx.render(str(ev(spec.get("text", "")) or "")).strip()
        if said:
            ctx.stories.append(said)
        return None

    if t == "reroll":                 # "Roll again": that roll once more; the new result counts
        label = str(spec.get("roll") or (ctx.cur_roll or {}).get("label") or "")
        last = ctx.cur_roll if ctx.cur_roll and (not spec.get("roll") or str(spec.get("roll")) in (ctx.cur_roll["label"], ctx.render(str(spec.get("roll"))))) \
            else next((r for r in reversed(ctx.rolls) if r.get("label") == ctx.render(label)), None)
        if last is None:
            raise RuleError(f"roll again: no roll {label!r} yet")
        if ctx.ask_fn is None:        # only looking ahead: nothing is rolled
            return last.get("total")
        res = roll_formula(last["formula"], ctx.rng)
        who = reactions_label(ctx)
        ctx.rolls.append({"label": f"{last['label']} again" + (f" ({who})" if who else ""), **res})
        if ctx.cur_roll is last:
            last["total"] = res["total"]
            ctx.vars["roll"] = res["total"]
        if spec.get("into"):
            ctx.vars[str(spec["into"])] = res["total"]
        return res["total"]

    if t == "cancel":                 # "Cancel the action": it stops here, and doesn't count
        who = reactions_label(ctx)
        ctx.outcome = ctx.render(str(spec.get("label") or (f"Cancelled by {ctx.names.get('reactor')}" if ctx.names.get("reactor") else "Cancelled")))
        ctx.logs.append(ctx.outcome + (f" ({who})" if who else ""))
        raise _Stop()

    if t in PHASE_STEPS:              # a phase's own steps (phases.py applies them, in order, once the steps have run)
        if t == "for_each":
            raise RuleError("“For each” goes at the top of a phase's event, not inside another step")
        e = {"kind": "phase", "step": t}
        if t == "write":
            e["text"] = ctx.render(str(ev(spec.get("text", "")) or "")).strip()
        elif t == "spawn":
            e["what"], e["count"] = ctx.render(str(spec.get("what") or "")), ev(spec.get("count", 1))
        elif t == "use_action":
            e["action"], e["against"] = str(spec.get("action") or ""), spec.get("against")
        elif t == "declare_winner":
            e["score"] = spec.get("score")
        elif t == "set_rounds":
            e["value"] = ev(spec.get("value"))
        elif t == "next_phase":
            e["phase"] = ctx.render(str(ev(spec.get("phase", "")) or "")).strip()
        elif t == "end_if_lost":
            e["lost"], e["checkpoint"] = spec.get("lost"), str(spec.get("checkpoint", True)).lower() != "false"
        e["actor"] = ctx.names.get("actor") or ""
        ctx.effects.append(e)
        return None

    raise RuleError(f"unknown spec type {t!r}")


TEXT_FORMULAS = ("action_line", "target_line", "target_rule", "route_words")      # lines a ruleset may write itself


def text_formula(ruleset, name, default, vals=None, action=None, actor="", actor_state=None, target=None, target_state=None) -> str:
    """A line the engine writes into a prompt, written by the ruleset's formula `name` when it has one:
    its value is the line; {default} is the usual line, and `vals` are its pieces. Else `default`."""
    if ruleset is None or name not in (ruleset.data.get("formulas") or {}):
        return default
    try:
        ctx = ActionContext(ruleset, action, actor, actor_state if actor_state is not None else {}, target, target_state)
        ctx.preview = True
        ctx.vars.update({**(vals or {}), "default": default})
        return str(evaluate({"type": "formula", "name": name}, ctx) or "")
    except Exception:                                  # noqa: BLE001 (a broken formula: the usual line)
        return default


def reactions_label(ctx) -> str:
    """The card reacting now, for the roll line ("Close Combat Weapons")."""
    if not ctx.reaction_card:
        return ""
    import reactions
    return reactions.card_label(ctx.ruleset, *ctx.reaction_card)


PHASE_STEPS = ("for_each", "write", "checkpoint", "declare_winner", "end_if_lost", "spawn", "use_action", "set_rounds", "next_phase", "end_phase")


# ----------------------------------------------------------------------
# Dice pools and the battle map
# ----------------------------------------------------------------------
def _dice_pool(spec, ctx, ev):
    """Roll `count` dice, count the successes: each die that shows `at_least` or more.
    A 1 always fails. at_least above the sides ("7+"): with `beyond`, a die on its highest face is
    rolled again and succeeds on `beyond` or more (default: the ruleset's "dice": {"improbable": N});
    without either, nothing succeeds.
    `ones`: a variable that remembers how many dice showed an unmodified 1."""
    count = int(_num(ev(spec.get("count", 1))))
    sides = int(_num(ev(spec.get("sides", 6))))
    need = _num(ev(spec.get("at_least", sides)))
    if count > 500 or sides < 2:
        raise RuleError(f"unreasonable dice: {count}d{sides}")
    rolls = [ctx.rng.randint(1, sides) for _ in range(max(0, count))]
    need = max(2, need)
    beyond = spec.get("beyond")
    if beyond is None and isinstance(getattr(ctx.ruleset, "data", None), dict):   # the ruleset's own rule for "7+"
        beyond = (ctx.ruleset.data.get("dice") or {}).get("improbable")
    if need > sides and beyond is not None:
        again = _num(ev(beyond))
        second = [ctx.rng.randint(1, sides) for r in rolls if r == sides]
        hits = sum(1 for r in second if r >= again)
        shown = f"{sides}, then ≥{again:g}" + (f" on {second}" if second else "")
    else:
        hits = sum(1 for r in rolls if r >= need)
        shown = f"≥{need:g}"
    if spec.get("ones"):
        ctx.vars[str(spec["ones"])] = sum(1 for r in rolls if r == 1)
        if ctx.frames:                   # "when ones is known": a card may change it (Marsh Born)
            import reactions
            reactions.fire(ctx, "value:" + str(spec["ones"]), 0)
    if count > 0:
        ctx.rolls.append({"label": ctx.render(spec.get("label", "dice")), "formula": f"{count}d{sides} {shown}",
                          "rolls": rolls, "total": hits, "pool": True})
    return hits


def list_entry_view(ruleset, entry) -> dict:
    """An entry of a list stat as rules read it ({entry.…}): its own values, plus, when it names a
    profile, that profile's name, traits and stats (entry.traits, entry.models…)."""
    e = dict(entry) if isinstance(entry, dict) else {"value": entry, "name": str(entry)}
    prof = ((getattr(ruleset, "data", None) or {}).get("profiles") or {}).get(e.get("profile")) if e.get("profile") else None
    if isinstance(prof, dict):
        for k, v in (prof.get("stats") or {}).items():
            e.setdefault(k, v)
        e.setdefault("name", prof.get("name") or e["profile"])
        e["traits"] = list(prof.get("traits") or []) + [t for t in e.get("traits") or [] if t not in (prof.get("traits") or [])]
        e.setdefault("items", list(prof.get("items") or []))
    e.setdefault("traits", [])
    return e


def _list_at(spec, ctx, ev):
    path = str(ctx.render(str(spec.get("list", ""))))
    try:
        v = ctx.resolve_path(path)
    except _Missing:
        v = None
    return path, v if isinstance(v, list) else []


def _entry_fits(spec, ctx, ev, entry) -> bool:
    if spec.get("if") is None:
        return True
    was = ctx.vars.get("entry", _NOSET)
    ctx.vars["entry"] = list_entry_view(ctx.ruleset, entry)
    try:
        return bool(ev(spec["if"]))
    finally:
        if was is _NOSET:
            ctx.vars.pop("entry", None)
        else:
            ctx.vars["entry"] = was


def _in_list(spec, ctx, ev):
    _, items = _list_at(spec, ctx, ev)
    fit = [e for e in items if _entry_fits(spec, ctx, ev, e)]
    give = spec.get("give", "count")
    if give == "count":
        return len(fit)
    if give == "total":
        f = str(spec.get("field") or "")
        return sum(_num(list_entry_view(ctx.ruleset, e).get(f) or 0) for e in fit)
    if give == "names":
        return [list_entry_view(ctx.ruleset, e).get("name") for e in fit]
    return fit


def _change_list(t, spec, ctx, ev):
    """Add an entry to a list stat, or remove the entries that fit."""
    path, items = _list_at(spec, ctx, ev)
    parts = path.split(".")
    who, field = (parts[0], parts[1:]) if parts and parts[0] in ("actor", "target", "self", "side") else ("actor", parts)
    state = ctx.state_of(who)
    if state is None or not field:
        raise RuleError(f"{t}: no list {path!r}")
    items = list(items)
    if t == "add_to_list":
        raw = spec.get("entry")
        if isinstance(raw, dict) and "type" not in raw:     # a plain entry: its values worked out, texts filled in
            entry = {k: (ctx.render(v) if isinstance(v, str) else ev(v)) for k, v in raw.items()}
        else:
            entry = ev(raw)
        items.append(entry)
        said = (list_entry_view(ctx.ruleset, entry).get("name") if isinstance(entry, dict) else entry)
    else:
        keep = [e for e in items if not _entry_fits(spec, ctx, ev, e)]
        said = f"{len(items) - len(keep)} removed"
        items = keep
    try:
        _set_path(state, field, items)
    except _Missing:
        raise RuleError(f"{ctx.names.get(who) or who} has no {'.'.join(field)!r} on their sheet")
    if t == "add_to_list" or len(items) != len(_list_at(spec, ctx, ev)[1]):
        ctx.effects.append({"who": who, "name": ctx.names.get(who) or who, "kind": "note", "manual": False,
                            "text": f"{ctx.names.get(who) or who}: {'.'.join(field)} {'+' if t == 'add_to_list' else '−'} {said}"})
    return items


def _choose_options(spec, ctx, ev) -> list:
    """[(label, entry)] the options of a "choose" step, before the rules filter them."""
    src = spec.get("from", "profiles")
    data = getattr(ctx.ruleset, "data", None) or {}
    if src in ("profiles", "items", "traits", "conditions", "entities"):
        cat = data.get(src) or {}
        key = {"profiles": "profile", "items": "item", "entities": "kind"}.get(src, src[:-1])
        opts = [(str((d or {}).get("name") or k) if isinstance(d, dict) else str(k), {key: k}) for k, d in cat.items()]
    else:
        v = ev(src)
        v = v if isinstance(v, list) else [x.strip() for x in str(v or "").split(",") if x.strip()]
        opts = [(str(list_entry_view(ctx.ruleset, x).get("name")) if isinstance(x, dict) else str(x), x) for x in v]
    out = []
    for label, entry in opts:
        if spec.get("if") is None:
            out.append((label, entry))
            continue
        was = ctx.vars.get("option", _NOSET)
        ctx.vars["option"] = list_entry_view(ctx.ruleset, entry)
        try:
            if ev(spec["if"]):
                out.append((label, entry))
        except (RuleError, _Missing):
            pass
        finally:
            if was is _NOSET:
                ctx.vars.pop("option", None)
            else:
                ctx.vars["option"] = was
    return out


def _keeps_rules(spec, ctx, ev, entry) -> bool:
    """Would adding `entry` to the list keep every "Must hold" rule of its owner that holds now?"""
    path = str(ctx.render(str(spec.get("add_to") or "")))
    parts = path.split(".")
    who, field = (parts[0], parts[1:]) if parts and parts[0] in ("actor", "target", "self", "side") else ("actor", parts)
    state = ctx.state_of(who)
    if not isinstance(state, dict) or not field:
        return True
    name = ctx.names.get(who) or who
    key = lambda k, r: (k, json.dumps(r.get("if"), sort_keys=True, default=str))   # noqa: E731
    before_ids = {key(k, r) for k, r in broken_rules(ctx.ruleset, name, state)}
    trial = copy.deepcopy(state)
    try:
        cur = trial
        for p in field[:-1]:
            cur = cur.setdefault(p, {})
        cur[field[-1]] = list(cur.get(field[-1]) or []) + [entry]
    except (AttributeError, TypeError):
        return True
    after_ids = {key(k, r) for k, r in broken_rules(ctx.ruleset, name, trial)}
    return after_ids <= before_ids               # nothing that held breaks


def _choose(spec, ctx, ev):
    opts = _choose_options(spec, ctx, ev)
    if spec.get("add_to"):                       # a choice that would break a rule that holds now isn't offered
        opts = [(l, e) for l, e in opts if _keeps_rules(spec, ctx, ev, e)]
    if not opts:
        return ""
    labels = [l for l, _ in opts]
    name = ctx.who(str(ev(spec.get("who", "actor"))))
    text = str(ctx.render(spec.get("question", "Choose one")))
    if spec.get("add_to"):                       # what's still missing, said with the question
        path = str(ctx.render(str(spec["add_to"])))
        owner = path.split(".")[0] if path.split(".")[0] in ("actor", "target", "side") else "actor"
        st = ctx.state_of(owner)
        unmet = [r.get("says") for _, r in broken_rules(ctx.ruleset, ctx.names.get(owner) or owner, st) if r.get("says")]
        if unmet:
            text += "\nStill to meet: " + "; ".join(unmet) + "."
    if ctx.ask_fn is None:
        pick = labels[0]
    else:
        mode = spec.get("answers") or ctx.answer_mode or ((getattr(ctx.ruleset, "data", None) or {}).get("answers"))
        if mode == "table":
            pick = _table_pick(ctx, spec.get("table") or ctx.answer_table, labels)
        elif mode == "gm":
            pick = None
        else:
            pick = CHARACTER_PICKS(name, text, labels, spec.get("prompt"), None, mode=mode if mode in ("full", "reasoning") else None)
        if pick not in labels:
            pick = ctx.ask(f"choose:{name}:{spec.get('question', '')}", f"{name}: {text}", "choice", None, labels)
    entry = next(e for l, e in opts if l == pick)
    ctx.logs.append(f"{name} chooses: {pick}")
    if spec.get("save_as"):                      # its name ({pick}); the entry itself as {pick_entry.…}
        ctx.vars[str(spec["save_as"])] = pick
        ctx.vars[str(spec["save_as"]) + "_entry"] = list_entry_view(ctx.ruleset, entry) if isinstance(entry, dict) else entry
    if spec.get("add_to"):
        _change_list("add_to_list", {"list": spec["add_to"], "entry": entry}, ctx, lambda v: v)
    return pick


def _ask_board(spec, ctx, ev):
    """What the battle map says: see units.Board. No battle map: `default`, else a neutral answer.
    "from": "there" measures from where the last plan_move would leave the actor."""
    ask = spec.get("ask", "distance")
    board = ctx.board
    if spec.get("from") == "there":
        board = ctx.there if ctx.there is not None else board
        spec = {**spec, "from": "actor"}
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
        return {"sees": True, "closest": True, "distance": 0, "reachable": "", "new_targets": "", "threats": "", "targets": "",
                "objectives": "", "held": "", "contested": False, "direction": "", "closest_foe": ""}.get(ask, 0)
    if ask == "closest_foe":
        return _closest_foe(spec, board, a, ctx, ev)
    if ask in ("held", "contested", "direction"):
        return _board_more(ask, board, a, b, ctx)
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
                                         None if num("within") is None else num("within"), num("beyond"), num("most"),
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


def _board_more(ask, board, a, b, ctx):
    """held: "ours" / "theirs" / "" (who holds that object, seen from a); contested: foes of a stand on
    it (by the capture rule); direction: the compass word from a to b ("" when they touch)."""
    side = (board.infos.get(a) or {}).get("side")
    if ask == "held":
        o = next((o for o in board.bm["objects"] if o["name"].lower() == str(b).lower()), None)
        import units as U
        owner = U.owner_of(o) if o else None
        return "" if owner is None else "ours" if owner == side else "theirs"
    if ask == "contested":
        cap = (ctx.ruleset.data.get("battlemap") or {}).get("capture")
        at = board.foes_at(a, cap if isinstance(cap, dict) else {"range": 1})
        return bool(at.get(next((k for k in at if k.lower() == str(b).lower()), b)))
    import battlemap as B
    import grid as G
    import units as U
    mine, theirs = board.area(a), board.area(b)
    if not mine or not theirs:
        return ""
    p = B.nearest_in(board.bm, mine, U._mid(G.grid_of(board.bm), theirs))
    return B.direction(board.bm, p, B.nearest_in(board.bm, theirs, p))


def _closest_foe(spec, board, a, ctx, ev):
    """The closest foe ("seen": in sight only), or `prefer` when it's as close; with `any` (yes), also
    when `prefer` could be picked: a foe in sight within `range`. "" : nobody."""
    seen = spec.get("seen") is None or bool(ev(spec["seen"]))
    like = str(ev(spec["prefer"])) if spec.get("prefer") is not None else ""
    any_ = spec.get("any") is not None and bool(ev(spec["any"]))
    return closest_target(board, a, like, any_, _num(ev(spec.get("range", 0))) if any_ else None, seen)


def closest_target(board, a, like="", any_=False, rng=None, seen=True) -> str:
    """Whom `a` shoots or goes for: the closest foe (in sight, with `seen`); `like` when it's as close
    (several equally close: the one they went for), or with `any_` when `like` is a foe in sight
    within `rng` (None: any distance). "" : nobody. The one rule for "the closest target": the
    retarget step, the board's closest_foe and {you_are_closest} all use it."""
    hit = board.nearest(a, seen=seen)
    if like and like not in hit and any_ and like in board.foes(a) and board.sees(a, like) \
            and (rng is None or board.distance(a, like) <= rng):
        return like
    return like if like and like in hit else hit[0] if hit else ""


def _threat_reach(spec, ctx, ev):
    """How far `who` (a foe) can go for `on`: the longest range of their actions that fit `actions`
    (a condition read with each action; left out: all) and that they could use on them (requires,
    aim); an action with no range: no limit (9999). 0: none."""
    from threats import Threats
    who = ctx.who(str(ev(spec.get("who", "target"))))
    on = ctx.who(str(ev(spec.get("on", "actor"))))
    memo = getattr(ctx.goal_look, "reach_memo", None) if ctx.goal_look is not None else None
    key = (json.dumps(spec.get("actions"), sort_keys=True), who, on)
    if memo is not None and key in memo:
        return memo[key]
    sel = {"when": spec["actions"] if spec.get("actions") is not None else True}
    far = Threats(ctx.ruleset, on, lambda n: _state_by_name(ctx, n), warnings=False)._reach({"applies_to": sel}, who)
    far = 9999 if far == float("inf") else far
    if memo is not None:
        memo[key] = far
    elif ctx.goal_look is not None:
        ctx.goal_look.reach_memo = {key: far}
    return far


def _could_use(spec, ctx, ev):
    """The names of the actions that fit `actions` (a condition, read with each action as the one
    being worked out: "tagged" works) that the actor could use on `on` right now, joined ("" : none)."""
    me = ctx.who(str(ev(spec.get("who", "actor"))))
    on = ctx.who(str(ev(spec["on"]))) if spec.get("on") is not None else ""
    out = []
    for aid, act in ctx.ruleset.actions.items():
        if spec.get("actions") is not None:
            sub = ActionContext(ctx.ruleset, act, ctx.names.get("actor"), ctx.states.get("actor"),
                                ctx.names.get("target"), ctx.states.get("target"))
            sub.vars.update(ctx.vars)
            sub._board = ctx._board
            try:
                if not evaluate(spec["actions"], sub):
                    continue
            except (RuleError, _Missing):
                continue
        said = CAN_DO(me, aid, on)
        if said:
            out.append(act.name or aid)
    return ", ".join(out)


def _plan_move(spec, ctx, ev):
    """Moves (or, looking ahead, only plans) the actor's best move for a reason, like a goal does.
    Sets moved, met, through, doing, there, how, need (squares to get there), need_text and
    moved_text ("6 squares"), crossed_bad ("South bog"), bad_trait; returns the squares moved."""
    import goals
    import grid as G
    who = ctx.who(str(ev(spec.get("who", "actor"))))
    board = ctx.board
    steps = int(_num(ev(spec.get("distance", 0))))
    how = str(spec.get("how", "reach"))
    thing = str(ev(spec.get("to", "target")) or "")
    thing = ctx.who(thing) if thing in ("actor", "target") else thing
    out = {"moved": 0, "met": False, "through": "", "doing": "", "there": "", "how": how, "need": 0, "need_text": "",
           "moved_text": "", "crossed_bad": "", "bad_trait": ""}
    if board is None or not board.has(who) or (how not in ("stay",) and not board.area(thing)):
        ctx.vars.update(out)
        return 0
    look = ctx.goal_look if ctx.goal_look is not None and ctx.goal_look.name == who and ctx.goal_look.board is board else \
        goals._Look(ctx.ruleset, ctx.action, board, who, lambda n: _state_by_name(ctx, n))
    within = _num(ev(spec.get("within", 1)))
    g = {"how": how, "within": within, "whole": spec.get("whole") is not None and bool(ev(spec["whole"]))}
    avoid = bool(ev(spec["avoid"])) if spec.get("avoid") is not None else bool(ctx.vars.get("avoiding"))
    avoid = avoid and bool(look.avoid)
    need = look.need(thing, within if how == "reach" else 0, avoid) if how in ("reach", "inside") else None
    bm, r, met = look.plan(g, thing, max(0, steps), within, avoid)
    after = look.after(bm)
    bad = list(dict.fromkeys(look.bad(r)))
    through = (" through " + ", ".join(bad)) if bad else ""
    n = need if how in ("reach", "inside") else r["moved"]
    cells = after.area(who)
    lead = B_nearest(after.bm, cells) if cells else None
    out.update(moved=r["moved"], met=bool(met), through=through, there=f"{lead[0] + 1},{lead[1] + 1}" if lead else "",
               doing=(f"moves{through}" if r["moved"] else ""), need="" if n is None else n,
               need_text="" if n is None else f"{n} {G.unit(look.g, n)}", moved_text=f"{r['moved']} {G.unit(look.g, r['moved'])}",
               crossed_bad=" and ".join(look.bad(r)), bad_trait=look.trait.replace("_", " "), within=within)
    ctx.vars.update(out)
    ctx.there = after
    ctx.last_plan = (bm, r, met, thing, look)
    preview = ctx.preview or (spec.get("preview") is not None and bool(ev(spec["preview"])))
    if not preview and r["moved"]:
        board.bm["tokens"], board.bm["bodies"] = bm["tokens"], bm.get("bodies") or {}
        board.landed(who, r)
        ctx.there = None
    return r["moved"]


def B_nearest(bm, cells):
    import battlemap as B
    import grid as G
    return B.nearest_in(bm, cells, U_mid(G.grid_of(bm), cells))


def U_mid(g, cells):
    import units as U
    return U._mid(g, cells)


def _table_pick(ctx, table_id, labels):
    """A roll table (Tables/<name>.md) answers: the first choice its result names (else the first choice)."""
    if not table_id:
        return labels[0]
    try:
        import rolltables
        got = str(rolltables.roll("{" + str(table_id) + "}", ctx.rng) or "")
    except Exception:
        return labels[0]
    return next((l for l in labels if l.lower() in got.lower() or got.lower() in l.lower()), labels[0])


def _state_by_name(ctx, name):
    """Someone's stats as this action has left them so far."""
    role = next((r for r in ("actor", "target") if ctx.names.get(r) == name), None)
    return ctx.states.get(role) if role and ctx.states.get(role) is not None else STATE_SOURCE(name)


def _move_on_board(t, spec, ctx, ev):
    """walk / flee: moves someone on the battle map. Remembers `moved` (cells), `contact` (a charge
    reached its target), `crossed` (how many objects with the trait `trait` it crossed), `through`
    (" through South bog": their names, or ""), `doing` (the move told: its goal's "story", else
    "moves[ through …]"; "" when it didn't move), and for flee `crossed_groups` (groups run through)
    and `edge` (it hit the map's edge or a wall)."""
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
            done = None if charge else goals.carry_out(ctx.ruleset, ctx.action, board, who, how, steps, lambda n: _state_by_name(ctx, n), ctx)
            out.update(done or board.go(who, how, steps, charge=charge))
        except battlemap.BattleError as e:
            raise RuleError(str(e))
    trait = spec.get("trait", "dangerous")
    bad = [o["name"] for o in out["crossed"] if trait in o["traits"]]
    through = (" through " + ", ".join(dict.fromkeys(bad))) if bad else ""
    doing = str(out.get("story") or "").replace("{through}", through)
    if not doing and out["moved"]:
        doing = f"moves{through}" + (f" toward {out['toward']}" if out.get("toward") else "")
    ctx.vars.update(through=through, doing=doing)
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
        self.stories = ctx.stories
        self.outcome = ctx.outcome
        self.answers = ctx.answers
        self.mod_notes = ctx.mod_notes
        self.actor_state = ctx.states["actor"]
        self.target_state = ctx.states["target"]
        self.others = {n: st for n, st in ctx.others.items() if n not in (ctx.names["actor"], ctx.names["target"])}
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
        extra = [STORY_MARK + s for s in self.stories] + list(self.logs) + list(self.mod_notes)
        quiet = getattr(self.ruleset, "quiet", set)()          # bookkeeping: fields and conditions with "in_log": false
        for e in self.effects:
            if e["kind"] == "phase":                            # applied by the phase (phases.py), not a sheet change
                continue
            if e.get("path") in quiet or e.get("condition") in quiet or (e["kind"] == "activate" and "activate" in quiet):
                continue
            extra.append(describe_effect(e))
        if extra:
            line += "\n" + "\n".join(f"   {x}" for x in extra if x)
        return line


STORY_MARK = "📖 "        # a story line under a roll (utils.strip_mechanics reads it)


def describe_effect(e) -> str:
    if e["kind"] in ("note", "leave", "activate"):
        return e["text"]
    if e["kind"] == "phase":
        return {"write": e.get("text") or "", "checkpoint": "new checkpoint", "declare_winner": "declare the winner",
                "end_if_lost": "check if a side has lost", "spawn": f"spawn {e.get('count')} from {e.get('what')}",
                "use_action": f"use {e.get('action')}", "set_rounds": f"lasts {e.get('value')} rounds",
                "next_phase": f"then {e.get('phase') or 'no phase'}"}.get(e["step"], e["step"])
    if e["kind"] == "modify":
        if e.get("manual") and e.get("label"):
            return f"⚠ {e['name']}: {e['label']} (no sheet — track it yourself)"
        if e.get("manual"):
            verb = {"add": "+", "sub": "-", "set": "="}.get(e["op"], e["op"])
            return f"⚠ {e['name']}: {e['path']} {verb}{e['value']} (no sheet — track it yourself)"
        return f"{e['name']}: {e['path']} {e['before']} → {e['after']}"
    sign = "+" if e["kind"] in ("add_condition", "add_trait") else "−"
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
                   prior_answers=None, ground=None, fill=None, vars=None) -> ActionResult:
    ctx = ActionContext(ruleset, action, actor_name, actor_state, target_name,
                        target_state, args, ask, rng, prior_answers, ground, fill)
    ctx.vars.update(vars or {})                 # given by the moment that runs it ("story": how they went out)
    try:
        if action.requires is not None and not requirement_met(action, ctx):
            ctx.outcome = "Not possible"
            why = action.requires_text or "its requirement isn't met"
            ctx.logs.append(f"{action.name} needs {ctx.render(why)}")
            return ActionResult(ctx, None)
        try:
            import reactions
            reactions.fire(ctx, "start")
            value = evaluate(action.resolve, ctx)
            reactions.fire(ctx, "end")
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


# ----------------------------------------------------------------------
# What a character's sheet says in prompts ("prompt" on sheet fields, traits and conditions)
# ----------------------------------------------------------------------
#   sheet field:  "prompt": false                    not sent
#                 "prompt": [{"if": spec, "text": "You are strong"}, {"text": "…"}]   in words: the first that fits
#                 "prompt": spec                     in words: a calculation that gives a text ("" = nothing)
#   trait / condition, while the character has it:
#                 "prompt": {"description": "Your hands shake.", "replace": false,   added to (or replacing) their description
#                            "stats": {field: <as above>},                            how those fields read meanwhile
#                            "name": "id" | "description" | false}                    how it's listed itself
def _said_of(ruleset, name, state, how):
    """The words for one field: a list of bands, or a text calculation. "" when nothing fits."""
    from ruleset import Action
    ctx = ActionContext(ruleset, Action("_prompt", {"name": "prompt"}), name, copy.deepcopy(state))
    try:
        if isinstance(how, list):
            for band in how:
                if not isinstance(band, dict):
                    continue
                if band.get("if") is None or evaluate(band["if"], ctx):
                    return str(ctx.render(str(band.get("text") or ""))).strip()
            return ""
        v = evaluate(how, ctx)
        return "" if v is None or v is False else str(ctx.render(str(v))).strip()
    except Exception:
        return ""


_NOSET = object()


def held_cards(ruleset, state):
    """[(kind, id, runtime definition)]: their conditions, traits, then working equipped items, in sheet order."""
    out = list(_held(ruleset, state))
    try:
        for k, e in itm.equipped_all(ruleset, state):
            d = itm.definition(ruleset, e)
            if isinstance(d, dict) and not itm.state_of(d, e)[2]:
                out.append(("item", str(e.get("item") or k), d))
    except Exception:
        pass
    return out


def _held(ruleset, state):
    """[(kind, id, definition)] for the traits and conditions they have, in sheet order."""
    out = []
    for kind, key, cat in (("condition", "conditions", ruleset.conditions), ("trait", "traits", getattr(ruleset, "traits", {}))):
        for x in (ruleset.traits_of(state) if key == "traits" and hasattr(ruleset, "traits_of") else state.get(key) or []):
            name = x.get("name") if isinstance(x, dict) else x
            d = (cat or {}).get(name)
            if isinstance(d, dict):
                out.append((kind, name, d))
    return out


def stat_cards(ruleset) -> list:
    """[("stat", field id, runtime definition)]: sheet fields with a "What it does" list ("modifiers"). Everyone
    has every stat, so these count as held by everyone: "you are strong" only when the "if" holds."""
    cached = getattr(ruleset, "_stat_cards", None)
    if cached is not None:
        return cached
    out = []
    for fid, f in (getattr(ruleset, "sheet_fields", {}) or {}).items():
        if isinstance(f, dict) and isinstance(f.get("modifiers"), list) and f["modifiers"]:
            out.append(("stat", fid, modifiers.runtime({"modifiers": f["modifiers"]})))
    try:
        ruleset._stat_cards = out
    except Exception:
        pass
    return out


def broken_rules(ruleset, name, state, when=None) -> list:
    """[(card, rule)] of the "Must hold" rules on what `name` has (their cards, kind, faction) that fail now.
    when: only rules said for that moment ("always" / "before_play"); None: all."""
    from ruleset import Action
    out = []
    if not isinstance(state, dict):
        return out
    for kind, tid, d in held_cards(ruleset, state):
        for r in d.get("must_hold") or []:
            if when and (r.get("when") or "always") != when:
                continue
            ctx = ActionContext(ruleset, Action("must_hold", {}), name, state)
            try:
                ok = evaluate(r["if"], ctx)
            except (RuleError, _Missing):
                continue
            if not ok:
                out.append((f"{kind}:{tid}", r))
    return out


def prompt_cards(ruleset, state) -> list:
    """The cards that can change a prompt: what they hold (held_cards), then the stats' own lists."""
    return held_cards(ruleset, state) + stat_cards(ruleset)


def _for_prompt(band, prompt_id) -> bool:
    """Does a card's text go into this prompt? (no "prompt": every one; prompt_id None: the usual turn prompt)"""
    want = band.get("prompt")
    return want in (None, "", "*") or want == (prompt_id or "turn")


def card_lines(ruleset, name, state, prompt_id=None) -> list:
    """[(key, text)]: the cards' own lines ("Add to a prompt", where "line") for this prompt, in sheet order.
    key: "condition:id" / "trait:id" / "item:id", as a prompt's "order" names them."""
    out = []
    if not isinstance(state, dict):
        return out
    for kind, tid, d in prompt_cards(ruleset, state):
        p = d.get("prompt") if isinstance(d.get("prompt"), dict) else {}
        for band in modifiers.describe_bands(p):
            if band.get("where") != "line" or not _for_prompt(band, prompt_id):
                continue
            text = _said_of(ruleset, name, state, [{k: v for k, v in band.items() if k not in ("replace", "where", "prompt")}])
            if text:
                out.append((f"{kind}:{tid}", text))
    return out


def used_prompt(ruleset, name, state):
    """The prompt a card makes their turns use instead of the usual one ("Use another prompt"), or None."""
    if not isinstance(state, dict):
        return None
    from ruleset import Action
    for kind, tid, d in prompt_cards(ruleset, state):
        for u in d.get("use_prompt") or []:
            if u.get("if") is None:
                return u["prompt"]
            ctx = ActionContext(ruleset, Action("use_prompt", {}), name, state)
            try:
                if evaluate(u["if"], ctx):
                    return u["prompt"]
            except (RuleError, _Missing):
                continue
    return None


def prompt_view(ruleset, name, state, prompt_id=None) -> dict:
    """{"state": the stats to show (hidden and worded fields left out), "lines": [sentences],
    "add": [description lines], "replace": text or None}, for one prompt (None: the usual turn prompt)."""
    if not isinstance(state, dict):
        return {"state": state, "lines": [], "add": [], "replace": None}
    fields = getattr(ruleset, "sheet_fields", {}) or {}
    how = {k: f["prompt"] for k, f in fields.items() if isinstance(f, dict) and "prompt" in f and f["prompt"] is not True}
    add, replace, named, stat_lines = [], None, {}, []
    for kind, tid, d in prompt_cards(ruleset, state):
        p = d.get("prompt") if isinstance(d.get("prompt"), dict) else {}
        for k, v in (p.get("stats") or {}).items():
            how.setdefault("\0" + k, v)                     # the first trait/condition to say so wins
        for band in modifiers.describe_bands(p):          # added to (or instead of) their description
            if band.get("where") == "line" or not _for_prompt(band, prompt_id):
                continue                                   # (its own line: card_lines; another prompt's)
            text = _said_of(ruleset, name, state, [{k: v for k, v in band.items() if k not in ("replace", "where", "prompt")}])
            if band.get("where") == "stats" and text:      # a line with their stats instead
                stat_lines.append(text if text[-1:] in ".!?…" else text + ".")
            elif band.get("replace"):
                replace = text if replace is None and text else replace
            elif text:
                add.append(text)
        if "name" in p:
            named[(kind, tid)] = p["name"]
    for k in [k[1:] for k in how if k.startswith("\0")]:
        how[k] = how.pop("\0" + k)
    shown, lines = dict(state), []
    for k, h in how.items():
        if k not in shown and k not in fields:
            continue
        shown.pop(k, None)
        if h is False:
            continue
        said = _said_of(ruleset, name, state, h)
        if said:
            lines.append(said if said[-1:] in ".!?…" else said + ".")
    for kind, key in (("condition", "conditions"), ("trait", "traits")):
        if not isinstance(shown.get(key), list) or not any(k == kind for k, _ in named):
            continue
        out = []
        for x in shown[key]:
            tid = x.get("name") if isinstance(x, dict) else x
            mode = named.get((kind, tid), "id")
            if mode is False:
                continue
            if mode == "description":
                d = (ruleset.conditions if kind == "condition" else ruleset.traits).get(tid) or {}
                out.append(d.get("description") or tid)
            elif isinstance(mode, dict):                   # its own text
                out.append(_said_of(ruleset, name, state, [{"text": mode.get("text") or ""}]) or tid)
            else:
                out.append(x)
        shown[key] = out
    return {"state": shown, "lines": lines + stat_lines, "add": add, "replace": replace}


# ---------------------------------------------------------------------------
# "list": characters at the table, each written your way
#   {"type": "list", "of": "friends" | "foes" | "any" | [group ids], "others": true (leave out the one asking),
#    "if": spec (actor = the one listed, target = the one asking), "text": "{name} ({description})", "sep": ", "}
# In "text": {name}, {description} (their sheet's text, as their traits change it, without its last full stop), {group}, {actor.<stat>}, {target…}.
# Nobody fits: "" (so a line that reads it can be left out).
# ---------------------------------------------------------------------------
LIST_OF = catalog.choices_of("list", "of")


def _list_spec(spec, ctx):
    """Characters in play (and map objects, with "of": "objects" / "everything") that fit, each
    written with "text" and joined with "sep"; "as": "names" gives the list of names instead.
    Each one exposes {name}, {description}, {group}, {relation}, {kind}, {traits}, {note}, {owner},
    and on a battle map {distance}, {direction}, {where} and {nearest_foe} (measured from "from":
    the one asking, or "there": where the last plan_move would leave them)."""
    asker = ctx.names.get("actor")
    of = spec.get("of", "any")
    board = ctx.board
    if spec.get("from") == "there" and ctx.there is not None:
        board = ctx.there
    frm = asker if spec.get("from") in (None, "there") else ctx.who(str(ctx.render(str(spec["from"]))))
    rows = []
    if of not in ("objects",):
        for c in LIST_SOURCE(asker) or []:
            name = c.get("name")
            if spec.get("others", True) is not False and name == asker:
                continue
            rel = c.get("relation")
            if of == "friends" and rel != "friend" or of == "foes" and rel != "foe":
                continue
            if isinstance(of, list) and c.get("group") not in of:
                continue
            if spec.get("linked"):              # only those whose link points at the one asking ("my followers")
                to = ctx.who(str(ctx.render(str(spec.get("linked_to") or "actor"))))
                if not isinstance(c.get("state"), dict) or c["state"].get(str(spec["linked"])) != to:
                    continue
            rows.append({"name": name, "state": c.get("state"), "relation": rel or "", "group": c.get("group") or "",
                         "description": (c.get("description") or "").strip().rstrip(".").strip(), "kind": "character",
                         "traits": "", "note": "", "owner": ""})
    if of in ("objects", "everything") and board is not None:
        import units as U
        for o in board.bm.get("objects") or []:
            if spec.get("kind") and not U.is_a(o, spec["kind"]):     # its kind, or one of its traits
                continue
            if spec.get("trait") and spec["trait"] not in (o.get("traits") or []):
                continue
            rows.append({"name": o["name"], "state": None, "relation": "", "group": "", "description": o.get("note") or "",
                         "kind": o.get("kind") or "", "traits": ", ".join(o.get("traits") or []), "note": o.get("note") or "",
                         "owner": _board_more("held", board, frm, o["name"], ctx) if frm and board.has(frm) else ""})
    near = set(board.nearest(frm)) if board is not None and frm and board.has(frm) else set()
    on_map = board is not None and frm and board.has(frm)
    if on_map and any(r["kind"] != "character" for r in rows):
        cap = (ctx.ruleset.data.get("battlemap") or {}).get("capture")
        take, contest = board.stakes(frm, cap.get("range", 1), cap.get("trait")) if isinstance(cap, dict) else ({}, {})
        foe = next(iter(board.nearest(frm, seen=False)), None)
        at = board.foes_at(frm, cap) if isinstance(cap, dict) else {}
        for r in rows:
            if r["kind"] != "character":
                r["contested"] = bool(at.get(r["name"]))
                r["would_take"] = r["name"] in take
                r["contested_by"] = _and_names(contest.get(r["name"]) or [])
                r["hides_you"] = bool(foe) and _hides(board, frm, foe, r["name"])
    seen_only = spec.get("seen") is not None and bool(evaluate(spec["seen"], ctx))
    for r in rows:
        d = board.distance(frm, r["name"]) if board is not None and frm and board.has(frm) and board.area(r["name"]) else None
        r["distance"] = "" if d is None else d
        r["direction"] = _board_more("direction", board, frm, r["name"], ctx) if d is not None else ""
        r["where"] = _where_words(board, frm, r["name"]) if d is not None else ""
        r["nearest_foe"] = r["name"] in near
        r["seen"] = True if board is None or not board.has(r["name"]) or not frm or not board.has(frm) else board.sees(frm, r["name"])
        both = board is not None and frm and board.has(frm) and board.has(r["name"]) and r["kind"] == "character"
        r["sees_you"] = bool(both and board.sees(r["name"], frm))
        r["you_are_closest"] = bool(both and d is not None and frm in board.nearest(r["name"]))     # (as closest_target)
    if on_map and any(r["kind"] != "character" for r in rows):
        import battlemap as Bm
        import grid as G
        g = G.grid_of(board.bm)
        here = {o["name"] for o in Bm.areas_at(board.bm, *board.bm["tokens"][frm])} if frm in board.bm["tokens"] else set()
        import units as U
        names = dict(Bm.TRAIT_WORDS)
        cfg = dict((ctx.ruleset.data.get("battlemap") or {}).get("traits") or {})     # older files: the map's own traits
        for sec in ("traits", "entities"):                 # (as written: the cards' own modifier lists)
            for k, v in (ctx.ruleset.data.get(sec) or {}).items() if isinstance(ctx.ruleset.data.get(sec), dict) else ():
                cfg.setdefault(k, v)
        mine = {str(k): (v or {}).get("name") or k for k, v in cfg.items() if isinstance(v, dict)}
        for r in rows:
            o = next((o for o in board.bm["objects"] if o["name"] == r["name"]), None) if r["kind"] != "character" else None
            if o is None:
                continue
            r["size"] = (f"{len(o['cells'])} {G.unit(g, len(o['cells']))}" if o.get("cells") and len(o["cells"]) > 1
                         else f"{o['w']}×{o['h']}" if not o.get("cells") and o["w"] * o["h"] > 1 else "")
            r["trait_names"] = ", ".join(str(mine[t]).lower() if t in mine else names.get(t, t) for t in o["traits"])
            r["owner_name"] = ctx.ruleset.category_name(U.owner_of(o)) if U.owner_of(o) else ""
            r["you_are_in"] = o["name"] in here
        cards = {str(k): v for k, v in cfg.items() if isinstance(v, dict) and isinstance(v.get("modifiers"), list)} \
            if isinstance(cfg, dict) else {}
        if cards:                                          # the map traits' (or kinds') own "What it does"
            from ruleset import Action
            for r in rows:
                if r["kind"] == "character":
                    continue
                o = next((o for o in board.bm["objects"] if o["name"] == r["name"]), None)
                ids = [t for t in [*(o.get("traits") or []), o.get("kind")] if t in cards] if o else []
                notes = []
                for t in dict.fromkeys(ids):
                    for m in cards[t]["modifiers"]:
                        if not isinstance(m, dict) or m.get("type") != "around" or not m.get("text"):
                            continue
                        rc = ActionContext(ctx.ruleset, Action("around", {}), asker, ctx.states.get("actor"))
                        rc.vars.update(ctx.vars)
                        rc.vars.update({k: v for k, v in r.items() if k != "state"})
                        rc._board = board
                        try:
                            if m.get("if") is not None and not evaluate(m["if"], rc):
                                continue
                            notes.append(str(rc.render(str(m["text"]))).strip())
                        except (RuleError, _Missing):
                            continue
                r["card_notes"] = "; ".join(n for n in notes if n)
                if r["card_notes"]:
                    ctx.card_noted = (getattr(ctx, "card_noted", None) or set()) | {r["name"]}
    for r in rows:
        r.setdefault("card_notes", "")
    if seen_only:
        rows = [r for r in rows if r["seen"]]
    if spec.get("sort") == "map" and board is not None:        # the battle map's own order
        at = {n: i for i, n in enumerate(board.bm.get("tokens") or {})}
        at.update({o["name"]: len(at) + i for i, o in enumerate(board.bm.get("objects") or [])})
        rows.sort(key=lambda r: at.get(r["name"], len(at) + 999))
    if spec.get("sort") == "distance":
        rows.sort(key=lambda r: (r["distance"] == "", r["distance"] if r["distance"] != "" else 0, r["name"]))
    out, names = [], []
    most = None if spec.get("max") is None else int(_num(evaluate(spec["max"], ctx)))
    for r in rows:
        if most is not None and len(names) >= most:
            break
        sub = ActionContext(ctx.ruleset, ctx.action, r["name"], r["state"], asker, ctx.states.get("actor"))
        sub.vars.update(ctx.vars)
        sub.vars.update({k: v for k, v in r.items() if k != "state"})
        sub._board = board if board is not None else ...
        sub.preview, sub.there, sub.goal_look = ctx.preview, ctx.there, ctx.goal_look
        try:
            if spec.get("if") is not None and not evaluate(spec["if"], sub):
                continue
            txt = spec.get("text") or "{name}"
            line = str(sub.render(txt) if isinstance(txt, str) else evaluate(txt, sub) or "").strip()
        except (RuleError, _Missing):
            continue
        names.append(r["name"])
        if line:
            out.append(line)
    if spec.get("as") == "names":
        return names
    sep = str(spec.get("sep", ", "))
    if spec.get("last_sep") is not None and len(out) > 1:
        return sep.join(out[:-1]) + str(spec["last_sep"]) + out[-1]
    return sep.join(out)


def _where_words(board, me, target) -> str:
    """'3 squares north-east', 'next to you (west)', 'its edge is next to you (south)': between the
    nearest bodies (as the Around you list says it)."""
    import battlemap as Bm
    import grid as G
    import units as Un
    bm, g = board.bm, G.grid_of(board.bm)
    mine, area = Un.bodies_of(bm, me), Bm.area_of(bm, target)
    if not mine or not area:
        return ""
    a, b = min(((p, Bm.nearest_in(bm, area, p)) for p in mine), key=lambda t: (G.distance(g, *t), t))
    return Bm.where_text(bm, a, b) if target in bm["tokens"] else Bm.where_area(bm, a, area)


def _and_names(names) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else "".join(names)


def _hides(board, me, foe, thing) -> bool:
    """Does `thing` stand between `me` and `foe` (half of me or more behind it, within 3)?"""
    import grid as G
    g = G.grid_of(board.bm)
    area, foes, mine = {tuple(c) for c in board.area(thing)}, board.area(foe), board.area(me)
    if not area or not foes or not mine:
        return False
    n = 0
    for c in mine:
        src = min(foes, key=lambda o: (G.distance(g, c, o), o))
        n += tuple(c) not in area and any(tuple(q) in area and G.distance(g, c, q) <= 3 for q in G.line(g, c, src)[1:-1])
    return n >= len(mine) / 2
