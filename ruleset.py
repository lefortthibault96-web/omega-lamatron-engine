# ruleset.py — loads and validates a ruleset pack (JSON).
#
# A pack is a folder:  Rulesets/<id>/ruleset.json  (+ optional rules.md)
# Nothing in LAMATRON knows about any specific game system; everything
# system-specific lives in the pack. See Rulesets/FORMAT.md.

import json
import re
from pathlib import Path
from rich.console import Console

import catalog
import modifiers
import units

console = Console()

PACK_FORMAT = "lamatron-ruleset"
SUPPORTED_VERSIONS = {1}

# Spec node types understood by rules_engine.py (the contract with the editor).
from catalog import SPEC_TYPES, check as catalog_check   # every step and value type (catalog.py)
DISARM_DESTINATIONS = {"ground", "actor", "bag"}

PARAM_SOURCES = {"llm", "dm", "sheet"}
PARAM_TYPES = {"text", "number", "bool"}
# The group entity (faction) of a group id, or None: set by the game (mechanics.py).
GROUP_STATE = lambda category: None   # noqa: E731
FIELD_TYPES = {"number", "text", "bool", "link", "list", "map", "derived"}   # derived = calculated
TARGET_MODES = {"none", "optional", "required"}

# Freeform: the built-in "play without a ruleset" mode. It isn't a folder in Rulesets/:
# it is always there, it's the default, and it can't be edited or deleted. It's also
# what the game falls back to when a ruleset is missing or broken.
FREEFORM_ID = "freeform"
FREEFORM_RULES = ("There are no fixed stats. When your character tries something risky or uncertain, "
                  "ask for a roll. The GM chooses the dice and decides what the result means. Higher is "
                  "usually better. Most of the time, just talk and act without rolling.")
FREEFORM_PACK = {
    "format": PACK_FORMAT,
    "version": 1,
    "id": FREEFORM_ID,
    "name": "Freeform",
    "rules_file": "rules.md",
    "sheet": {"fields": {}},
    "actions": {
        "roll": {
            "name": "Ask for a roll",
            "description": "Attempt something risky or uncertain. The GM picks the dice and decides what the result means.",
            "target": "optional",
            "params": {
                "what": {"source": "llm", "description": "What you are attempting, in a few words"},
                "formula": {"source": "dm", "type": "text", "label": "dice",
                            "prompt": "Dice for {actor} \u2014 {what}?", "default": "1d20"},
            },
            "resolve": {"type": "dice_roll", "formula": {"type": "param", "name": "formula"}, "label": "{what}"},
        }
    },
}


def freeform_pack() -> dict:
    """A fresh copy of the built-in Freeform pack (safe to change)."""
    return json.loads(json.dumps(FREEFORM_PACK))


def _self_refs(spec, out=None):
    """Stats a calculated stat reads: every get path "self.<field>…"."""
    out = set() if out is None else out
    if isinstance(spec, dict):
        p = spec.get("path")
        if spec.get("type") == "get" and isinstance(p, str) and p.startswith("self."):
            out.add(p.split(".")[1])
        for v in spec.values():
            _self_refs(v, out)
    elif isinstance(spec, list):
        for v in spec:
            _self_refs(v, out)
    return out


class RulesetError(Exception):
    pass


# Switches per ruleset ("options" in ruleset.json); anything left out has its default.
#   fast_decisions  off (default): every character reasons. On, and once AI packages exist:
#                   characters, groups or folders set to "roll" skip reasoning and roll on
#                   their action table instead.
#   world_map       places, paths and who is where (off: the map is ignored, "Where" is just text)
#   battle_map      grids, distances and moves (off: no battle map at all)
OPTIONS = {"speak_after": False, "results_in_scene": False, "story_results": False, "fast_decisions": False, "world_map": True, "battle_map": True}
LEGACY_OPTIONS = {"reasoning"}          # an early name, ignored


class Action:
    def __init__(self, action_id: str, data: dict):
        self.id = action_id
        self.name = data.get("name", action_id)
        self.description = data.get("description", "")
        self.target = data.get("target", "none")
        self.params = data.get("params", {}) or {}
        self.resolve = data.get("resolve")
        # Optional: when the action can be used at all (a yes/no spec over actor/target),
        # e.g. the target's legs are at least 50% injured. "requires_text" explains it.
        self.requires = data.get("requires")
        self.requires_text = data.get("requires_text", "")
        # Automatic actions are never offered to LLM players: the game runs them
        # itself (e.g. at the start of a turn, see Ruleset.turn_start).
        self.automatic = bool(data.get("automatic"))
        self.raw = data

    def info(self, name, state) -> str:
        """"info": a live fact about the action, for whoever may use it now ("in reach: …"), or ""."""
        if self.raw.get("info") is None:
            return ""
        from rules_engine import value_of
        v = value_of(self._ruleset, self, self.raw["info"], name, state) if getattr(self, "_ruleset", None) else None
        return v.strip() if isinstance(v, str) else ""

    def llm_params(self):
        return {k: v for k, v in self.params.items() if v.get("source", "llm") == "llm"}

    def dm_params(self):
        return {k: v for k, v in self.params.items() if v.get("source") == "dm"}


class Ruleset:
    def __init__(self, data: dict, folder: Path | None = None):
        self.folder = folder
        self.data = data
        self.id = data.get("id") or (folder.name if folder else "unknown")
        self.name = data.get("name", self.id)
        self.version = data.get("version")

        sheet = data.get("sheet", {}) or {}
        self.sheet_fields = sheet.get("fields", {}) or {}
        ents = data.get("entities") if isinstance(data.get("entities"), dict) else {}
        for e in ents.values():                         # the characters' kind holds their stats
            if isinstance(e, dict) and (e.get("for") == "characters" or isinstance(e.get("for"), list) and "characters" in e["for"]) \
                    and isinstance(e.get("stats"), dict):
                self.sheet_fields = e["stats"]
                break
        self.sheet_import = sheet.get("import", []) or []

        # Conditions come and go, traits stay. Both carry a list of typed "modifiers" (modifiers.py);
        # the engine reads them through modifiers.runtime(), whichever form the file uses.
        self.conditions = self._runtime_cards(data.get("conditions"))
        self.traits = self._runtime_cards(data.get("traits"))
        # Entities: the kinds of thing in the game ("character", "terrain", "item"…), all named by the
        # ruleset, none by the engine. A kind is a card every entity of that kind has (its modifiers, moments
        # and reactions work like a trait's), plus the traits it starts with, its stats, whether it takes
        # turns, and which entities are of that kind unless they say otherwise ("for": "characters" /
        # "items" / "map"). An entity names its kind with "kind": "terrain".
        ents = data.get("entities") or {}
        self.entities = self._runtime_cards({k: v for k, v in ents.items() if isinstance(v, dict)}) if isinstance(ents, dict) else {}
        for k, e in list(self.entities.items()):            # a kind isn't named to them or on cards unless it says so
            e = dict(e)
            p = dict(e.get("prompt") or {}) if isinstance(e.get("prompt"), dict) else {}
            p.setdefault("name", False)
            e["prompt"] = p
            e.setdefault("show_on_card", False)
            e.setdefault("in_log", False)
            self.entities[k] = e
        if self.entities:
            self.traits = {**{k: v for k, v in self.entities.items() if k not in (self.traits or {})}, **(self.traits or {})}
        self.tables = data.get("tables", {}) or {}
        self.actions = {aid: Action(aid, a) for aid, a in (data.get("actions", {}) or {}).items()}
        for a in self.actions.values():
            a._ruleset = self
        # Kinds of character, defined by the pack ("hero", "mob"…):
        #   "categories": {"hero": {"name": "Heroes"}, "mob": {"name": "Mobs"}}
        # Sheet fields and actions can say which kinds they're for: "categories": ["hero"]
        # (no list = everyone). A character's kind is stored as "category" in its stats.
        # Items: equipment slots and an item catalog (see items.py)
        slots = data.get("slots") or {}
        self.slots = slots if isinstance(slots, dict) else {}
        its = data.get("items") or {}
        self.items = {k: modifiers.runtime_item(v) for k, v in its.items()} if isinstance(its, dict) else {}
        self._card_rules()
        # Rolls made automatically at the start of a character's turn:
        #   "turn_start": [{"kinds": ["mob"], "action": "charm_check", "against": "main"}]
        ts = data.get("turn_start") or []
        self.turn_start = [h for h in ts if isinstance(h, dict)] if isinstance(ts, list) else []
        cats = data.get("categories") or {}
        self.categories = cats if isinstance(cats, dict) else {}
        self._sides = self._find_sides()
        opts = data.get("options") if isinstance(data.get("options"), dict) else {}
        self.options = {k: (opts[k] if isinstance(opts.get(k), bool) else d) for k, d in OPTIONS.items()}
        # Shared calculations, defined once and used by actions:
        #   "formulas": {"modifier": {"inputs": ["score"], "body": {...spec...}}}
        self.formulas = data.get("formulas", {}) or {}
        # Modifiers (on conditions, traits, items) apply by name, automatically:
        #   named like a number stat ("strength": -2)   → that stat, wherever it's read
        #   named like a value an action works out ("total_damage": 2, from total_damage = …)
        #                                                → added when it's worked out, for the one acting
        # …unless the ruleset adds that name up itself somewhere with modifier_total / bonus().
        self.manual_mod_keys, self.manual_mod_dynamic = set(), False

        def _scan(n):
            if isinstance(n, dict):
                if n.get("type") == "modifier_total" and isinstance(n.get("key"), str):
                    if "{" in n["key"]:
                        self.manual_mod_dynamic = True       # e.g. bonus(actor, "{ability}"): stats are added by hand
                    else:
                        self.manual_mod_keys.add(n["key"].lower())
                for v in n.values():
                    _scan(v)
            elif isinstance(n, list):
                for v in n:
                    _scan(v)
        _scan(data)

        self.rules_text = ""
        rules_file = data.get("rules_file")
        if folder and rules_file:
            p = folder / rules_file
            if p.exists():
                self.rules_text = p.read_text(encoding="utf-8").strip()
        if not self.rules_text and self.id == FREEFORM_ID:
            self.rules_text = FREEFORM_RULES

    def auto_mod(self, key, is_stat) -> bool:
        """Do modifiers called `key` apply by themselves (see above)?"""
        k = str(key).lower()
        return k not in self.manual_mod_keys and not (is_stat and self.manual_mod_dynamic)

    # ------------------------------------------------------------------
    @property
    def has_mechanics(self) -> bool:
        return bool(self.actions)

    # -- categories --------------------------------------------------------
    @property
    def default_category(self):
        return next(iter(self.categories), None)

    def default_kind(self, where="characters") -> str | None:
        """The kind of entity stored there ("characters", "items", "map") when it doesn't name one."""
        for k, e in self.entities.items():
            f = e.get("for")
            if f == where or isinstance(f, list) and where in f:
                return k
        return None

    def kind_of(self, state, where="characters") -> str | None:
        k = state.get("kind") if isinstance(state, dict) else None
        return k if k in self.entities else self.default_kind(where)

    def traits_of(self, state, where="characters") -> list:
        """The traits someone has: their own, then their kind and the traits their kind starts with,
        then the traits of the group entity (faction) they belong to (not its kind)."""
        own = [x.get("name") if isinstance(x, dict) else x for x in ((state or {}).get("traits") or [])] if isinstance(state, dict) else []
        k = self.kind_of(state, where) if self.entities else None
        low = {str(x).lower() for x in own}
        extra = ([k] + [t for t in (self.entities[k].get("traits") or []) if isinstance(t, str)]) if k else []
        out = own + [t for t in extra if str(t).lower() not in low and not low.add(str(t).lower())]
        if where == "characters" and isinstance(state, dict) and not self.is_group(state):
            fs = GROUP_STATE(self.category_of(state))
            if isinstance(fs, dict) and fs is not state:
                gk = self.kind_of(fs)
                out += [t for t in self.traits_of(fs) if t != gk and str(t).lower() not in low and not low.add(str(t).lower())]
        return out

    def is_group(self, state) -> bool:
        """A group entity (a faction, a side, a party): its kind says "group": true."""
        k = self.kind_of(state) if self.entities and isinstance(state, dict) else None
        return bool(k and self.entities[k].get("is_group"))

    def takes_turns(self, state) -> bool:
        k = self.kind_of(state) if self.entities else None
        return not k or self.entities[k].get("turns", True) is not False

    def category_of(self, state) -> str | None:
        """The character's kind; unknown or missing → the first one."""
        if not self.categories:
            return None
        c = state.get("category") if isinstance(state, dict) else None
        return c if c in self.categories else self.default_category

    def kind_for_folder(self, folder) -> str | None:
        """The group tied to a character folder ("folder": "Mobs" on the group), or None."""
        low = str(folder or "").strip().lower()
        if not low:
            return None
        return next((k for k, e in self.categories.items()
                     if isinstance(e, dict) and str(e.get("folder") or "").lower() == low), None)

    def starting_kind(self, folder) -> str | None:
        """The group a sheet from `folder` starts in: the one tied to it, else the first."""
        return self.kind_for_folder(folder) or self.default_category

    def folder_of_kind(self, kind) -> str | None:
        e = self.categories.get(kind) if kind else None
        f = e.get("folder") if isinstance(e, dict) else None
        return f if isinstance(f, str) and f.strip() else None

    def category_name(self, cat) -> str:
        """A group's name; for a side of several groups ("red+red_reserve"), their names joined."""
        entry = self.categories.get(cat) if cat else None
        if entry is None and isinstance(cat, str) and "+" in cat:
            return " & ".join(self.category_name(c) for c in cat.split("+"))
        return (entry or {}).get("name") or cat or ""

    # -- sides: a group and its allies ----------------------------------------
    # "categories": {"red": {"allies": ["red_reserve"]}, ...}: allies are friends, everywhere
    # (aim, targets, warnings, goals, objectives). Allies of allies are allies too. A side's
    # key is its group's id when it has no allies, else its groups' ids joined with "+".
    def _find_sides(self) -> dict:
        order = list(self.categories)
        parent = {g: g for g in order}

        def root(g):
            while parent[g] != g:
                parent[g] = parent[parent[g]]
                g = parent[g]
            return g
        for g, e in self.categories.items():
            for a in (e.get("allies") if isinstance(e, dict) and isinstance(e.get("allies"), list) else []):
                if a in parent and a != g:
                    parent[root(a)] = root(g)
        members = {}
        for g in order:
            members.setdefault(root(g), []).append(g)
        return {g: "+".join(ms) for ms in members.values() for g in ms}

    def side_of_group(self, group) -> str | None:
        """The side a group plays on (see above); None without groups."""
        if group is None:
            return None
        return self._sides.get(group, group)

    def same_side(self, a, b) -> bool:
        """Are these two groups friends (the same group, or allies)?"""
        return a is not None and b is not None and (a == b or self.side_of_group(a) == self.side_of_group(b))

    def allies_of(self, group) -> list[str]:
        """The other groups on the same side, in the ruleset's order."""
        side = self.side_of_group(group)
        return [g for g in self.categories if g != group and self._sides.get(g) == side]

    @staticmethod
    def _for(entry_cats, category) -> bool:
        return not entry_cats or category is None or category in entry_cats

    def fields_for(self, category=None) -> dict:
        if not self.categories:
            return self.sheet_fields
        category = category or self.default_category
        return {k: f for k, f in self.sheet_fields.items()
                if self._for((f or {}).get("categories") if isinstance(f, dict) else None, category)}

    def actions_for(self, category=None) -> dict:
        if not self.categories:
            return self.actions
        category = category or self.default_category
        return {k: a for k, a in self.actions.items() if self._for(a.raw.get("categories"), category)}

    def default_state(self, category=None) -> dict:
        state = {}
        if self.categories:
            category = category if category in self.categories else self.default_category
            state["category"] = category
        for field, fdef in self.fields_for(category).items():
            if "default" in fdef:
                state[field] = json.loads(json.dumps(fdef["default"]))  # deep copy
        state.setdefault("conditions", [])
        if self.traits:
            state.setdefault("traits", [])
        if self.items or self.slots:
            state.setdefault("items", {})
        return state

    def _card_rules(self):
        """What cards set and which actions they grant or forbid ("set" / "actions" modifiers):
        set_names for the reads, and each action's requirement widened with the cards' say."""
        self.set_names = set()
        grants, forbids = {}, {}
        for kind, cat in (("condition", self.conditions), ("trait", self.traits), ("wears", self.items)):
            for cid, d in (cat or {}).items():
                if not isinstance(d, dict):
                    continue
                self.set_names.update((d.get("sets") or {}).keys())
                for r in d.get("action_rules") or []:
                    for aid in r.get("grants") or []:
                        grants.setdefault(aid, []).append((kind, cid, d.get("name") or cid))
                    for aid in r.get("forbids") or []:
                        forbids.setdefault(aid, []).append((kind, cid, d.get("name") or cid))
        has = lambda k, c: {"type": "has", "target": "actor", "kind": k, "name": c}      # noqa: E731
        for aid, a in self.actions.items():
            self._target_rules(a)
            a.requires, a.requires_text = a.raw.get("requires"), a.raw.get("requires_text", "")
            gate, why = [], []
            if aid in grants:
                gate.append({"type": "logic", "op": "or", "args": [has(k, c) for k, c, _ in grants[aid]]})
                why.append("to have " + " or ".join(n for _, _, n in grants[aid]))
            for k, c, n in forbids.get(aid, []):
                gate.append({"type": "logic", "op": "not", "args": [has(k, c)]})
                why.append(f"not to have {n}")
            if not gate:
                continue
            a.requires = {"type": "logic", "op": "and", "args": gate + ([a.requires] if a.requires is not None else [])}
            if not a.requires_text:
                a.requires_text = ", ".join(why)

    @staticmethod
    def _target_rules(a):
        """Who it's aimed at and how far, written as conditions in "Only available when" (requires):
        target_is("foes"/"friends"/a group/"nearest") and target.distance <= …, each one of the plain "and"
        list. They're lifted out into the action's aim, range and nearest, which the battle map, goals and
        warnings read; the rest stays the requirement."""
        req = a.raw.get("requires")
        if not isinstance(req, dict):
            return
        parts = req["args"] if req.get("type") == "logic" and req.get("op", "and") == "and" else [req]
        keep, aim, rng, near = [], [], None, False
        for c in parts:
            if (isinstance(c, dict) and c.get("type") == "logic" and c.get("op") == "or" and c.get("args")
                    and all(isinstance(x, dict) and x.get("type") == "target_is" and x.get("what") != "nearest" for x in c["args"])):
                aim += [str(x.get("what", "foes")) for x in c["args"]]          # one of several groups
            elif isinstance(c, dict) and c.get("type") == "target_is":
                w = str(c.get("what", "foes"))
                if w == "nearest":
                    near = True
                else:
                    aim.append(w)
            elif (isinstance(c, dict) and c.get("type") == "condition" and c.get("op") == "<=" and rng is None
                  and c.get("left") == {"type": "get", "path": "target.distance"}):
                rng = c.get("right")
            else:
                keep.append(c)
        if not aim and rng is None and not near:
            return
        raw = dict(a.raw)
        if aim:
            raw["aim"] = aim[0] if len(aim) == 1 and aim[0] in ("foes", "friends", "any") else aim
        if rng is not None:
            raw["range"] = rng
        if near:
            raw["nearest"] = True
        raw["requires"] = None if not keep else keep[0] if len(keep) == 1 else {"type": "logic", "op": "and", "args": keep}
        a.raw = raw
        a.requires = raw["requires"]

    @staticmethod
    def _runtime_cards(cards):
        if not isinstance(cards, dict):
            return cards or {}
        return {k: modifiers.runtime(v) for k, v in cards.items()}

    def _validate_card_list(self, kind, name, entry, problems):
        """A card written the new way: its typed modifiers and its event steps."""
        where = f"{'map trait' if kind == 'map traits' else kind[:-1]} {name}"
        asks = entry.get("asks") if isinstance(entry, dict) else None
        if asks is not None:                       # questions to whoever has it ("how is it captured?")
            if not isinstance(asks, list):
                problems.append(f"{where}: asks must be a list")
            for i, q in enumerate(asks if isinstance(asks, list) else []):
                if not isinstance(q, dict) or not re.fullmatch(r"[A-Za-z_]\w*", str(q.get("name") or "")):
                    problems.append(f"{where}, question {i + 1}: needs a name (letters, digits, _)")
                elif "choices" in q and not (isinstance(q["choices"], list) and all(isinstance(c, list) and len(c) == 2 for c in q["choices"])):
                    problems.append(f"{where}, question {q['name']}: choices are [value, words] pairs")
        for i, m in enumerate(modifiers.listing(entry) if modifiers._is_list_form(entry) else []):
            w = f"{where}, modifier {i + 1}"
            before = len(problems)
            catalog.check_modifier(m, w, problems, kind)
            if len(problems) > before:
                continue
            for k in ("value", "if"):
                if isinstance(m.get(k), dict):
                    self._validate_spec(m[k], w, problems)
            if m["type"] in ("reads", "hide") and m.get("stat") not in self.sheet_fields:
                problems.append(f"{w}: no sheet field {m.get('stat')!r}")
            if m["type"] == "reads":
                self._validate_prompt_how(w, m.get("as", False), problems)
            if m["type"] in ("describe", "replace_description", "use_prompt"):
                pid = m.get("prompt")
                ok = set(self.data.get("prompts") or {}) | ({"*", "turn"} if m["type"] != "use_prompt" else set())
                if pid not in (None, "") and pid not in ok:
                    problems.append(f"{w}: no prompt {pid!r}")
            if m["type"] in ("actions", "allows", "forbids"):
                for k in (("grants", "forbids") if m["type"] == "actions" else ("actions",)):
                    v = m.get(k) or []
                    if not isinstance(v, list):
                        problems.append(f"{w}: {k} must be a list of action ids")
                        continue
                    for aid in v:
                        if aid not in self.actions:
                            problems.append(f"{w}: no action {aid!r}")
        on = entry.get("on") if isinstance(entry, dict) else None
        if on is not None:
            if not isinstance(on, dict):
                problems.append(f"{where}: \"on\" must be {{event: [steps]}}")
            else:
                for ev, steps in on.items():
                    if ev not in catalog.EVENTS:
                        problems.append(f"{where}: no event {ev!r} (one of {', '.join(catalog.EVENTS)})")
                    elif not isinstance(steps, list):
                        problems.append(f"{where}: {ev} must be a list of steps")
                    else:
                        self._validate_spec(steps, f"{where} ({catalog.EVENTS[ev]})", problems)

    def modifier_keys(self) -> list[str]:
        keys = []
        entries = list(self.conditions.values()) + list(self.traits.values())
        for it in self.items.values():
            if isinstance(it, dict):
                entries.append(it)
                entries += [s for s in (it.get("states") or []) if isinstance(s, dict)]
        for entry in entries:
            for k in ((entry or {}).get("modifiers") or {}) if isinstance(entry, dict) else {}:
                if k not in keys:
                    keys.append(k)
        return keys

    def quiet(self) -> set:
        """Fields and conditions left out of the roll lines ("in_log": false), and "activate" when
        the results are written in the scene anyway."""
        out = {k for src in (self.sheet_fields, self.conditions) for k, v in src.items()
               if isinstance(v, dict) and v.get("in_log") is False}
        return out | ({"activate"} if out else set())

    def actions_prompt_text(self, choices_by_action: dict | None = None,
                            targets_by_action: dict | None = None, infos: dict | None = None) -> str:
        """Human-readable action list for prompts."""
        lines, told, aims = [], {}, {}
        for a in self.actions.values():
            if choices_by_action is not None and a.id not in choices_by_action:
                continue          # not available to this kind of character
            line = f"- {a.id}: {a.name} — {a.description}"
            if a.target == "required":
                line += " (needs a target)"
            elif a.target == "optional":
                line += " (target optional)"
            valid = (targets_by_action or {}).get(a.id)
            same = ""
            if valid:
                first = aims.setdefault(tuple(valid), a.name)      # (the same list is written once)
                same = "" if first == a.name or len(valid) < 2 else first
                line += f" — targets now: {', '.join(valid)}" if not same else f" — targets now: the same as for {first}"
            if (infos or {}).get(a.id):
                line += f" — right now: {infos[a.id]}"
            if "action_line" in (self.data.get("formulas") or {}):
                from rules_engine import text_formula
                line = "- " + text_formula(self, "action_line", line[2:], {
                    "id": a.id, "name": a.name, "description": a.description, "target": a.target,
                    "targets": ", ".join(valid or []), "same_as": same, "right_now": (infos or {}).get(a.id) or ""}, a)
            lines.append(line)
            for pname, pdef in a.llm_params().items():
                desc = pdef.get("description", "")
                choices = (choices_by_action or {}).get(a.id, {}).get(pname)
                if choices_by_action is not None and pname not in (choices_by_action.get(a.id) or {}):
                    continue                               # asked on its own (an order), or nothing to ask
                ch = f" — one of: {', '.join(map(str, choices))}" if choices else ""
                facts = getattr(choices, "facts", None)
                if facts:                                  # what would come of each
                    ch = " — one of:" + "".join(f"\n        {c}: {facts.get(c, '')}" for c in choices)
                elif choices and len(choices) > 12:          # a long list is written once (shorter prompts)
                    first = told.setdefault(tuple(map(str, choices)), a.id)
                    if first != a.id:
                        ch = f" — the same choices as for {first}"
                lines.append(f"    • {pname}: {desc}{ch}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def _validate_prompt_how(self, where, how, problems):
        """A field's "prompt": true/false, a list of {"if", "text"} bands, or a calculation giving a text."""
        if isinstance(how, bool):
            return
        if isinstance(how, list):
            for i, b in enumerate(how):
                if not isinstance(b, dict) or not isinstance(b.get("text"), str) or any(k not in ("if", "text") for k in b):
                    problems.append(f'{where}: each band is {{"if": condition, "text": "…"}} (band {i + 1})')
                elif b.get("if") is not None:
                    self._validate_spec(b["if"], f"{where}, band {i + 1}", problems)
            return
        if isinstance(how, dict):
            self._validate_spec(how, where, problems)
            return
        problems.append(f"{where}: true, false, a list of bands or a calculation")

    def _unset_settings(self) -> list[str]:
        """A trait that needs a setting where it's given ("Objective: how is it captured?") must have one:
        on an entity kind that starts with it, and on each thing a battle places with it."""
        cards = {**(self.data.get("traits") or {}), **(self.data.get("entities") or {})}
        def asks(t):
            c = cards.get(t)
            return [q for q in (c.get("asks") or []) if isinstance(q, dict) and q.get("name") and "default" not in q] if isinstance(c, dict) else []
        def check(where, traits, tv, extra=None):
            out = []
            for t in traits or []:
                have = {**((extra or {}).get(t) or {}), **(((tv or {}) if isinstance(tv, dict) else {}).get(t) or {})}
                for q in asks(t):
                    if have.get(q["name"]) is None:
                        name = (cards.get(t) or {}).get("name") or t
                        out.append(f"{where}: {name} needs a setting ({q.get('label') or q['name']})")
            return out
        problems = []
        ents = self.data.get("entities") if isinstance(self.data.get("entities"), dict) else {}
        for k, e in ents.items():
            if isinstance(e, dict):
                problems += check(f"entity {k}", e.get("traits"), e.get("trait_values"))
        for bid, b in (self.data.get("battles") or {}).items() if isinstance(self.data.get("battles"), dict) else ():
            for o in (b.get("objects") or []) if isinstance(b, dict) else []:
                if isinstance(o, dict):
                    kc = ents.get(o.get("kind")) if isinstance(ents.get(o.get("kind")), dict) else {}
                    problems += check(f"battle {bid}, {o.get('name') or 'an object'}", o.get("traits"), o.get("trait_values"), kc.get("trait_values"))
        return problems

    def validate(self) -> list[str]:
        """Return a list of problems (empty = OK). Never raises."""
        problems = []
        if self.data.get("format") != PACK_FORMAT:
            problems.append(f'"format" should be "{PACK_FORMAT}"')
        if self.version not in SUPPORTED_VERSIONS:
            problems.append(f"unsupported version {self.version!r} (supported: {sorted(SUPPORTED_VERSIONS)})")

        for aid, a in self.actions.items():
            if a.target not in TARGET_MODES:
                problems.append(f"action {aid}: target must be one of {sorted(TARGET_MODES)}")
            for pname, pdef in a.params.items():
                if not isinstance(pdef, dict):
                    problems.append(f"action {aid}: param {pname} must be an object")
                    continue
                src = pdef.get("source", "llm")
                if src not in PARAM_SOURCES:
                    problems.append(f"action {aid}: param {pname} has unknown source {src!r}")
                if src == "sheet":
                    sp = pdef.get("path")
                    if not isinstance(sp, str) or not sp.strip():
                        problems.append(f"action {aid}: param {pname} reads the sheet but has no 'path'")
                    elif sp.split(".", 1)[0] not in ("actor", "target"):
                        problems.append(f"action {aid}: param {pname} path must start with actor. or target.")
                if pdef.get("type", "text") not in PARAM_TYPES:
                    problems.append(f"action {aid}: param {pname} type must be one of {sorted(PARAM_TYPES)}")
                ch = pdef.get("choices")
                if ch is not None and not (isinstance(ch, list) or (
                        isinstance(ch, dict) and (len(ch) == 1 or ch.get("goals")) and
                        (ch.get("moves") is True or ch.get("goals") or ch.get("avoid") or ch.get("orders_for") in ("actor", "target") or isinstance(ch.get("keys_of", ch.get("list_at")), str)))):
                    problems.append(f"action {aid}: param {pname} choices must be a list, "
                                    '{"keys_of": "<path>"}, {"list_at": "<path>"} or {"moves": true}')
                if isinstance(ch, dict) and ch.get("avoid"):
                    about = (a.params.get(ch["avoid"]) or {}).get("choices")
                    if not isinstance(about, dict) or not (about.get("goals") or about.get("orders_for")):
                        problems.append(f"action {aid}: param {pname}: avoid must name the parameter with the goals (or the order)")
                if isinstance(ch, dict) and ch.get("goals"):
                    import goals
                    goals.validate_choices(self, f"action {aid}: param {pname}", ch, problems, a)
            for k in ("must", "anyway", "who"):
                if isinstance(a.raw.get(k), dict):
                    self._validate_spec(a.raw[k], f"action {aid}: {k}", problems)
            for k, v in (a.raw.get("prompts") or {}).items() if isinstance(a.raw.get("prompts"), dict) else []:
                if v and v not in (self.data.get("prompts") or {}):
                    problems.append(f"action {aid}: no prompt {v!r} (for its {k})")
            if a.raw.get("info") is not None:
                self._validate_spec(a.raw["info"], f"action {aid} (shown live)", problems)
            if isinstance(a.raw.get("order_note"), dict):
                self._validate_spec(a.raw["order_note"], f"action {aid} (order_note)", problems)
            if a.requires is not None:
                self._validate_spec(a.requires, f"action {aid} (only available when)", problems)
            tg = a.raw.get("tags")
            if tg is not None and (not isinstance(tg, list) or not all(isinstance(t, str) and t.strip() for t in tg)):
                problems.append(f"action {aid}: tags must be a list of words (aggressive, melee…)")
            if a.raw.get("target_weight") is not None:
                if isinstance(a.raw["target_weight"], bool):
                    problems.append(f"action {aid}: target_weight must be a number or a calculation, not yes/no")
                else:
                    self._validate_spec(a.raw["target_weight"], f"action {aid} (target weight)", problems)
            rg = a.raw.get("range")
            if isinstance(rg, dict):
                self._validate_spec(rg, f"action {aid} (range)", problems)
            elif rg is not None and (isinstance(rg, bool) or not isinstance(rg, (int, float)) or rg < 0):
                problems.append(f"action {aid}: range must be a number of squares (0 or more) or a calculation over actor")
            nr = a.raw.get("nearest")
            if isinstance(nr, dict):
                self._validate_spec(nr, f"action {aid} (nearest)", problems)
            elif nr is not None and not isinstance(nr, bool):
                problems.append(f"action {aid}: nearest must be yes/no, or a yes/no calculation over actor")
            aim = a.raw.get("aim")
            if isinstance(aim, list):
                if not aim or not all(isinstance(g, str) for g in aim):
                    problems.append(f"action {aid}: aim must be any, foes, friends or a list of groups")
                else:
                    problems += [f"action {aid}: aim names no group {g!r}" for g in aim if g not in self.categories]
            elif aim is not None and aim not in ("any", "foes", "friends"):
                problems.append(f"action {aid}: aim must be any, foes, friends or a list of groups")
            if isinstance(a.raw.get("target_info"), (dict, list)):
                self._validate_spec(a.raw["target_info"], f"action {aid}: target_info", problems)
            elif a.raw.get("target_info") is not None and not isinstance(a.raw["target_info"], str):
                problems.append(f"action {aid}: target_info must be text, like \"{{target.hp}} hp\"")
            if a.raw.get("weight") is not None:
                if isinstance(a.raw["weight"], bool):
                    problems.append(f"action {aid}: weight must be a number or a calculation, not yes/no")
                else:
                    self._validate_spec(a.raw["weight"], f"action {aid} (weight)", problems)
            if a.resolve is None:
                problems.append(f"action {aid}: missing 'resolve'")
            else:
                self._validate_spec(a.resolve, f"action {aid}", problems)

        for kind in ("conditions", "traits"):
            for name, entry in (self.data.get(kind) or {}).items() if isinstance(self.data.get(kind), dict) else []:
                self._validate_card_list(kind, name, entry, problems)
        ents = self.data.get("entities")
        if ents is not None and not isinstance(ents, dict):
            problems.append("entities must be a list of kinds by id")
        for kid, e in (ents or {}).items() if isinstance(ents, dict) else []:
            w = f"entity kind {kid}"
            if not isinstance(e, dict):
                problems.append(f"{w} must be a block"); continue
            if kid in (self.data.get("traits") or {}) or kid in (self.data.get("conditions") or {}):
                problems.append(f"{w}: a trait or condition has the same id; rename one")
            f = e.get("for")
            for x in (f if isinstance(f, list) else [f] if f is not None else []):
                if x not in ("characters", "items", "map"):
                    problems.append(f"{w}: 'for' is characters, items or map, not {x!r}")
            for t in e.get("traits") or []:
                if t not in (self.data.get("traits") or {}):
                    problems.append(f"{w}: unknown trait {t!r}")
            if "turns" in e and not isinstance(e["turns"], bool):
                problems.append(f"{w}: turns is true or false")
            if modifiers._is_list_form(e):
                self._validate_card_list("entities", kid, e, problems)
        for where in ("characters",):           # (its stats are the character sheet; items and the map may have several kinds)
            n = [k for k, e in (ents or {}).items() if isinstance(e, dict) and not e.get("is_group") and (e.get("for") == where or isinstance(e.get("for"), list) and where in e["for"])] if isinstance(ents, dict) else []
            if len(n) > 1:
                problems.append(f"entities: only one kind can be for {where}: its stats are the character sheet ({', '.join(n)})")
        for fid, f in self.sheet_fields.items() if isinstance(self.sheet_fields, dict) else []:
            if isinstance(f, dict) and "modifiers" in f:          # a stat's own "What it does" list
                if not isinstance(f["modifiers"], list):
                    problems.append(f"stat {fid}: modifiers must be a list")
                else:
                    self._validate_card_list("stats", fid, {"modifiers": f["modifiers"]}, problems)
        mt = (self.data.get("battlemap") or {}).get("traits") if isinstance(self.data.get("battlemap"), dict) else None
        for tid, t in mt.items() if isinstance(mt, dict) else []:
            if isinstance(t, dict) and "modifiers" in t:          # a map trait's (or kind's) own "What it does"
                self._validate_card_list("map traits", tid, {"modifiers": t["modifiers"]}, problems)
        for iid, it in (self.data.get("items") or {}).items() if isinstance(self.data.get("items"), dict) else []:
            for h in [it] + [s for s in ((it or {}).get("states") or []) if isinstance(s, dict)] if isinstance(it, dict) else []:
                self._validate_card_list("items", iid, h, problems)
        for label, cards in (("condition", self.conditions), ("trait", self.traits)):
            if not isinstance(cards, dict):
                problems.append(f"{label}s must be an object")
                continue
            for name, entry in cards.items():
                if entry is None:
                    continue
                if not isinstance(entry, dict):
                    problems.append(f"{label} {name} must be an object")
                    continue
                if label == "trait" and entry.get("group") is not None:
                    problems += units.validate_group(f"trait {name}", entry["group"])
                    if isinstance(entry["group"], dict) and entry["group"].get("count") \
                            and entry["group"]["count"] not in self.sheet_fields:
                        problems.append(f"trait {name}: the group counts its bodies with "
                                        f"{entry['group']['count']!r}, which isn't a stat")
                mods = entry.get("modifiers")
                if mods is None:
                    continue
                if not isinstance(mods, dict):
                    problems.append(f"{label} {name}: modifiers must be name → value")
                    continue
                for key, val in mods.items():
                    self._validate_mod(f"{label} {name}", key, val, problems)

        for name, fdef in self.formulas.items():
            if not isinstance(fdef, dict):
                problems.append(f"formula {name} must be an object")
                continue
            inputs = fdef.get("inputs", [])
            if not isinstance(inputs, list) or not all(isinstance(i, str) and i for i in inputs):
                problems.append(f"formula {name}: inputs must be a list of names")
            if fdef.get("body") is None:
                problems.append(f"formula {name}: missing its calculation ('body')")
            else:
                self._validate_spec(fdef["body"], f"formula {name}", problems)

        if self.data.get("strength") is not None:
            if isinstance(self.data["strength"], bool):
                problems.append("strength must be a number or a calculation over target, not yes/no")
            else:
                self._validate_spec(self.data["strength"], "strength (for AI packages)", problems)
        bmc = self.data.get("battlemap")
        if bmc is not None and not isinstance(bmc, dict):
            problems.append('battlemap must be an object, like {"speed": 6}')
        elif bmc:
            sp = bmc.get("speed")
            if isinstance(sp, str) and sp.strip() and sp.strip() not in self.sheet_fields:
                problems.append(f"battlemap: speed names no stat {sp!r}")
            if isinstance(sp, (str, dict)):
                if isinstance(sp, dict):
                    self._validate_spec(sp, "battlemap: speed", problems)
                sp = 6                                   # (checked above)
            if sp is not None and (isinstance(sp, bool) or not isinstance(sp, (int, float)) or sp <= 0):
                problems.append("battlemap: speed must be a number of squares per move")
            mt = bmc.get("traits")
            if mt is not None and (not isinstance(mt, dict) or not all(
                    re.fullmatch(r"[a-z0-9_]+", str(k)) and isinstance(v, dict) for k, v in mt.items())):
                problems.append('battlemap: traits must be {"id": {"name": "…"}}, ids in lowercase')
            cap = bmc.get("capture")
            if cap is not None and (not isinstance(cap, dict) or isinstance(cap.get("range", 1), bool)
                                    or not isinstance(cap.get("range", 1), (int, float))):
                problems.append('battlemap: capture must be {"range": squares, "trait": "…"}')
            elif cap and cap.get("when", "turn") not in ("turn", "move"):
                problems.append('battlemap: capture when must be "turn" (where everyone stands after a go) or "move" (each time a move ends)')
            elif cap and cap.get("says") is not None and (not isinstance(cap["says"], dict) or set(cap["says"]) - {"take", "contest"}
                                                          or not all(isinstance(v, str) for v in cap["says"].values())):
                problems.append('battlemap: capture says must be {"take": "… {objects}", "contest": "… {objects} … {foes}"}')
            elif cap and cap.get("trait") and cap["trait"] not in self.traits:
                problems.append(f"battlemap: capture names an unknown trait {cap['trait']!r}")
            problems += [f"battlemap: unknown entry {k!r}" for k in bmc if k not in ("speed", "traits", "capture", "goals", "avoid", "threats", "warnings", "words", "around")]
        opts = self.data.get("options")
        if opts is not None and (not isinstance(opts, dict) or any(
                k not in OPTIONS and k not in LEGACY_OPTIONS or not isinstance(v, bool) for k, v in opts.items())):
            problems.append("options must be {" + ", ".join(f'"{k}": true/false' for k in OPTIONS) + "}")
        hrs = self.data.get("house_rules")
        if hrs is not None and not isinstance(hrs, dict):
            problems.append("house_rules must be an object: id → {name, value, choices}")
        for hid, hr in (hrs or {}).items() if isinstance(hrs, dict) else []:
            if not isinstance(hr, dict) or not isinstance(hr.get("choices"), dict) or not hr["choices"]:
                problems.append(f"house rule {hid}: needs choices (value → what it means)")
            elif hr.get("value") is not None and str(hr["value"]) not in map(str, hr["choices"]):
                problems.append(f"house rule {hid}: {hr['value']!r} isn't one of its choices")
        for cid, c in (self.categories or {}).items():
            if isinstance(c, dict) and c.get("player") not in (None, "you", "ai"):
                problems.append(f"group {cid}: player must be you or ai")
            al = c.get("allies") if isinstance(c, dict) else None
            if al is not None:
                if not isinstance(al, list):
                    problems.append(f"group {cid}: allies must be a list of group ids")
                else:
                    problems += [f"group {cid}: no group {a!r} to be allies with" for a in al if a not in self.categories]
                    if cid in al:
                        problems.append(f"group {cid}: a group is always its own friend, leave it out of its allies")
        w = self.data.get("weights")
        if w is not None and (not isinstance(w, dict) or any(
                k not in ("default", "talk", "move") or isinstance(v, bool) or not isinstance(v, (int, float))
                for k, v in w.items())):
            problems.append('weights must be {"default": number, "talk": number, "move": number}')
        if not isinstance(self.data.get("categories") or {}, dict):
            problems.append("categories must be an object: id → {name}")
        known = set(self.categories)

        def check_cats(where, cats):
            if cats is None:
                return
            if not isinstance(cats, list):
                problems.append(f"{where}: categories must be a list")
            elif not known:
                problems.append(f"{where}: limited to {', '.join(map(str, cats))} but the ruleset has no categories")
            else:
                for c in cats:
                    if c not in known:
                        problems.append(f"{where}: unknown category {c!r}")

        for aid, a in self.actions.items():
            check_cats(f"action {aid}", a.raw.get("categories"))
        if not isinstance(self.data.get("turn_start") or [], list):
            problems.append("turn_start must be a list")
        for i, h in enumerate(self.turn_start, 1):
            where = f"start-of-turn roll {i}"
            if h.get("action") not in self.actions:
                problems.append(f"{where}: unknown action {h.get('action')!r}")
            check_cats(where, h.get("kinds"))
            ag = h.get("against")
            if ag and ag not in ("none",) and ag not in known:
                problems.append(f"{where}: unknown kind {ag!r} to roll against")
        for word in ("items",):
            if word in self.sheet_fields and (self.items or self.slots):
                problems.append(f"sheet field {word!r} is reserved when the ruleset has items")
        if not isinstance(self.data.get("slots") or {}, dict):
            problems.append("slots must be an object: id → {name}")
        if not isinstance(self.data.get("items") or {}, dict):
            problems.append("items must be an object: id → item")

        def check_mods(where, mods):
            if mods is None:
                return
            if not isinstance(mods, dict):
                problems.append(f"{where}: modifiers must be name → value")
                return
            for key, val in mods.items():
                self._validate_mod(where, key, val, problems)

        for iid, it in self.items.items():
            where = f"item {iid}"
            if not isinstance(it, dict):
                problems.append(f"{where} must be an object")
                continue
            if it.get("slot") and self.slots and it["slot"] not in self.slots:
                problems.append(f"{where}: unknown slot {it['slot']!r}")
            if it.get("stats") is not None and not isinstance(it.get("stats"), dict):
                problems.append(f"{where}: stats must be name → value")
            check_mods(where, it.get("modifiers"))
            if it.get("who") is not None:
                self._validate_spec(it["who"], f"{where}, who can use it", problems)
            if it.get("who_text") is not None and not isinstance(it["who_text"], str):
                problems.append(f"{where}: who_text must be text")
        if "category" in self.sheet_fields:
            problems.append("sheet field 'category' is reserved (it holds the character's kind)")

        for fname, fdef in self.sheet_fields.items():
            if isinstance(fdef, dict):
                check_cats(f"sheet field {fname}", fdef.get("categories"))
            if not isinstance(fdef, dict):
                problems.append(f"sheet field {fname} must be an object")
            elif fdef.get("type", "text") not in FIELD_TYPES:
                problems.append(f"sheet field {fname}: type must be one of {sorted(FIELD_TYPES)}")
            elif fdef.get("type") == "derived":
                self._validate_derived(fname, fdef, problems)
            if isinstance(fdef, dict) and "prompt" in fdef:
                self._validate_prompt_how(f"sheet field {fname}: prompt", fdef["prompt"], problems)
        pp = self.data.get("prompt_parts")          # the turn prompts' parts (custom_prompts.TURN_PARTS)
        if pp is not None:
            from custom_prompts import TURN_PARTS
            if not isinstance(pp, dict) or any(k not in TURN_PARTS or not isinstance(v, bool) for k, v in pp.items()):
                problems.append("prompt_parts must be {part: true/false}, parts: " + ", ".join(TURN_PARTS))
        for cat in ("conditions", "traits"):        # "prompt": how having it changes their sheet in prompts
            for tid, d in (getattr(self, cat) or {}).items():
                p = d.get("prompt") if isinstance(d, dict) else None
                if p is None:
                    continue
                where = f"{cat[:-1]} {tid}: prompt"
                if not isinstance(p, dict):
                    problems.append(f"{where} must be {{description, replace, stats, name}}")
                    continue
                problems += [f"{where}: unknown entry {k!r}" for k in p if k not in ("description", "replace", "stats", "name")]
                if p.get("description") is not None and not isinstance(p["description"], (str, list)):
                    problems.append(f"{where}: description must be a text")
                if p.get("name", "id") not in ("id", "description", False) and not isinstance(p.get("name"), dict):
                    problems.append(f'{where}: name must be "id", "description" or false')
                st = p.get("stats")
                if st is not None and not isinstance(st, dict):
                    problems.append(f"{where}: stats must be {{field: how it reads}}")
                for k, h in (st or {}).items():
                    if k not in self.sheet_fields:
                        problems.append(f"{where}: stats: no sheet field {k!r}")
                    self._validate_prompt_how(f"{where}, {k}", h, problems)

        for imp in self.sheet_import:
            if "field" not in imp or "pattern" not in imp:
                problems.append("sheet.import entries need 'field' and 'pattern'")
                continue
            if imp["field"] not in self.sheet_fields:
                problems.append(f"sheet.import: unknown field {imp['field']!r}")
            try:
                rx = re.compile(imp["pattern"])
            except re.error as e:
                problems.append(f"sheet.import ({imp['field']}): pattern doesn't compile: {e}")
                continue
            groups = rx.groupindex
            if "key" in imp:
                if imp["key"] not in groups:
                    problems.append(f"sheet.import ({imp['field']}): no (?P<{imp['key']}>…) group in the pattern")
                for k, g in (imp.get("values") or {}).items():
                    if g not in groups:
                        problems.append(f"sheet.import ({imp['field']}): no (?P<{g}>…) group for {k}")
            elif imp.get("value", "value") not in groups:
                problems.append(f"sheet.import ({imp['field']}): the pattern needs a (?P<value>…) group")
        import battles
        problems += battles.validate(self)
        problems += self._unset_settings()
        import goals
        problems += goals.validate(self)
        import custom_prompts
        problems += custom_prompts.validate(self)
        import phases
        problems += phases.validate(self.data)
        import reactions
        problems += reactions.validate(self.data, self._validate_spec)
        import places
        problems += places.validate(self.data)
        # formulas inside steps (phases, place events) and the place sheet
        step_lists = []
        for pid, ph in (self.data.get("phases") or {}).items() if isinstance(self.data.get("phases"), dict) else []:
            for ev, hs in ((ph or {}).get("hooks") or {}).items() if isinstance((ph or {}).get("hooks"), dict) else []:
                step_lists.append((f"phase {pid}, {ev}", hs))
        psh = self.data.get("place_sheet") if isinstance(self.data.get("place_sheet"), dict) else {}
        pev = psh.get("events") if isinstance(psh.get("events"), dict) else {}
        for ev in ("enter", "leave", "turn"):
            step_lists.append((f"place event {ev}", pev.get(ev)))
        for i, w in enumerate(pev.get("when") or [], 1):
            if isinstance(w, dict):
                if w.get("if") is not None:
                    self._validate_spec(w["if"], f"place event when {i}: formula", problems)
                step_lists.append((f"place event when {i}", w.get("steps")))
        if psh.get("down") is not None:
            self._validate_spec(psh["down"], "place sheet: out of the fight when", problems)
        for where, hs in step_lists:
            for i, h in enumerate(hs if isinstance(hs, list) else [], 1):
                if not isinstance(h, dict):
                    continue
                for k in ("value", "count", "min", "max"):
                    if isinstance(h.get(k), (dict, list)):
                        self._validate_spec(h[k], f"{where}, step {i}: {k}", problems)
        for pid, ph in (self.data.get("phases") or {}).items() if isinstance(self.data.get("phases"), dict) else []:
            if not isinstance(ph, dict):
                continue
            if ph.get("initiative") is not None:
                self._validate_spec(ph["initiative"], f"phase {pid}: initiative", problems)
            for h in ph.get("hints") if isinstance(ph.get("hints"), list) else []:
                if isinstance(h, dict) and h.get("if") is not None:
                    self._validate_spec(h["if"], f"phase {pid}: hint", problems)
            if isinstance(ph.get("chooser"), dict) and ph["chooser"].get("who") is not None:
                self._validate_spec(ph["chooser"]["who"], f"phase {pid}: who decides", problems)
            if ph.get("pick") is not None:
                self._validate_spec(ph["pick"], f"phase {pid}: who acts first (pick)", problems)
            for i, sg in enumerate(ph.get("stages") if isinstance(ph.get("stages"), list) else [], 1):
                if isinstance(sg, dict) and sg.get("if") is not None:
                    self._validate_spec(sg["if"], f"phase {pid}, stage {i}", problems)
            for k, v in (ph.get("victory") or {}).items() if isinstance(ph.get("victory"), dict) else []:
                self._validate_spec(v, f"phase {pid}: victory {k}", problems)
            t = ph.get("turns") if isinstance(ph.get("turns"), dict) else {}
            for k in ("value", "pick", "decider"):
                if isinstance(t.get(k), dict):
                    self._validate_spec(t[k], f"phase {pid}: turns ({k})", problems)
            for i, sg in enumerate(t.get("stages") if isinstance(t.get("stages"), list) else [], 1):
                if isinstance(sg, dict) and sg.get("if") is not None:
                    self._validate_spec(sg["if"], f"phase {pid}, stage {i}", problems)
                if isinstance(sg, dict) and sg.get("through") and sg["through"] not in self.actions:
                    problems.append(f"phase {pid}, stage {i}: no action {sg['through']!r} to give orders with")
            for ev, steps in (ph.get("events") or {}).items() if isinstance(ph.get("events"), dict) else []:
                if isinstance(steps, list):
                    self._validate_spec(steps, f"phase {pid}, {ev}", problems)
            if isinstance(ph.get("block"), list):
                self._validate_spec(ph["block"], f"phase {pid}, turn block", problems)
            for ev, hs in (ph.get("hooks") or {}).items() if isinstance(ph.get("hooks"), dict) else []:
                for i, h in enumerate(hs if isinstance(hs, list) else [], 1):
                    if isinstance(h, dict) and h.get("if") is not None:
                        self._validate_spec(h["if"], f"phase {pid}, {ev} hook {i}: condition", problems)
        return problems

    def _validate_mod(self, where, key, val, problems):
        """A modifier is a number, a calculation, or a percentage {"percent": n or calculation}."""
        if isinstance(val, dict) and "percent" in val and "type" not in val:
            if set(val) != {"percent"}:
                problems.append(f"{where}: modifier {key}: a percentage holds only \"percent\"")
            pv = val["percent"]
            if isinstance(pv, bool) or not isinstance(pv, (int, float, dict)):
                problems.append(f"{where}: modifier {key}: the percentage must be a number or a calculation")
            elif isinstance(pv, dict):
                self._validate_spec(pv, f"{where} ({key})", problems)
            if key.lower() in self.manual_mod_keys:
                problems.append(f"{where}: modifier {key} is a percentage, but the rolls add {key} up with bonus(), "
                                f"which only takes flat amounts")
            return
        if isinstance(val, bool) or not isinstance(val, (int, float, dict)):
            problems.append(f"{where}: modifier {key} must be a number, a percentage or a calculation")
        else:
            self._validate_spec(val, f"{where} ({key})", problems)

    def _validate_derived(self, fname, fdef, problems):
        """A calculated stat: a body that reads other stats as self.<field>, and no loops."""
        label = fdef.get("name") or fname
        if fdef.get("body") is None:
            problems.append(f"stat {label}: say what it's calculated from")
            return
        self._validate_spec(fdef["body"], f"stat {label}", problems)
        known = {k.lower(): k for k in self.sheet_fields}
        for ref in _self_refs(fdef["body"]):
            if ref.lower() not in known:
                problems.append(f"stat {label}: uses unknown stat {ref!r}")
        # loops: follow calculated stats from this one
        trail, todo, seen = [], [(fname, [label])], set()
        while todo:
            cur, path = todo.pop()
            f = self.sheet_fields.get(known.get(cur.lower(), cur))
            if not isinstance(f, dict) or f.get("type") != "derived":
                continue
            for ref in _self_refs(f.get("body")):
                if ref.lower() == fname.lower():
                    problems.append(f"stat {label} is calculated from itself: {' → '.join(path + [label])}")
                    return
                if ref.lower() not in seen:
                    seen.add(ref.lower())
                    nxt = self.sheet_fields.get(known.get(ref.lower(), ref)) or {}
                    todo.append((ref, path + [nxt.get("name") or ref]))

    def _validate_spec(self, spec, where, problems):
        if isinstance(spec, (int, float, str, bool)) or spec is None:
            return  # literals are allowed
        if isinstance(spec, list):
            for s in spec:
                self._validate_spec(s, where, problems)
            return
        if not isinstance(spec, dict):
            problems.append(f"{where}: invalid spec {spec!r}")
            return
        t = spec.get("type")
        if t == "get" and isinstance(spec.get("path"), str) and spec["path"].startswith("rules.") and "{" not in spec["path"] \
                and spec["path"][6:] not in (self.data.get("house_rules") or {}):
            problems.append(f"{where}: unknown house rule {spec['path'][6:]!r}")
        if t not in SPEC_TYPES:
            problems.append(f"{where}: unknown spec type {t!r}")
            return
        catalog_check(spec, where, problems)     # required parameters, fixed choices
        if t == "add_to_list" and isinstance(spec.get("entry"), dict) and "type" not in spec["entry"]:
            for v in spec["entry"].values():      # a plain entry: each value is its own
                self._validate_spec(v, where, problems)
            return
        if t == "formula":
            fdef = self.formulas.get(spec.get("name"))
            if not isinstance(fdef, dict):
                problems.append(f"{where}: unknown formula {spec.get('name')!r}")
            else:
                args = spec.get("args") or {}
                inputs = fdef.get("inputs", []) or []
                missing = [i for i in inputs if i not in args]
                extra = [a for a in args if a not in inputs]
                if missing:
                    problems.append(f"{where}: formula {spec.get('name')} needs {', '.join(missing)}")
                if extra:
                    problems.append(f"{where}: formula {spec.get('name')} has no input {', '.join(extra)}")
            for v in (spec.get("args") or {}).values():   # each argument is its own value
                self._validate_spec(v, where, problems)
            return
        if t == "board":
            if spec.get("ask") in ("inside", "behind") and not spec.get("trait"):
                problems.append(f"{where}: {spec['ask']} needs an object trait")
        if t == "walk" and not spec.get("charge") and spec.get("how") is None:
            problems.append(f"{where}: walk needs where to (how), or who to charge")
        if t == "ask_character":
            ch = spec.get("choices")
            if isinstance(ch, dict) and ch.get("goals"):
                import goals
                goals.validate_choices(self, where, ch, problems)
                ch = ch.get("also") or ["-"]
            elif isinstance(ch, dict) and ch.get("moves") is True:
                ch = ch.get("also") or ["-"]
            elif isinstance(ch, dict) and ch.get("targets") is not None:
                for k in ("targets", "prefer", "info"):
                    if ch.get(k) is not None:
                        self._validate_spec(ch[k], f"{where}, {k}", problems)
                ch = ["-"]
            if not isinstance(ch, list) or not ch or not all(isinstance(c, str) and c.strip() for c in ch):
                problems.append(f"{where}: a question to a character needs choices (a list of texts, or {{\"moves\": true}})")
            if spec.get("prompt") and spec["prompt"] not in (self.data.get("prompts") or {}):
                problems.append(f"{where}: unknown prompt {spec['prompt']!r}")
            if isinstance(spec.get("choices"), dict):
                return
        if t == "can" and spec.get("action") not in self.actions:
            problems.append(f"{where}: unknown action {spec.get('action')!r}")
        if t == "list":
            from rules_engine import LIST_OF
            of = spec.get("of", "any")
            if isinstance(of, list) and not all(isinstance(g, str) for g in of):
                problems.append(f"{where}: a list is of " + ", ".join(f'"{x}"' for x in LIST_OF) + " or a list of group ids")
            elif isinstance(of, list) and self.data.get("categories"):
                problems += [f"{where}: no group {g!r}" for g in of if g not in self.data["categories"]]
            if isinstance(spec.get("text"), dict):
                self._validate_spec(spec["text"], f"{where}, each written as", problems)
            elif spec.get("text") is not None and not isinstance(spec["text"], str):
                problems.append(f"{where}: a list's text must be text or a calculation")
        if t == "repeat" and not spec.get("steps"):
            problems.append(f"{where}: repeat has nothing to repeat")
        if t == "modifier_total" and not spec.get("key"):
            problems.append(f"{where}: 'Total modifiers' needs a modifier name")
        if t == "has" and spec.get("target") in ("place", "target_place", "world"):
            # a map place / the world: its traits are the place sheet's (places.py)
            ptraits = ((self.data.get("place_sheet") or {}).get("traits") or {}) if isinstance(self.data.get("place_sheet"), dict) else {}
            name = spec.get("name")
            if spec.get("kind", "condition") not in ("condition", "trait"):
                problems.append(f"{where}: a place or the world only has traits")
            elif ptraits and isinstance(name, str) and "{" not in name and name not in ptraits:
                problems.append(f"{where}: unknown place trait {name!r}")
        elif t == "has":
            if spec.get("kind") == "trait" and self.traits and isinstance(spec.get("name"), str) \
                    and "{" not in spec["name"] and spec["name"] not in self.traits:
                problems.append(f"{where}: unknown trait {spec['name']!r}")
            elif spec.get("kind", "condition") == "condition" and self.conditions and isinstance(spec.get("name"), str) \
                    and "{" not in spec["name"] and spec["name"] not in self.conditions:
                problems.append(f"{where}: unknown condition {spec['name']!r}")
        if t in ("item_stat", "disarm"):
            slot = spec.get("slot")
            if not slot:
                problems.append(f"{where}: '{t}' needs a slot")
            elif self.slots and isinstance(slot, str) and "{" not in slot and slot not in self.slots:
                problems.append(f"{where}: unknown slot {slot!r}")
            if t == "item_stat" and not spec.get("stat"):
                problems.append(f"{where}: 'Item stat' needs a stat name")
        if t in ("equip", "pick_up") and spec.get("item") in (None, ""):
            problems.append(f"{where}: '{t}' needs an item")
        if t == "has" and spec.get("kind") == "equipped" and spec.get("target") not in ("place", "target_place", "world") and self.slots and isinstance(spec.get("name"), str) \
                and "{" not in spec["name"] and spec["name"] not in self.slots:
            problems.append(f"{where}: unknown slot {spec['name']!r}")
        if t == "table" and spec.get("table") not in self.tables:
            problems.append(f"{where}: unknown table {spec.get('table')!r}")
        if t in ("add_condition", "remove_condition"):
            cond = spec.get("condition")
            if spec.get("target") in ("place", "target_place", "world"):     # a place trait (places.py)
                ptraits = ((self.data.get("place_sheet") or {}).get("traits") or {}) if isinstance(self.data.get("place_sheet"), dict) else {}
                if isinstance(cond, str) and ptraits and cond not in ptraits:
                    problems.append(f"{where}: unknown place trait {cond!r}")
            elif isinstance(cond, str) and self.conditions and cond not in self.conditions:
                problems.append(f"{where}: unknown condition {cond!r}")
        for k, v in spec.items():
            if k != "type" and isinstance(v, (dict, list)):
                self._validate_spec(v, where, problems)


# ----------------------------------------------------------------------
def list_rulesets(rulesets_dir: Path) -> list[str]:
    """Every ruleset id: the built-in Freeform first, then the folders in Rulesets/."""
    found = []
    if rulesets_dir.exists():
        found = sorted(p.name for p in rulesets_dir.iterdir()
                       if p.name != FREEFORM_ID and (p / "ruleset.json").exists())
    return [FREEFORM_ID] + found


def load_ruleset(rulesets_dir: Path, ruleset_id: str) -> Ruleset:
    """Load a pack; fall back to the built-in Freeform if it's missing or broken."""
    if ruleset_id == FREEFORM_ID:
        rs = Ruleset(freeform_pack(), None)
        console.print(f"[bold cyan][ruleset] Loaded {rs.name} (built in: no stats, the GM decides)[/bold cyan]")
        return rs
    folder = rulesets_dir / ruleset_id
    path = folder / "ruleset.json"
    if not path.exists():
        console.print(f"[yellow][ruleset] {path} not found — using Freeform.[/yellow]")
        return Ruleset(freeform_pack(), None)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        console.print(f"[red][ruleset] {path} is not valid JSON: {e} — using Freeform.[/red]")
        return Ruleset(freeform_pack(), None)

    rs = Ruleset(data, folder)
    problems = rs.validate()
    if problems:
        console.print(f"[yellow][ruleset] {rs.name}: {len(problems)} problem(s):[/yellow]")
        for p in problems:
            console.print(f"  [yellow]- {p}[/yellow]")
    console.print(f"[bold cyan][ruleset] Loaded {rs.name} — {len(rs.actions)} action(s)[/bold cyan]")
    return rs
