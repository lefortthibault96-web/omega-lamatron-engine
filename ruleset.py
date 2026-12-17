# ruleset.py — loads and validates a ruleset pack (JSON).
#
# A pack is a folder:  Rulesets/<id>/ruleset.json  (+ optional rules.md)
# Nothing in LAMATRON knows about any specific game system; everything
# system-specific lives in the pack. See Rulesets/FORMAT.md.

import json
import re
from pathlib import Path
from rich.console import Console

import units

console = Console()

PACK_FORMAT = "lamatron-ruleset"
SUPPORTED_VERSIONS = {1}

# Spec node types understood by rules_engine.py (the contract with the editor).
SPEC_TYPES = {
    "constant", "param", "get", "dice_roll", "math", "condition", "logic",
    "if", "sequence", "set_var", "var", "modify", "add_condition",
    "remove_condition", "table", "ask_dm", "outcome", "log", "text", "formula",
    "modifier_total", "has", "item_stat", "wear", "disarm", "equip", "pick_up", "leave_table",
    "dice_pool", "repeat", "board", "walk", "flee", "activate", "retarget", "ask_character", "can", "stop", "tell",
}
DISARM_DESTINATIONS = {"ground", "actor", "bag"}

PARAM_SOURCES = {"llm", "dm", "sheet"}
PARAM_TYPES = {"text", "number", "bool"}
FIELD_TYPES = {"number", "text", "bool", "list", "map", "derived"}   # derived = calculated
TARGET_MODES = {"none", "optional", "required"}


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
OPTIONS = {"speak_after": False, "results_in_scene": False, "fast_decisions": False, "world_map": True, "battle_map": True}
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
        self.sheet_import = sheet.get("import", []) or []

        self.conditions = data.get("conditions", {}) or {}
        # Permanent features (Thick-skinned, Fragile…). Like conditions, they can
        # carry "modifiers": {"damage_reduction": 1, "attack": -2, …}
        self.traits = data.get("traits", {}) or {}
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
        self.items = its if isinstance(its, dict) else {}
        # Rolls made automatically at the start of a character's turn:
        #   "turn_start": [{"kinds": ["mob"], "action": "charm_check", "against": "main"}]
        ts = data.get("turn_start") or []
        self.turn_start = [h for h in ts if isinstance(h, dict)] if isinstance(ts, list) else []
        cats = data.get("categories") or {}
        self.categories = cats if isinstance(cats, dict) else {}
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
        entry = self.categories.get(cat) if cat else None
        return (entry or {}).get("name") or cat or ""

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
            if valid:
                first = aims.setdefault(tuple(valid), a.name)      # (the same list is written once)
                line += f" — targets now: {', '.join(valid)}" if first == a.name or len(valid) < 2 else f" — targets now: the same as for {first}"
            if (infos or {}).get(a.id):
                line += f" — right now: {infos[a.id]}"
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
                    goals.validate_choices(self, f"action {aid}: param {pname}", ch, problems)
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
            if a.raw.get("aim") is not None and a.raw["aim"] not in ("any", "foes", "friends"):
                problems.append(f"action {aid}: aim must be any, foes or friends")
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

        for label, catalog in (("condition", self.conditions), ("trait", self.traits)):
            if not isinstance(catalog, dict):
                problems.append(f"{label}s must be an object")
                continue
            for name, entry in catalog.items():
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
            problems += [f"battlemap: unknown entry {k!r}" for k in bmc if k not in ("speed", "traits", "capture", "goals", "avoid", "threats")]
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
            dur = it.get("durability")
            if dur is not None and (isinstance(dur, bool) or not isinstance(dur, (int, float)) or dur < 0):
                problems.append(f"{where}: durability must be a positive number (or left out: never wears)")
            if it.get("stats") is not None and not isinstance(it.get("stats"), dict):
                problems.append(f"{where}: stats must be name → value")
            check_mods(where, it.get("modifiers"))
            states = it.get("states")
            if states is not None:
                if not isinstance(states, list):
                    problems.append(f"{where}: states must be a list")
                else:
                    for i, st in enumerate(states):
                        if not isinstance(st, dict) or not isinstance(st.get("at"), (int, float)) or isinstance(st.get("at"), bool):
                            problems.append(f"{where}: state {i + 1} needs 'at' (a durability %)")
                            continue
                        if not st.get("name"):
                            problems.append(f"{where}: the state at {st['at']}% needs a name")
                        check_mods(f"{where} ({st.get('name') or st['at']})", st.get("modifiers"))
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
        import goals
        problems += goals.validate(self)
        import custom_prompts
        problems += custom_prompts.validate(self)
        import phases
        problems += phases.validate(self.data)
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
            from rules_engine import BOARD_ASKS
            if spec.get("ask", "distance") not in BOARD_ASKS:
                problems.append(f"{where}: the battle map can be asked {', '.join(BOARD_ASKS)}")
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
            if spec.get("kind", "condition") not in ("condition", "trait", "item", "equipped"):
                problems.append(f"{where}: 'Has' checks a condition, a trait, an item or a slot")
            elif spec.get("kind") == "trait" and self.traits and isinstance(spec.get("name"), str) \
                    and "{" not in spec["name"] and spec["name"] not in self.traits:
                problems.append(f"{where}: unknown trait {spec['name']!r}")
            elif spec.get("kind", "condition") == "condition" and self.conditions and isinstance(spec.get("name"), str) \
                    and "{" not in spec["name"] and spec["name"] not in self.conditions:
                problems.append(f"{where}: unknown condition {spec['name']!r}")
        if t in ("item_stat", "wear", "disarm"):
            slot = spec.get("slot")
            if not slot:
                problems.append(f"{where}: '{t}' needs a slot")
            elif self.slots and isinstance(slot, str) and "{" not in slot and slot not in self.slots:
                problems.append(f"{where}: unknown slot {slot!r}")
            if t == "item_stat" and not spec.get("stat"):
                problems.append(f"{where}: 'Item stat' needs a stat name")
            if t == "disarm" and spec.get("to", "ground") not in DISARM_DESTINATIONS:
                problems.append(f"{where}: a disarmed item goes to one of {sorted(DISARM_DESTINATIONS)}")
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
    if not rulesets_dir.exists():
        return []
    return sorted(p.name for p in rulesets_dir.iterdir() if (p / "ruleset.json").exists())


def load_ruleset(rulesets_dir: Path, ruleset_id: str) -> Ruleset:
    """Load a pack; fall back to an empty freeform ruleset if anything is wrong."""
    folder = rulesets_dir / ruleset_id
    path = folder / "ruleset.json"
    if not path.exists():
        console.print(f"[yellow][ruleset] {path} not found — running without mechanics.[/yellow]")
        return Ruleset({"format": PACK_FORMAT, "version": 1, "id": "none", "name": "No ruleset"})
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        console.print(f"[red][ruleset] {path} is not valid JSON: {e}[/red]")
        return Ruleset({"format": PACK_FORMAT, "version": 1, "id": "none", "name": "No ruleset"})

    rs = Ruleset(data, folder)
    problems = rs.validate()
    if problems:
        console.print(f"[yellow][ruleset] {rs.name}: {len(problems)} problem(s):[/yellow]")
        for p in problems:
            console.print(f"  [yellow]- {p}[/yellow]")
    console.print(f"[bold cyan][ruleset] Loaded {rs.name} — {len(rs.actions)} action(s)[/bold cyan]")
    return rs
