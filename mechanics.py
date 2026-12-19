# mechanics.py — ruleset-driven play for GMInterface (mixed into it).
#
# Everything here is generic: the active ruleset pack decides what the
# actions, stats, rolls and effects are.

import json
import re
import shlex
import wording

import items as itm

from rich.console import Console
from rich.markup import escape

from config import (ACTIVE_RULESET, MECHANICS_ENABLED, RULESETS_DIR,
                    STRICT_TARGETS, UNDO_DEPTH)
import scene_state as scst
from answers import pick_from, read_json
from journal import Journal
from player_turn import (COMMENT, NO_ACTION, build_intent_messages, build_intent_schema,
                         describe_decision, parse_intent)
from rules_engine import ActionContext, RuleError, check_requirement, derived_values, prompt_view, resolve_action, stat_view
from ruleset import FREEFORM_ID, list_rulesets, load_ruleset
from sheets import Sheet, ensure_state, format_state, get_path, join_frontmatter, set_path

console = Console()



def _held_ids(state) -> set:
    """{("conditions", id), ("traits", id)} a character has now."""
    out = set()
    if isinstance(state, dict):
        for key in ("conditions", "traits"):
            for x in state.get(key) or []:
                tid = x.get("name") if isinstance(x, dict) else x
                if tid:
                    out.add((key, str(tid)))
    return out


def _ci(cards, key):
    """A card by id, letter case ignored."""
    if not isinstance(cards, dict):
        return None
    if key in cards:
        return cards[key]
    low = str(key).lower()
    return next((v for k, v in cards.items() if str(k).lower() == low), None)

class MechanicsMixin:
    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def init_mechanics(self):
        self.journal = Journal(UNDO_DEPTH, path=RULESETS_DIR.parent / "undo.json")   # kept across restarts
        self.agent.journal = self.journal       # scene appends get recorded
        self.mechanics = MECHANICS_ENABLED
        self.last_turn = None
        self.sheets = {}
        self.dice_log = []      # every roll this session (UI); entries carry their txn id
        # The last ruleset used (session.json), else config's ACTIVE_RULESET. A missing or
        # broken one gives the built-in Freeform (ruleset.load_ruleset), never "no ruleset".
        first = self.saved_ruleset() or ACTIVE_RULESET or FREEFORM_ID
        try:
            self.load_ruleset(first)
        except Exception as e:
            if first == FREEFORM_ID:
                raise
            console.print(f"[yellow]Couldn't load the ruleset {escape(first)}: {escape(str(e))}. "
                          f"Using Freeform.[/yellow]")
            self.load_ruleset(FREEFORM_ID)

    # The ruleset in use is remembered across restarts (session.json next to config.py).
    SESSION_FILE = RULESETS_DIR.parent / "session.json"

    def saved_ruleset(self):
        try:
            rid = json.loads(self.SESSION_FILE.read_text(encoding="utf-8")).get("ruleset")
        except (OSError, ValueError, AttributeError):
            return None
        return rid if isinstance(rid, str) and rid in list_rulesets(RULESETS_DIR) else None

    def remember_ruleset(self, rid):
        try:
            try:
                data = json.loads(self.SESSION_FILE.read_text(encoding="utf-8"))
                data = data if isinstance(data, dict) else {}
            except (OSError, ValueError):
                data = {}
            if data.get("ruleset") != rid:
                data["ruleset"] = rid
                tmp = self.SESSION_FILE.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
                tmp.replace(self.SESSION_FILE)
        except OSError as e:
            console.print(f"[yellow]Couldn't remember the ruleset: {escape(str(e))}[/yellow]")

    def decision_model(self) -> str:
        """The model for the decide call: DECISION_MODEL in config.py, else the roleplay model.
        Read at each call, so the Settings page changes it at once."""
        import config
        return (getattr(config, "DECISION_MODEL", "") or "").strip() or self.agent.model

    def option(self, key) -> bool:
        """A ruleset option (fast_decisions, world_map, battle_map), or its default."""
        from ruleset import OPTIONS
        return bool(getattr(self.ruleset, "options", {}).get(key, OPTIONS.get(key, True)))

    def fast_decisions(self) -> bool:
        """Characters may skip reasoning: the ruleset allows it and there are AI packages."""
        import ai_packages
        return self.option("fast_decisions") and bool(ai_packages.list_packages())

    def load_ruleset(self, ruleset_id: str):
        self.ruleset = load_ruleset(RULESETS_DIR, ruleset_id)
        import utils
        utils.RESULTS_IN_SCENE = self.option("results_in_scene")
        utils.STORY_RESULTS = self.option("story_results")
        self.remember_ruleset(self.ruleset.id)
        self.sheets = {p.stem: Sheet(p) for p in self.agent.character_paths}
        for sheet in self.sheets.values():
            ensure_state(sheet, self.ruleset)

    def reload_characters(self):
        """Rescan Characters/Active (after sheets were added, removed or moved).
        Keeps the same character active when they're still at the table."""
        agent = self.agent
        current = (agent.character_names[agent.active_character_index]
                   if agent.character_names else None)
        agent.character_paths = sorted(agent.characters_dir.glob("*.md"))
        agent.character_names = [p.stem for p in agent.character_paths]
        if current in agent.character_names:
            agent.active_character_index = agent.character_names.index(current)
        else:
            agent.active_character_index = 0
        self.sheets = {p.stem: Sheet(p) for p in agent.character_paths}
        for sheet in self.sheets.values():
            ensure_state(sheet, self.ruleset)
        if self.last_turn and self.last_turn.get("speaker_index", 0) >= len(agent.character_names):
            self.last_turn = None

    # ------------------------------------------------------------------
    # Items on the ground (dropped by disarms), kept next to the scene
    # ------------------------------------------------------------------
    @property
    def ground_path(self):
        return self.agent.scenes_active_dir / "ground.json"

    def load_ground(self) -> dict:
        try:
            data = json.loads(self.ground_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def save_ground(self, ground: dict):
        txn = self.journal.current
        if txn:
            txn.snapshot_sheet(self.ground_path)     # any text file can be snapshotted
        if ground:
            self.ground_path.write_text(json.dumps(ground, indent=1, ensure_ascii=False), encoding="utf-8")
        elif self.ground_path.exists():
            self.ground_path.unlink()

    # ------------------------------------------------------------------
    # Sheets made during play (for NPCs that didn't have one)
    # ------------------------------------------------------------------
    def shelf_sheet(self, name: str):
        """A sheet in Characters (not at the table) with exactly that name, or None."""
        from character_store import _shelf_paths
        low = (name or "").strip().lower()
        for _, p in _shelf_paths(self.agent.characters_dir.parent):
            if p.stem.lower() == low:
                return Sheet(p)
        return None

    def offer_sheet(self, name: str):
        """Ask the GM whether to give `name` a sheet. Returns the new name or None."""
        if not self.ruleset.sheet_fields or not name:
            return None
        declined = self.__dict__.setdefault("no_sheet", set())
        if name.lower() in declined:
            return None
        from character_store import CharError, _path
        try:
            path = _path(self.agent.characters_dir.parent, name.strip(), "table")
        except CharError:
            return None
        create, no = "Create a sheet", "No, ask me each time"
        pick = self.ask_dm(f"{name} has no sheet. Create one? Each stat the game needs is then "
                           f"asked once and remembered.", "text", no, [create, no])
        if pick != create:
            declined.add(name.lower())
            return None
        cats = list(self.ruleset.categories)
        cat = cats[0] if cats else None
        if len(cats) > 1:
            names = [self.ruleset.category_name(c) for c in cats]
            default = names[-1]                      # usually the "mobs" kind
            chosen = self.ask_dm(f"What kind is {name}?", "text", default, names)
            cat = cats[names.index(chosen)] if chosen in names else cats[-1]
        state = {"category": cat} if cat else {}
        state["conditions"] = []
        if self.ruleset.traits:
            state["traits"] = []
        if self.ruleset.items or self.ruleset.slots:
            state["items"] = {}
        txn = self.journal.current
        if txn:
            txn.snapshot_sheet(path)                 # undo removes the sheet again
        path.parent.mkdir(parents=True, exist_ok=True)
        folder = self.ruleset.folder_of_kind(cat) or ("NPCs" if cat != self.ruleset.default_category else "Characters")
        path.write_text(join_frontmatter({"type": folder, self.ruleset.id: state, "fill_on_ask": True},
                                         f"## Description\n{name}. Sheet created during play: stats "
                                         "are filled in the first time the game needs them.\n"),
                        encoding="utf-8")
        self.reload_characters()
        console.print(f"[green]{name} has a sheet now (Characters/Active).[/green]")
        return path.stem

    # ------------------------------------------------------------------
    # Sheets
    # ------------------------------------------------------------------
    def sheet_for(self, name: str):
        sheet = self.sheets.get(name)
        if sheet is not None:
            sheet.reload()   # pick up edits made in Obsidian
        return sheet

    def state_for(self, name: str):
        sheet = self.sheet_for(name)
        if sheet is None:
            return None
        return ensure_state(sheet, self.ruleset)

    def character_prompt_text(self, name: str) -> str:
        """Sheet body (frontmatter stripped) + current stats for prompts."""
        sheet = self.sheet_for(name)
        if sheet is None:
            return ""
        on = lambda k: self.turn_part(k, name)       # (the ruleset's "prompt_parts", or the prompt that builds their turns)   # noqa: E731
        text = self.prompt_description(name) if on("description") else ""
        if (self.ruleset.sheet_fields or self.ruleset.has_mechanics) and on("stats"):
            state = ensure_state(sheet, self.ruleset)
            text += f"\n\n### Current stats ({self.ruleset.name})\n{self.prompt_state(state, name)}"
        memories = self.memory_prompt_text(name) if on("memories") else ""     # only in this character's own prompt
        if memories:
            text += f"\n\n{memories}"
        return text.strip()

    def group_entity(self, category):
        """The group entity (faction) of a group id: the character whose kind says "group": true, in that group."""
        rs = self.ruleset
        if not category or not getattr(rs, "entities", None) or not any(e.get("is_group") for e in rs.entities.values() if isinstance(e, dict)):
            return None
        return self._factions().get(category)

    def _factions(self) -> dict:
        """{group id: faction name}, worked out once per cast (it's read for every trait lookup)."""
        rs, names = self.ruleset, tuple(self.agent.character_names)
        key = (names, id(rs), tuple(sorted(p.name for p in getattr(self.agent, "character_paths", []) or [])))
        cached = getattr(self, "_faction_cache", None)
        if cached and cached[0] == key:
            return cached[1]
        out = {}
        for n in names:
            st = self.state_for(n)
            if isinstance(st, dict) and rs.is_group(st):
                out.setdefault(rs.category_of(st), n)
        self._faction_cache = (key, out)
        return out

    def group_entities(self) -> list[str]:
        """Every group entity (faction) at the table."""
        return list(self._factions().values())

    def group_entity_of(self, name):
        """The faction `name` belongs to (themselves, if they are one), or None."""
        st = self.state_for(name) if name else None
        if not isinstance(st, dict):
            return None
        return name if self.ruleset.is_group(st) else self.group_entity(self.ruleset.category_of(st))

    def list_source(self, asker) -> list[dict]:
        """Who a "list" spec can name (rules_engine.LIST_SOURCE): the characters in play, in table order."""
        import action_table
        out = []
        for n in self.in_play() if hasattr(self, "in_play") else self.agent.character_names:
            st = self.state_for(n)
            if self.ruleset.is_group(st):                # a faction isn't one of those in the scene
                continue
            desc = re.sub(r"^#+ .*$", "", self.prompt_description(n), flags=re.M)
            out.append({"name": n, "state": st, "relation": action_table.relation(self, asker, n) if asker else None,
                        "group": self.ruleset.category_of(st) if st is not None else None, "description": " ".join(desc.split())})
        return out

    def prompt_description(self, name, pid=None) -> str:
        """The sheet's text, as its traits and conditions change it ("prompt": {"description": …}), in the
        prompt `pid` (None: the one that builds their turns)."""
        sheet = self.sheet_for(name)
        if sheet is None:
            return ""
        text = sheet.body.strip()
        if self.ruleset.sheet_fields or self.ruleset.has_mechanics:
            pid = pid or (self.turn_prompt_id(name) if name in self.agent.character_names else None)
            view = prompt_view(self.ruleset, name, ensure_state(sheet, self.ruleset), pid)
            if view["replace"] is not None:
                text = view["replace"]
            if view["add"]:
                text = (text + "\n\n" + "\n".join(view["add"])).strip()
        return text

    def prompt_state(self, state, name="", pid=None) -> str:
        """Stats for prompts, with items written out readably and calculated stats worked out. Fields
        and traits say what their "prompt" asks (hidden, in words: prompt_view), the words after the numbers."""
        lines = []
        if isinstance(state, dict):
            calc = {k: v for k, v in derived_values(self.ruleset, name, state).items() if v is not None}
            calc.update({k: v["value"] for k, v in stat_view(self.ruleset, name, state).items()})   # with modifiers
            if calc:
                state = {**state, **calc}
            pid = pid or (self.turn_prompt_id(name) if name in self.agent.character_names else None)
            view = prompt_view(self.ruleset, name, state, pid)
            state, lines = view["state"], view["lines"]
        words = ("\n" + "\n".join(lines)) if lines else ""
        if not isinstance(state, dict) or "items" not in state:
            return format_state(state) + words
        rest = {k: v for k, v in state.items() if k != "items"}
        kit = itm.summary_lines(self.ruleset, state)
        text = format_state(rest)
        text += "\nitems:\n" + ("\n".join(kit) if kit else "- (nothing)")
        ground = self.load_ground()
        if ground:
            text += "\nOn the ground nearby: " + ", ".join(ground)
        return text + words

    def find_character(self, token: str):
        """Match a typed or LLM-given name to a loaded character (case-insensitive, prefix)."""
        if not token:
            return None
        t = token.strip().lower()
        names = self.agent.character_names
        for n in names:
            if n.lower() == t:
                return n
        hits = [n for n in names if n.lower().startswith(t) or t in n.lower().split()]
        if len(hits) == 1:
            return hits[0]
        hits = [n for n in names if n.lower() in t or t in n.lower()]
        return hits[0] if len(hits) == 1 else None

    # ------------------------------------------------------------------
    # DM prompts
    # ------------------------------------------------------------------
    def ask_dm(self, prompt, kind="number", default=None, choices=None):
        """Ask the GM at the console. Blank answer = default."""
        while True:
            if choices:
                opts = "  ".join(f"[{i}] {c}" for i, c in enumerate(choices, 1))
                console.print(f"[bold magenta]? {prompt}[/bold magenta]  {opts}")
            else:
                console.print(f"[bold magenta]? {prompt}[/bold magenta]")
            hint = f" [{default}]" if default is not None else ""
            raw = input(f"  GM{hint}> ").strip()
            if not raw and default is not None:
                return default
            if not raw and kind == "text":
                return ""
            if choices:
                if raw.isdigit() and 1 <= int(raw) <= len(choices):
                    return choices[int(raw) - 1]
                for c in choices:
                    if str(c).lower() == raw.lower():
                        return c
                console.print("[red]  Pick one of the options (number or name).[/red]")
                continue
            if kind == "number":
                try:
                    float(raw)
                    return raw
                except ValueError:
                    console.print("[red]  A number, please.[/red]")
                    continue
            return raw

    # ------------------------------------------------------------------
    # Decide (LLM, structured)
    # ------------------------------------------------------------------
    def choices_by_action(self, actor_name, actor_state):
        import goals
        out, self.no_shot = {}, set()
        self.valid_targets = {}
        ground = self.load_ground()
        for a in self.ruleset.actions_for(self.ruleset.category_of(actor_state)).values():
            if a.automatic:
                continue                          # only the game runs these
            if not self.phase_allows(a):
                continue                          # not in this phase
            if a.requires is not None:
                if a.target == "none":
                    if check_requirement(self.ruleset, a, actor_name, actor_state) is False:
                        continue
                else:
                    # who at the table could it be used on?
                    verdicts = {n: check_requirement(self.ruleset, a, actor_name, actor_state,
                                                     n, actor_state if n == actor_name else self.state_for(n))
                                for n in self.agent.character_names}
                    ok = [n for n, v in verdicts.items() if v]
                    unknown = any(v is None for v in verdicts.values())
                    if not ok and not unknown:
                        continue                  # nobody here it works on
                    if ok and not unknown:
                        self.valid_targets[a.id] = ok
            ctx = ActionContext(self.ruleset, a, actor_name, actor_state, ground=ground)
            out[a.id] = {p: ctx.choices_for(p) for p in a.llm_params()}
            if any(isinstance(d.get("choices"), dict) and d["choices"].get("needs_target") and self.battle_for(actor_name)
                   and not self.goal_choices(actor_name, a, d["choices"]) for d in a.llm_params().values()):
                del out[a.id]                  # no move leaves anyone to shoot
                self.no_shot.add(a.id)
                continue
            hit = goals.avoid_param(a)         # whether to go round: only asked when a move crosses bad ground
            if hit:
                words = goals.avoiding(self.ruleset)
                if words and getattr(out[a.id].get(hit[1]), "round", None):
                    out[a.id][hit[0]] = [words["yes"], words["no"]]
                else:
                    out[a.id].pop(hit[0], None)
        return out

    def intent_messages(self, speaker, scene_text, gm_input):
        import action_table
        state = self.state_for(speaker)
        choices = self.choices_by_action(speaker, state)
        # only what can be done right now (requirements met, something to aim at)
        avail = action_table.available(self, speaker, choices)
        choices = {e["id"]: choices[e["id"]] for e in avail}
        from orders import order_param                   # (the details of an order are asked on their own)
        choices = {i: {} if order_param(self.ruleset.actions[i]) else c for i, c in choices.items()}
        # each action's eligible targets, most wanted first, with what the action shows about them
        target_lines, eligible = {}, []
        for e in avail:
            if e["target"] == "none":
                continue
            a = self.ruleset.actions[e["id"]]
            lines = []
            for t in e["targets"]:
                where = self.battle_where(speaker, t) if t != speaker else None
                rel = action_table.relation(self, speaker, t) if t != speaker else "yourself"
                info = action_table.target_info(self, speaker, a, t)
                bits = [b for b in (wording.say(self.ruleset, rel) if rel in ("friend", "foe") else rel,
                                    where[1] if where else "", info) if b]
                line = f"{t} ({', '.join(bits)})" if bits else t
                if "target_line" in (self.ruleset.data.get("formulas") or {}):
                    from rules_engine import text_formula
                    line = text_formula(self.ruleset, "target_line", line,
                                        {"name": t, "relation": wording.say(self.ruleset, rel) if rel in ("friend", "foe") else rel,
                                         "where": where[1] if where else "", "info": info},
                                        a, speaker, self.state_for(speaker), t, self.state_for(t) if t != speaker else None)
                lines.append(line)
                if t not in eligible:
                    eligible.append(t)
            target_lines[e["id"]] = lines
        # Same head as the speak call (see GMInterface.shared_prompt_head): the
        # sheet text includes the current stats, exactly as the speak call sends it.
        system_text, user_head = self.shared_prompt_head(
            speaker, scene_text, self.character_prompt_text(speaker))
        # the target must be one of them once the scene state lists who/what is here
        # (STRICT_TARGETS); before that it stays free text (someone only described in the scene)
        on_grid = self.battle_for(speaker) is not None
        targets = eligible if (self.allowed_targets() is not None or on_grid) \
            and any(e["target"] != "none" for e in avail) else None
        exits = self.map_exits_for(speaker) if self.phase_allows("go") else []   # with a map: where "go" can lead
        can_move = on_grid and self.phase_allows("move")
        from map import exits_text
        around = self.battle_surroundings(speaker) if on_grid else None
        if around and any(getattr(c, "facts", None) for ps in choices.values() for c in ps.values()):
            things = {o["name"] for o in self.battle_for(speaker)["objects"]}     # (their goals say it better…
            noted = getattr(self, "_around_noted", (None, set()))
            things -= noted[1] if noted[0] == speaker else set()                    # …unless a map card adds to it)
            things |= {t for ls in target_lines.values() for t in eligible}        # (and where the targets are is told with them)
            around = [x for x in around if not any(x.startswith(n + " (") for n in things)]
        talk = not (avail and self.has_to_act(speaker))
        comment = self.may_comment(speaker) if avail else ""
        msgs = build_intent_messages(
            speaker=speaker,
            system_text=system_text,
            user_head=user_head,
            actions_text=self.ruleset.actions_prompt_text(choices, target_lines, {
                i: self.ruleset.actions[i].info(speaker, state) for i in choices}),
            gm_input=gm_input,
            targets=targets,
            ways=exits_text(exits),
            around=around,
            speed=self.battle_speed(speaker) if on_grid else 0,
            ask=self.phase_allows("ask_gm"), can_move=can_move, talk=talk, comment=comment,
            rules=self.ruleset, show_around=self.turn_part("surroundings", speaker),
        )
        return msgs, build_intent_schema(self.ruleset, choices, targets, [e["name"] for e in exits],
                                         self.battle_move_choices(speaker) if can_move else None,
                                         ask=self.phase_allows("ask_gm"), talk=talk, comment=comment)

    def who_is_who(self, speaker, plan) -> str:
        """" Red Toady 2 is on your side; Blue Fodder is an enemy.": for the names in a plan, so
        the voice doesn't threaten its own."""
        if not self.battle_for(speaker):
            return ""
        import action_table
        said = {"friend": "is on your side", "foe": "is an enemy"}
        rel = [(n, action_table.relation(self, speaker, n)) for n in self.agent.character_names if n != speaker and n in plan]
        bits = [f"{n} {said[r]}" for n, r in rel if r in said]
        return f" {'; '.join(bits)}." if bits else ""

    def allowed_targets(self):
        """Names the decide call may target (None = free text, as before).
        STRICT_TARGETS "auto": only once the scene state lists extras or things there,
        so a scene you haven't set up plays exactly like before."""
        st = self.effective_scene_state()            # with a map: the speaker's place
        if STRICT_TARGETS is False or (STRICT_TARGETS == "auto" and not scst.uses_targets(st)):
            return None
        return scst.target_names(st, self.agent.character_names) or None

    def fit_decision(self, speaker, decision) -> dict:
        """On a battle map the game knows who can be aimed at and where one can go: a target that
        doesn't work becomes the most wanted one that does, a missing destination the first one,
        instead of stopping to ask you."""
        action = self.ruleset.actions.get(decision["action"])
        if action is not None:             # (the answer's form has every action's parameters: keep this one's)
            decision["args"] = {k: v for k, v in decision["args"].items() if k in action.params}
            if (action.target or "none") == "none":
                decision["target"] = ""
        if action is None or not self.battle_for(speaker):
            return decision
        import action_table
        import goals
        entry = next((e for e in action_table.available(self, speaker) if e["id"] == action.id), None)
        if entry is None:
            return {**decision, "action": NO_ACTION, "target": ""}
        if action.target == "required":
            match = self.find_character(decision.get("target") or "")
            decision["target"] = match if match in entry["targets"] else entry["targets"][0]
        for p, choices in entry["params"].items():
            spec = action.params[p].get("choices")
            if isinstance(spec, dict) and (spec.get("moves") or spec.get("goals")) and choices:
                both = [*choices, *getattr(choices, "round", {}).values()]
                if not decision["args"].get(p) or (spec.get("goals") and decision["args"][p] not in both
                                                     and not goals.find(self.ruleset, self.board_for(speaker), decision["args"][p])):
                    decision["args"][p] = choices[0]          # (a goal of another action, or none)
        decision["args"] = self.fold_avoid(action, decision["args"], entry["params"], decision.get("target"))
        return decision

    def fold_avoid(self, action, args, params, target) -> dict:
        """"Go around it" becomes part of the move (or of the order) it's about."""
        import goals
        from orders import order_param
        hit = goals.avoid_param(action)
        if not hit:
            return args
        src = self.order_choices(target, split=False) if hit[1] == order_param(action) and target else params.get(hit[1])
        return goals.fold(self.ruleset, action, args, getattr(src, "round", {}))

    def decide(self, speaker, scene_text, gm_input) -> dict:
        import action_table
        from orders import order_param
        done = self.carried_out(speaker)                 # an order says it all
        if done:
            console.print(f"[dim cyan][order] {escape(speaker)} carries out: {escape(self.phase_decided(speaker)['label'])}[/dim cyan]")
            return self.fit_decision(speaker, done)
        must = self.order_action(speaker)                # they have to give an order: who, and what
        if must:
            return self.fill_order(speaker, {"intent": "", "action": must["id"], "target": "", "args": {}}, gm_input, must["targets"])
        self._commented = None
        try:
            decision = self._decide(speaker, scene_text, gm_input)
        finally:
            self._commented = None
        a = self.ruleset.actions.get(decision["action"])
        return self.fill_order(speaker, decision, gm_input) if a is not None and order_param(a) else decision

    def check_decision(self, speaker, decision):
        """Can it be done as it is? Raises BadAnswer with what's missing. With one possibility only,
        nothing is missing: it's filled in afterwards. The details of an order are asked on their own."""
        import action_table
        import goals
        from orders import order_param
        action = self.ruleset.actions.get(decision["action"])
        entry = next((e for e in action_table.available(self, speaker) if e["id"] == decision["action"]), None) if action else None
        if entry is None or order_param(action):
            return
        if action.target == "required" and self.battle_for(speaker) and len(entry["targets"]) > 1 \
                and self.find_character(decision.get("target") or "") not in entry["targets"]:
            decision["target"] = pick_from(decision.get("target"), entry["targets"], "target")
        hit, args = goals.avoid_param(action), decision["args"]
        for p, choices in entry["params"].items():
            if not choices or (hit and p == hit[0]):
                continue
            if len(choices) == 1 and args.get(p) in (None, ""):
                args[p] = choices[0]
            elif "default" not in action.params[p] or args.get(p) not in (None, ""):
                spec = action.params[p].get("choices")
                if not (isinstance(spec, dict) and spec.get("moves")):
                    args[p] = pick_from(args.get(p), choices, f"args.{p} (for {action.id})")
        if hit and hit[0] in entry["params"] and args.get(hit[1]) in getattr(entry["params"].get(hit[1]), "round", {}):
            args[hit[0]] = pick_from(args.get(hit[0]), entry["params"][hit[0]], f"args.{hit[0]}")

    def _decide(self, speaker, scene_text, gm_input) -> dict:
        import action_table
        if not action_table.available(self, speaker) and not self.phase_told(speaker):
            return {"intent": "", "action": NO_ACTION, "target": "", "args": {}}   # nothing to choose: no call, they just speak
        if not action_table.reasoning_of(self, speaker)[0]:
            return action_table.roll(self, speaker)      # no LLM call: roll on the action table
        told = self.phase_told(speaker)                  # the chooser said what to do…
        if told:
            entry = next((e for e in action_table.available(self, speaker) if e["id"] == told), None)
            if entry and len(entry["targets"]) <= 1 and not entry["params"]:      # …and it leaves nothing to decide
                return {"intent": "", "action": told, "target": (entry["targets"] or [""])[0], "args": {}}
        messages, schema = self.intent_messages(speaker, scene_text, gm_input)
        offered = schema["properties"]["action"]["enum"]

        def read(raw):
            data = read_json(raw)
            if not (told and entry):
                data["action"] = pick_from(data.get("action"), offered, "action")
            decision = parse_intent(json.dumps(data), self.ruleset)
            if told and entry:
                decision["action"] = told
            self.check_decision(speaker, decision)
            return decision
        decision = self.ask_model(speaker, "what to do", messages, schema, read)
        if decision["action"] == COMMENT and COMMENT not in self.ruleset.actions:
            # they say it, and are asked again without that option (the same turn, the same undo step)
            self._commented = speaker
            line = self.comment_line(speaker, f"(You wanted to say something: {decision['intent']})" if decision["intent"] else "")
            if line:
                self.agent.append_llm_output(line)
                console.print(escape(line))
                scene_text = f"{scene_text.rstrip()}\n\n{line}\n"
            return self._decide(speaker, scene_text, gm_input)
        decision = self.fit_decision(speaker, decision)
        if decision["action"] != NO_ACTION:
            console.print(f"[dim cyan][decision] {describe_decision(decision, self.ruleset)}[/dim cyan]")
        return decision

    # ------------------------------------------------------------------
    # Start of a turn: automatic rolls (e.g. mobs check whether they're charmed)
    # ------------------------------------------------------------------
    def run_turn_start(self, speaker, prior_answers=None):
        """Run the ruleset's start-of-turn rolls that apply to this speaker.
        Called inside the turn's journal transaction, so undo / retry cover them."""
        rs = self.ruleset
        if not rs.turn_start:
            return
        kind = rs.category_of(self.state_for(speaker))
        for hook in rs.turn_start:
            kinds = hook.get("kinds")
            if kinds and kind not in kinds:
                continue
            action = rs.actions.get(hook.get("action"))
            if action is None:
                continue
            target = ""
            against = hook.get("against")
            if against and against != "none":
                others = [n for n in self.agent.character_names
                          if n != speaker and rs.category_of(self.state_for(n)) == against]
                if not others:
                    continue                      # nobody of that kind at the table
                target = others[0]
            if action.requires is not None and check_requirement(
                    rs, action, speaker, self.state_for(speaker),
                    target or None, self.state_for(target) if target else None) is False:
                continue                          # nothing to do this turn (e.g. not incapacitated)
            self.resolve_and_record(speaker, {"intent": "", "action": action.id,
                                              "target": target, "args": {}}, prior_answers)

    # ------------------------------------------------------------------
    # Resolve (engine) + apply + record
    # ------------------------------------------------------------------
    def resolve_and_record(self, actor_name, decision, prior_answers=None):
        """Resolve one action, apply effects to sheets, write the roll line to the scene.
        Must be called inside a journal transaction. Returns the ActionResult or None."""
        action = decision.get("_action") or self.ruleset.actions.get(decision["action"])
        if action is None:
            return None

        actor_sheet = self.sheet_for(actor_name)
        actor_state = ensure_state(actor_sheet, self.ruleset) if actor_sheet else None

        # --- target ---
        target_name, target_sheet, target_state = None, None, None
        if action.target != "none":
            raw_target = decision.get("target") or ""
            if not raw_target and action.target == "required":
                raw_target = self.ask_dm(f"Target for {actor_name}'s {action.name}?", "text") or ""
            if raw_target:
                if raw_target.lower() in ("self", "myself", "me"):
                    raw_target = actor_name
                matched = self.find_character(raw_target)
                target_name = matched or raw_target
                if matched == actor_name:
                    target_sheet, target_state = actor_sheet, actor_state
                elif matched:
                    target_sheet = self.sheet_for(matched)
                    target_state = ensure_state(target_sheet, self.ruleset)
                elif scst.find_feature(self.load_scene_state(), raw_target):
                    # a thing in the scene (a gate, a desk): no sheet, the GM gives any values
                    target_name = scst.find_feature(self.load_scene_state(), raw_target)
                else:
                    shelf = self.shelf_sheet(raw_target)        # off the table, still has a sheet
                    if shelf is None:
                        made = self.offer_sheet(raw_target)
                        if made:
                            target_name = made
                            shelf = self.sheet_for(made)
                    if shelf is not None:
                        target_name = shelf.name
                        target_sheet = shelf
                        target_state = ensure_state(target_sheet, self.ruleset)

        ground = self.load_ground()
        import battlemap
        try:
            result = resolve_action(
                self.ruleset, action, actor_name, actor_state,
                target_name=target_name, target_state=target_state,
                args=decision.get("args"), ask=self.ask_dm,
                prior_answers=prior_answers, ground=ground, vars=decision.get("_vars"),
                fill={role for role, sh in (("actor", actor_sheet), ("target", target_sheet))
                      if sh is not None and sh.frontmatter.get("fill_on_ask")},
            )
        except (RuleError, battlemap.BattleError) as e:
            console.print(f"[red][rules] {escape(str(e))}[/red]")
            return None

        if result.retargeted:                         # it ended up aimed at someone else
            target_name, target_sheet = result.target, self.sheet_for(result.target)
            target_state = ensure_state(target_sheet, self.ruleset) if target_sheet else None
        # --- apply effects (automatic; /undo reverts) ---
        changed = [(n, _held_ids(before), _held_ids(after)) for n, before, after in
                   ((actor_name, actor_state, result.actor_state), (target_name, target_state, result.target_state))
                   if n and before is not None and after is not None]
        import units as U
        others_before = {n: ensure_state(self.sheet_for(n), self.ruleset) for n in (getattr(result, "others", None) or {})
                         if self.sheet_for(n) is not None}
        went_out = [n for n, before, after in ((actor_name, actor_state, result.actor_state),
                                                (target_name, target_state, result.target_state),
                                                *((n, others_before.get(n), st) for n, st in (getattr(result, "others", None) or {}).items()))
                    if n and before is not None and after is not None
                    and not U.is_out(self.ruleset, before) and U.is_out(self.ruleset, after)]
        txn = self.journal.current
        if actor_sheet and result.actor_state != actor_state:
            if txn:
                txn.snapshot_sheet(actor_sheet.path)
            actor_sheet.set_state(self.ruleset.id, result.actor_state)
        if target_sheet and target_sheet is not actor_sheet and result.target_state != target_state:
            if txn:
                txn.snapshot_sheet(target_sheet.path)
            target_sheet.set_state(self.ruleset.id, result.target_state)
        for oname, ost in (getattr(result, "others", None) or {}).items():   # someone nearby who reacted (reactions.py)
            osheet = self.sheet_for(oname)
            if osheet is not None and ost != ensure_state(osheet, self.ruleset):
                if txn:
                    txn.snapshot_sheet(osheet.path)
                osheet.set_state(self.ruleset.id, ost)
        if result.ground != ground:
            self.save_ground(result.ground)
        for st in (result.spaces or {}).values():     # map places / the world the action changed
            self.save_space(st)
        # Characters who left the scene (a mob fleeing): off the table, undo brings them back.
        leaving = [e for e in result.effects if e.get("kind") == "leave" and not e.get("manual")]
        for e in leaving:
            sheet = actor_sheet if e["who"] == "actor" else target_sheet
            if sheet is None or sheet.path.parent != self.agent.characters_dir:
                continue
            from character_store import folder_of, match_folder, DEFAULT_FOLDER
            root = self.agent.characters_dir.parent
            folder = match_folder(root, folder_of(root, sheet.path, sheet.frontmatter)) or DEFAULT_FOLDER
            new_path = root / folder / sheet.path.name
            if new_path.exists():
                console.print(f"[yellow]{sheet.name} can't leave the table: Characters/{folder}/{sheet.path.name} already exists.[/yellow]")
                continue
            new_path.parent.mkdir(parents=True, exist_ok=True)
            if txn:
                txn.snapshot_sheet(sheet.path)     # restored by undo
                txn.snapshot_sheet(new_path)       # removed by undo
            new_path.write_text(sheet.path.read_text(encoding="utf-8"), encoding="utf-8")
            sheet.path.unlink()
        if leaving:
            self.reload_characters()

        line = result.report()
        console.print(f"[bold yellow]{line}[/bold yellow]")
        if not decision.get("_quiet") or result.rolls or getattr(result, "stories", None):   # a card's event steps: in the scene when they roll or tell
            self.agent.append_to_active_scene(line)
        if result.board:                              # it moved someone on the battle map
            self.save_board(result.board, actor_name)
        acts = [e for e in result.effects if e.get("kind") == "activate"]
        if not decision.get("_quiet") or result.board or acts:   # a card's event steps that only change sheets: no more
            self.battle_settle(actor_name)            # casualties off the map, objectives
            self.phase_order_next([e["name"] for e in acts], {e["name"]: e.get("order") for e in acts if e.get("order")}, by=actor_name,
                                  again={e["name"] for e in acts if e.get("again")})
        self.dice_log.append({
            "who": actor_name, "action": action.name, "target": target_name,
            "rolls": result.rolls, "outcome": result.outcome, "line": line,
            "txn": id(txn) if txn else None,
        })
        del self.dice_log[:-200]
        for n, before, after in changed:                 # conditions and traits that came or went
            self.card_events_for_change(n, before, after)
        story = " ".join(getattr(result, "stories", None) or []) or line
        for n in dict.fromkeys(went_out):                # out of play: their cards' "out" moment, once the action is over
            self.card_events("out", [n], vars={"story": story, "line": line, "by": actor_name})
        return result

    # -- what a condition or trait does when something happens (its "on": {event: [steps]}) --
    def card_events(self, event, names=None, vars=None):
        """Run every held card's steps for `event` (round_start, round_end), for each character
        at the table (or `names`), with that character as the actor."""
        names = list(names) if names is not None else list(self.present_names() if hasattr(self, "present_names") else self.agent.character_names)
        for n in names:
            st = self.state_for(n)
            held = _held_ids(st)
            if hasattr(self.ruleset, "traits_of"):            # their kind and the traits it gives count too
                held |= {("traits", str(t)) for t in self.ruleset.traits_of(st)}
            for kind, tid in sorted(held):
                self._card_event(n, kind, tid, event, vars)

    def card_events_for_change(self, name, before, after):
        for kind, tid in sorted(after - before):
            self._card_event(name, kind, tid, "gained")
        for kind, tid in sorted(before - after):
            self._card_event(name, kind, tid, "removed")

    def _card_event(self, name, kind, tid, event, vars=None):
        import modifiers
        from ruleset import Action
        cards = self.ruleset.conditions if kind == "conditions" else self.ruleset.traits
        steps = modifiers.events(_ci(cards, tid)).get(event)
        if not steps:
            return
        depth = getattr(self, "_card_event_depth", 0)
        if depth >= 3:                                   # a card that keeps giving itself back
            console.print(f"[yellow]{escape(tid)}: {event} stopped (it set off too many others)[/yellow]")
            return
        act = Action(f"{kind[:-1]}:{tid}:{event}", {"name": (_ci(cards, tid) or {}).get("name") or tid,
                                                    "target": "none", "resolve": {"type": "sequence", "steps": steps}})
        act._ruleset = self.ruleset
        self._card_event_depth = depth + 1
        inside = self.journal.current is not None
        if not inside:
            self.journal.begin(f"{name}: {tid} ({event})")
        try:
            self.resolve_and_record(name, {"_action": act, "action": act.id, "target": "", "args": {}, "_quiet": True, "_vars": vars})
            if not inside:
                self.journal.commit()
        except Exception:
            if not inside:
                self.journal.abort()
            raise
        finally:
            self._card_event_depth = depth

    def log_gm_roll(self, expr, result):
        """A /r roll by the GM (private: not written to the scene)."""
        rolls = result.get("rolls") or []
        self.dice_log.append({
            "who": "GM", "action": "Roll", "target": None,
            "rolls": [{"label": "", "formula": expr, "rolls": rolls, "total": result.get("total")}],
            "outcome": None, "line": f"GM rolls {expr} = {result.get('total')}", "txn": None,
        })

    def forget_rolls_of(self, txn):
        """Drop dice-log entries that belonged to an undone transaction."""
        if txn is not None:
            self.dice_log = [d for d in self.dice_log if d.get("txn") != id(txn)]

    # ------------------------------------------------------------------
    # GM commands
    # ------------------------------------------------------------------
    def _split_who(self, arg) -> tuple[str, str]:
        """(who, the rest) of a command. A name with spaces goes in quotes ("Red Fodder" panic 2),
        or as it is when someone at the table is called that: {who} in a step's line becomes it."""
        arg = (arg or "").strip()
        m = re.match(r'["“]([^"”]+)["”]\s*(.*)$', arg, re.S)
        if m:
            return m.group(1).strip(), m.group(2)
        low = arg.lower()
        for n in sorted(self.agent.character_names, key=len, reverse=True):
            if low == n.lower() or low.startswith(n.lower() + " "):
                return n, arg[len(n):].strip()
        who, _, rest = arg.partition(" ")
        return who, rest.strip()

    def _who(self, token, default_active=True):
        token = (token or "").strip().strip('"“”').strip()
        if not token:
            return self.agent.character_names[self.agent.active_character_index] if default_active else None
        try:                                  # place / place:<name> / world (places.py)
            ref = self.space_token(token)
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            return None
        if ref:
            return ref
        name = self.find_character(token)
        if name is None:
            console.print(f"[red]No character matches {token!r}. Use /ls.[/red]")
        return name

    def cmd_sheet(self, arg):
        name = self._who(arg.strip())
        if not name:
            return
        console.print(f"[bold cyan]{name}[/bold cyan] — {self.ruleset.name}")
        console.print(format_state(self.state_for(name)))

    def _edit_state(self, name, label, fn):
        if str(name).startswith("@"):         # a map place or the world
            return self.edit_space(name, label.replace(name, self.space_name(name)), fn)
        sheet = self.sheet_for(name)
        state = ensure_state(sheet, self.ruleset)
        held = _held_ids(state)
        inside = self.journal.current is not None   # e.g. a battle map effect during a turn:
        txn = self.journal.begin(label)              # part of that undo step, which stays open
        try:
            txn.snapshot_sheet(sheet.path)
            fn(state)
            sheet.set_state(self.ruleset.id, state)
            self.card_events_for_change(name, held, _held_ids(state))
            if not inside:
                self.journal.commit()
        except (KeyError, ValueError, IndexError) as e:
            if not inside:
                self.journal.abort()
            console.print(f"[red]Could not edit {name}: {e}[/red]")
            return False
        console.print(f"[green]{label}[/green]")
        return True

    @staticmethod
    def _parse_value(raw):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw

    def cmd_set(self, arg):
        who, rest = self._split_who(arg)
        parts = [who, *rest.split(maxsplit=1)]
        if len(parts) < 3:
            console.print("[red]Usage: /set <who> <path> <value>   e.g. /set Blarg cliches.Barbarian.level 3 · /set \"Red Fodder\" panic 2[/red]")
            return
        name = self._who(parts[0])
        if not name:
            return
        value = self._parse_value(parts[2])
        self._edit_state(name, f"{name}: {parts[1]} = {value}",
                         lambda st: set_path(st, parts[1], value))

    def cmd_mod(self, arg):
        who, rest = self._split_who(arg)
        parts = [who, *rest.split()]
        if len(parts) != 3:
            console.print("[red]Usage: /mod <who> <path> <+n|-n|±dice>   e.g. /mod Blarg hp -3 · /mod Blarg hp -1d6[/red]")
            return
        name = self._who(parts[0])
        if not name:
            return
        amount = parts[2]
        try:
            delta = float(amount)
            delta = int(delta) if delta.is_integer() else delta
        except ValueError:
            import re as _re
            from dice import roll_dice
            m = _re.fullmatch(r"([+-]?)(\d*d\d+(?:[+-]\d+)*)", amount.replace(" ", ""))
            if not m:
                console.print("[red]The amount must be a number like +2 or -1, or dice like -1d6.[/red]")
                return
            rolled = roll_dice(m.group(2))
            delta = -rolled["total"] if m.group(1) == "-" else rolled["total"]
            console.print(f"[cyan]{name}: {m.group(2)} → {rolled.get('rolls', [])} = {rolled['total']}[/cyan]")

        def apply(st):
            before = get_path(st, parts[1])
            set_path(st, parts[1], before + delta, create=False)

        self._edit_state(name, f"{name}: {parts[1]} {delta:+}", apply)

    def _toggle_listed(self, arg, list_key, catalog, word):
        """/cond and /trait: add (+name) or remove (-name) an entry on a sheet."""
        who, rest = self._split_who(arg)
        parts = [who, *rest.split()]
        if len(parts) != 2 or parts[1][:1] not in "+-":
            console.print(f"[red]Usage: /{word[:4] if word == 'condition' else word} <who> +{word} | -{word}[/red]")
            return
        name = self._who(parts[0])
        if not name:
            return
        item = parts[1][1:]
        if name.startswith("@"):              # places and the world have traits only
            list_key = "traits"
            from places import place_sheet
            catalog = place_sheet(self.ruleset)["traits"] if name != "@world" else {}
            word = "place trait"
        if catalog and item not in catalog:
            console.print(f"[yellow]Note: {item!r} isn't a {word} of {self.ruleset.name}.[/yellow]")

        def apply(st):
            items = st.setdefault(list_key, [])
            if parts[1][0] == "+" and item not in items:
                items.append(item)
            elif parts[1][0] == "-" and item in items:
                items.remove(item)

        self._edit_state(name, f"{name}: {parts[1]}", apply)

    def cmd_cond(self, arg):
        self._toggle_listed(arg, "conditions", self.ruleset.conditions, "condition")

    def cmd_trait(self, arg):
        self._toggle_listed(arg, "traits", self.ruleset.traits, "trait")

    def cmd_actions(self, arg):
        if not self.ruleset.actions:
            console.print(f"[yellow]{self.ruleset.name} defines no actions.[/yellow]")
            return
        name = self._who(arg.strip())
        if not name:
            console.print(f"[bold cyan]{self.ruleset.name} actions[/bold cyan]")
            console.print(self.ruleset.actions_prompt_text(None, None))
            return
        import action_table
        avail = action_table.available(self, name)
        on, where = action_table.reasoning_of(self, name)
        console.print(f"[bold cyan]{name} can do right now[/bold cyan]")
        for e in avail:
            aim = f" → {', '.join(e['targets'])}" if e["targets"] and e["target"] != "none" else ""
            console.print(f"- {e['name']}{aim}")
        if not avail:
            console.print("- nothing but talking")
        rows, notes = action_table.table(self, name, avail)
        console.print(f"[bold cyan]Action table[/bold cyan] ({'used: ' if not on else 'not used, '}"
                      f"{'reasoning off' if not on else 'reasons'} — {where})")
        console.print(action_table.table_text(rows, notes))

    def cmd_check(self, arg):
        """/check <who> <action> [param=value ...] [@target]"""
        try:
            parts = shlex.split(arg)
        except ValueError:
            parts = arg.split()
        if len(parts) < 2:
            console.print("[red]Usage: /check <who> <action> [param=value ...] [@target][/red]")
            return
        name = self._who(parts[0])
        if not name:
            return
        action_id = parts[1]
        if action_id not in self.ruleset.actions:
            match = [a for a in self.ruleset.actions if a.startswith(action_id.lower())]
            if len(match) != 1:
                console.print(f"[red]Unknown action {action_id!r}. Try /actions.[/red]")
                return
            action_id = match[0]
        args, target = {}, ""
        for p in parts[2:]:
            if p.startswith("@"):
                target = p[1:]
            elif "=" in p:
                k, v = p.split("=", 1)
                args[k] = v
        decision = {"intent": "", "action": action_id, "target": target, "args": args}
        self.journal.begin(f"{name}: {action_id}")
        try:
            result = self.resolve_and_record(name, decision)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        if result is None:
            console.print("[yellow]Nothing was rolled.[/yellow]")

    # ------------------------------------------------------------------
    # You play: the same turn as a character's, without the LLM
    # ------------------------------------------------------------------
    def played_by_ai(self, name) -> bool:
        """Whose choice is it when `name` has to choose: the group's "Played by" (you / the AI),
        else whoever is playing this turn."""
        entry = self.ruleset.categories.get(self.ruleset.category_of(self.state_for(name))) if self.ruleset.categories else None
        who = entry.get("player") if isinstance(entry, dict) else None
        return who == "ai" if who in ("you", "ai") else bool(getattr(self, "_ai_turn", False))

    def pick_bodies(self, name, cells, lose, board, problem=""):
        """Ask you which bodies fall: indexes into `cells`, or None to leave it to the game. The
        web page asks on the battle map; the terminal doesn't ask."""
        return None

    def casualty_picks(self, board, name, cells, gd, keep):
        """The bodies `name` keeps when its owner picks the casualties (None: the outermost go)."""
        import grid
        import units
        if self.played_by_ai(name):
            return None
        problem, lose = "", len(cells) - keep
        while True:
            gone = self.pick_bodies(name, cells, lose, board, problem)
            if gone is None:
                return None
            gone = {int(i) for i in gone if str(i).isdigit() and int(i) < len(cells)}
            left = [c for i, c in enumerate(cells) if i not in gone]
            if len(gone) != lose:
                problem = f"Pick exactly {lose}."
            elif not units.coherent(grid.grid_of(board.bm), left, gd):
                problem = "That would split the unit: pick others."
            else:
                return left

    def can_do(self, name, aid, on="") -> str:
        """Who `name` could use an action on right now ("Durg (3 squares north)"), "yes" for an
        action without a target, "" when it isn't possible. on: only about that one."""
        import action_table
        stamp = self._battle_stamp()
        if getattr(self, "_can_cache", (None,))[0] != stamp:
            self._can_cache = (stamp, {})
        got = self._can_cache[1]
        if name not in got:
            was, self._goals_off = getattr(self, "_goals_off", False), True      # (who to aim at; not where to go)
            try:
                got[name] = {e["id"]: e for e in action_table.available(self, name)}
            finally:
                self._goals_off = was
        e = got[name].get(aid)
        if not e:
            return ""
        if e["target"] == "none":
            return "yes"
        out = []
        for t in e["targets"]:
            if on and t != on:
                continue
            where = self.battle_where(name, t) if t != name else None
            out.append(f"{t} ({where[1]})" if where else t)
        return ", ".join(out)

    def pick_move(self, name, text, labels, board):
        """Ask you where someone goes (None: the usual question). The web page also takes a click on the map."""
        return None

    def character_picks(self, name, text, labels, prompt=None, board=None, mode=None):
        """A choice a character makes during an action. Played by the AI: their model picks, or the
        dice when they don't reason. Played by you: None, so you are asked. mode (a reaction's
        "answers", reactions.py): "full": their model even when they don't reason; "reasoning":
        their model only when they reason, else the first choice."""
        if not self.played_by_ai(name):
            return self.pick_move(name, text, labels, board) if board is not None else None
        import random
        import action_table
        reasons = name in self.agent.character_names and action_table.reasoning_of(self, name)[0]
        if mode == "reasoning" and not reasons:
            return labels[0]
        if not reasons and mode != "full":
            return random.choice(labels)
        if prompt:
            p = self.custom_prompt(prompt)
            pick, why = self.ask_prompt(prompt, name, [(c, self.option_lines(p, c, name) if c in self.agent.character_names else []) for c in labels], question=text)
            return pick
        facts = getattr(board, "facts", None)
        if facts:
            text += "\n" + "\n".join(f"- {c}: {facts[c]}" for c in labels if c in facts)
        return self._ask_character(name, text, labels)[0]

    def available_now(self, name) -> dict:
        """For the Actions panel: what `name` can do right now, to whom, with which choices."""
        import action_table
        import goals
        rs, state = self.ruleset, self.state_for(name)
        if self.phase_choosing()[0]:               # someone decides who goes next: that's the only thing to do
            c = self.phase_choice()
            return {"name": c["who"], "not_yet": None, "actions": [], "blocked": [], "move": None,
                    "choose": {"title": c["prompt"]["name"], "options": c["options"], "waiting": c["waiting"]}}
        d, st = self.phase_now()
        turn = None
        if d and st.get("order"):
            cur = self._phase_current_name(st)
            if name != cur and not (d["order"] == "alternate" and not st.get("ordered")
                                    and name in self.phase_candidates(d, st)):
                turn = cur
        out = {"name": name, "not_yet": turn, "actions": [], "blocked": [], "move": None}
        offered = self.choices_by_action(name, state)
        no_shot = set(self.no_shot)
        for e in action_table.available(self, name, offered):
            a = rs.actions[e["id"]]
            targets = []
            for t in e["targets"]:
                where = self.battle_where(name, t) if t != name else None
                targets.append({"name": t, "where": where[1] if where else "yourself" if t == name else "",
                                "rel": action_table.relation(self, name, t),
                                "info": action_table.target_info(self, name, a, t)})
            out["actions"].append({
                "id": a.id, "name": a.name, "description": a.description, "info": a.info(name, state), "target": e["target"], "targets": targets,
                "tags": a.raw.get("tags") or [],
                "params": [{"id": p, "label": pd.get("label") or p.replace("_", " "), "description": pd.get("description", ""),
                            "choices": e["params"].get(p), "facts": getattr(e["params"].get(p), "facts", None), "default": pd.get("default"),
                            "moves": isinstance(pd.get("choices"), dict) and bool(pd["choices"].get("moves") or pd["choices"].get("goals"))}
                           for p, pd in a.llm_params().items()
                           if not (isinstance(pd.get("choices"), dict) and pd["choices"].get("avoid"))]})
            hit = goals.avoid_param(a)
            if hit and goals.avoiding(rs):     # shown once a move that crosses bad ground is picked
                pd, words, src = a.params[hit[0]], goals.avoiding(rs), e["params"].get(hit[1])
                out["actions"][-1]["params"].append({"id": hit[0], "label": pd.get("label") or hit[0], "description": pd.get("description", ""),
                    "choices": [words["yes"], words["no"]], "facts": None, "default": None, "moves": False, "avoid": hit[1],
                    "only": list(getattr(src, "round", {}))})
        o = self.phase_decided(name)
        if o and not o.get("open"):
            out["decided"] = {"label": o["label"], "by": o.get("by"), "action": o["action"]}
        from orders import order_param
        for x in out["actions"]:                   # an order's choices depend on who gets it
            p = order_param(rs.actions[x["id"]])
            for q in x["params"]:
                if q["id"] == p:
                    by = {t["name"]: self.order_choices(t["name"], yours=True, split=not goals.avoid_param(rs.actions[x["id"]])) for t in x["targets"]}
                    q["by_target"] = {t: {"choices": list(c), "facts": c.facts, "round": list(c.round)} for t, c in by.items()}
        ids = {x["id"] for x in out["actions"]}
        first = [x["name"] for x in out["actions"] if rs.actions[x["id"]].raw.get("must")]
        for a in rs.actions_for(rs.category_of(state)).values():
            if a.id not in ids and not a.automatic and self.phase_allows(a):
                why = f"{' or '.join(first)} to be done first" if first else "someone in range after moving" if a.id in no_shot else a.requires_text if a.id not in offered and a.requires_text else \
                    "someone in reach to aim at" if a.target == "required" else a.requires_text
                out["blocked"].append({"name": a.name, "needs": why or "something that isn't so right now"})
        if self.battle_for(name) and self.phase_allows("move") and "move" not in rs.actions:
            out["move"] = {"speed": self.battle_speed(name), "choices": self.battle_move_choices(name)}
        return out

    def play_action(self, name, decision) -> bool:
        """You take `name`'s turn: the action you picked, with everything a turn does, in one
        undo step and without any LLM call."""
        if self.phase_choosing()[0]:
            return self._play_choice(decision.get("target") or name)
        now = self.available_now(name)
        if now["not_yet"]:
            console.print(f"[yellow]It's {escape(now['not_yet'])}'s turn.[/yellow]")
            return False
        done = self.carried_out(name)              # under orders: exactly that
        if done:
            decision = self.fit_decision(name, done)
            now["actions"] = [a for a in now["actions"] if a["id"] == decision["action"]]
        aid, target = decision.get("action"), decision.get("target") or ""
        move = aid == "move" and now["move"] is not None
        entry = next((a for a in now["actions"] if a["id"] == aid), None)
        if not move and aid != NO_ACTION and not entry:
            console.print(f"[yellow]{escape(name)} can't do that right now.[/yellow]")
            return False
        if entry and entry["target"] == "required" and target not in [t["name"] for t in entry["targets"]]:
            console.print(f"[yellow]{escape(entry['name'])}: pick one of its targets.[/yellow]")
            return False
        self.journal.begin(f"{name}'s turn")
        try:
            self.battle_stay_effects(name)
            self.phase_turn_start(name)
            self.run_turn_start(name)
            ok = True
            if move:
                ok = bool(self.battle_move(name, str(decision.get("move") or ""), journaled=False))
            elif aid != NO_ACTION:
                args = self.fold_avoid(self.ruleset.actions[aid], decision.get("args") or {},
                                       self.choices_by_action(name, self.state_for(name)).get(aid) or {}, target)
                ok = self.resolve_and_record(name, {"intent": "", "action": aid, "target": target, "args": args}) is not None
            if not ok:                         # cancelled, or it couldn't be done: the turn isn't used up
                self.journal.abort()
                return False
            self.place_turn_done(name)
            self.phase_turn_done(name)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        self.last_turn = None                  # nothing for "try again" to replay
        return True

    def _play_choice(self, pick) -> bool:
        """You decide who goes next."""
        c = self.phase_choice()
        if pick not in [o["label"] for o in c["options"]]:
            console.print(f"[yellow]{escape(c['who'])} decides. Pick one of: {', '.join(o['label'] for o in c['options'])}.[/yellow]")
            return False
        self.journal.begin(f"{c['who']} chooses {pick}")
        try:
            self._write(f"*{self.result_line(c['prompt'], c['who'], pick, '')}*")
            ok = self.phase_pick(pick)
            self.journal.commit() if ok else self.journal.abort()
        except BaseException:
            self.journal.abort()
            raise
        self.last_turn = None
        return ok

    def cmd_act(self, arg):
        """/act <who> <action> [@target] [param=value …]: take their turn yourself (no LLM)."""
        try:
            parts = shlex.split(arg)
        except ValueError:
            parts = arg.split()
        name = self._who(parts[0]) if parts else None
        if not name or len(parts) < 2:
            console.print("[red]Usage: /act <who> <action> [@target] [param=value ...][/red]")
            return
        target = next((p[1:] for p in parts[2:] if p.startswith("@")), "")
        args = dict(p.split("=", 1) for p in parts[2:] if "=" in p and not p.startswith("@"))
        aid = next((a for a in self.ruleset.actions if a.lower() == parts[1].lower()), parts[1])
        self.play_action(name, {"action": aid, "target": self.find_character(target) or target, "args": args,
                                "move": args.get("to", "")})

    def cmd_undo(self, arg):
        txn, notes = self.journal.undo_last(append_note=self.agent.append_to_active_scene)
        if txn is None:
            console.print("[yellow]Nothing to undo.[/yellow]")
            return
        if self.last_turn and self.last_turn.get("txn") is txn:
            self.last_turn = None
        self.forget_rolls_of(txn)
        if any(snap["before"] is None or snap["after"] is None for snap in txn.sheets.values()):
            self.reload_characters()          # a copy was spawned or removed
        if hasattr(self, "phase_sync_active"):
            self.phase_sync_active()          # the turn order is back too: so is whose turn it is
        if hasattr(self, "places_sync"):
            self.places_sync()                # who is where now: no place event fires again for it
            self._just_undone = True
        console.print(f"[green]Undone: {txn.label}[/green]")
        for n in notes:
            console.print(f"[yellow]  {n}[/yellow]")

    def cmd_ruleset(self, arg):
        arg = arg.strip()
        if not arg:
            console.print(f"[bold cyan]Active ruleset: {self.ruleset.name} ({self.ruleset.id})[/bold cyan]")
            console.print("Available: " + ", ".join(list_rulesets(RULESETS_DIR)))
            return
        if arg not in list_rulesets(RULESETS_DIR):
            console.print(f"[red]No ruleset {arg!r} in {RULESETS_DIR}[/red]")
            return
        self.load_ruleset(arg)

    def cmd_mech(self, arg):
        self.mechanics = not self.mechanics
        console.print(f"[cyan]Players choosing actions & rolling: {'ON' if self.mechanics else 'OFF'}[/cyan]")
