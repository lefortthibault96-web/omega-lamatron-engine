# custom_prompts.py — prompts the ruleset defines itself ("prompts" in ruleset.json).
#
#   "prompts": {"who_next": {
#       "name": "Who goes next",
#       "parts": {"stats": false, "surroundings": false},     parts of the usual prompt to leave out
#       "text": "You command the {side}…\n{options}",         what is asked; {options}: the list below
#       "each": {"values": {"fire": spec, …},                 worked out for each option (the actor)
#                "lines": ["{actor.models} models", "could fire at {fire}"]},   a line whose value is empty is left out
#       "result": "{who} activates {choice}. {why}"}}         the line written in the scene
#
# Used by a phase's "chooser" (who goes next, phases.py) and by the ask_character step ("prompt").
# The answer is always one of the options (JSON), with a short reason.
#
# The Comment button (/comment) uses the prompt with the id "comment", else COMMENT below: the
# selected character says something about {last_action}, in plain words. It isn't a turn.

import re

from rich.console import Console
from rich.markup import escape

from answers import pick_from, read_json
from config import CONTEXT_THRESHOLD, MAX_REPLY_SENTENCES
from utils import DEFAULT_MODEL_TOKEN_LIMIT, seen_by, strip_mechanics

console = Console()

# (id, label, role, where it comes from)
PARTS = [
    ("system", "System prompt", "system", "Prompts/system.md"),
    ("character_instructions", "Character instructions", "system", "Prompts/character_instructions.md"),
    ("rules", "Game rules", "system", "the ruleset's rules.md"),
    ("mode", "Mode instructions", "system", "Prompts/submode/<mode>.md"),
    ("phase", "Phase instructions", "system", "the phase's description"),
    ("scene", "Scene so far", "user", "Scenes/Active (trimmed)"),
    ("scene_state", "Scene state", "user", "who is here, the phase, whose turn"),
    ("description", "Character description", "user", "the sheet's text"),
    ("stats", "Character's own stats", "user", "the sheet's numbers"),
    ("memories", "Memories", "user", "what they remember"),
    ("surroundings", "Around them on the battle map", "user", "distances and directions"),
    ("gm", "What you said", "user", "the message box"),
]
PART_IDS = [p[0] for p in PARTS]
# the turn prompts (decide what to do, speak): the same parts, and "happened" (what happened since their last
# turn, in "The GM says": the option story_results). The ruleset's "prompt_parts": {part: false} leaves one out.
TURN_PARTS = [*PART_IDS, "happened"]
COMMENT = {
    "name": "Comment",
    "parts": {"mode": False, "stats": False, "surroundings": False},
    "text": "### What just happened\n{last_action}\n\nYou are {who}. Comment on it out loud, in your own voice: one or two "
            "sentences. Only words and gestures: you take no action now, and you add nothing that didn't happen.",
}
AFTER = {                      # "after_roll": the words, once the dice are thrown (option "speak_after")
    "name": "After the dice",
    "parts": {"character_instructions": False, "mode": False, "stats": False, "surroundings": False},
    "text": "### What you just did\n{action}\n{results}\n\nYou are {who}. This has just happened. Tell it out loud, in character: "
            "what you do and what comes of it, in two to four sentences. Keep to what is written above: nobody else is hurt, "
            "nothing else happens. No dice, no numbers from the rules.",
}
BUILT_IN = {"comment": COMMENT, "after_roll": AFTER}
DEFAULT_TEXT = "{question}\n\n{options}"


def validate(rs) -> list[str]:
    raw = rs.data.get("prompts")
    if raw is None:
        return []
    if not isinstance(raw, dict):
        return ["prompts must be an object: id → {name, parts, text, each}"]
    out = []
    for pid, p in raw.items():
        w = f"prompt {pid}"
        if not isinstance(p, dict):
            out.append(f"{w} must be an object")
            continue
        parts = p.get("parts")
        if parts is not None and (not isinstance(parts, dict) or any(k not in TURN_PARTS or not isinstance(v, bool) for k, v in parts.items())):
            out.append(f"{w}: parts must be true/false for {', '.join(TURN_PARTS)}")
        blocks = p.get("blocks")
        if blocks is not None and (not isinstance(blocks, list) or not all(isinstance(b, dict) and isinstance(b.get("text"), str) for b in blocks)):
            out.append(f"{w}: blocks must be a list of {{if, text, values}}")
        for i, b in enumerate(blocks if isinstance(blocks, list) else []):
            if not isinstance(b, dict):
                continue
            if b.get("if") is not None:
                rs._validate_spec(b["if"], f"{w}, block {i + 1}", out)
            vals = b.get("values")
            if vals is not None and not isinstance(vals, dict):
                out.append(f"{w}, block {i + 1}: values must be name → calculation")
            for k, v in (vals or {}).items() if isinstance(vals, dict) else ():
                if not re.fullmatch(r"[A-Za-z_]\w*", str(k)):
                    out.append(f"{w}, block {i + 1}: value name {k!r} must be one word")
                rs._validate_spec(v, f"{w}, block {i + 1}, value {k}", out)
        for k in ("text", "result", "waiting"):
            if p.get(k) is not None and not isinstance(p[k], str) and not (k == "waiting" and p[k] is False):
                out.append(f"{w}: {k} must be text")
        each = p.get("each")
        if each is not None and not isinstance(each, dict):
            out.append(f"{w}: each must be {{values, lines}}")
        elif each:
            vals = each.get("values") or {}
            if not isinstance(vals, dict):
                out.append(f"{w}: each.values must be name → calculation")
            else:
                for k, v in vals.items():
                    if not re.fullmatch(r"[A-Za-z_]\w*", str(k)):
                        out.append(f"{w}: value name {k!r} must be one word")
                    rs._validate_spec(v, f"{w}, value {k}", out)
            if not isinstance(each.get("lines") or [], list) or not all(isinstance(x, str) for x in each.get("lines") or []):
                out.append(f"{w}: each.lines must be a list of texts")
            if not isinstance(each.get("ordered") or [], list) or not all(isinstance(x, str) for x in each.get("ordered") or []):
                out.append(f"{w}: each.ordered must be a list of texts")
    return out


class PromptsMixin:
    def turn_prompt_id(self, name=None) -> str:
        """The prompt that builds `name`'s turns: a card's "Use another prompt", else the running phase's
        "prompt", else "turn" (the usual one)."""
        if name and getattr(self, "ruleset", None) is not None and name in self.agent.character_names:
            from rules_engine import used_prompt
            u = used_prompt(self.ruleset, name, self.state_for(name))
            if u and u in (self.ruleset.data.get("prompts") or {}):
                return u
        d = self.phase_now()[0] if hasattr(self, "phase_now") else None
        return d["prompt"] if d and d.get("prompt") else "turn"

    def prompt_order(self, pid) -> list:
        """The order a prompt's own text ("self") and the cards' lines go in (drag to order on the Prompts page)."""
        if pid == "turn":
            o = self.ruleset.data.get("turn_order")
        else:
            p = (self.ruleset.data.get("prompts") or {}).get(pid)
            o = p.get("order") if isinstance(p, dict) else None
        return [x for x in o if isinstance(x, str)] if isinstance(o, list) else []

    def prompt_lines(self, name, pid, own) -> list[str]:
        """The prompt's own text (`own`, a list of texts) and the cards' lines for `name`, in the prompt's order:
        those it doesn't list come after its own text, in sheet order."""
        from rules_engine import card_lines
        cards = card_lines(self.ruleset, name, self.state_for(name), pid) if name in self.agent.character_names else []
        if not cards:
            return list(own)
        order = self.prompt_order(pid)
        if "self" not in order:
            order = ["self", *order]
        pos = {k: i for i, k in enumerate(order)}
        items = [(pos["self"], 0, t) for t in own]
        for j, (k, t) in enumerate(cards):
            items.append((pos.get(k, pos["self"]), 1 + j, t))
        items.sort(key=lambda x: (x[0], x[1]))
        return [t for _, _, t in items]

    def turn_part(self, k, name=None) -> bool:
        """Is this part in the turn prompts (decide, speak)? The prompt that builds `name`'s turns ("parts")
        says first; then the ruleset's "prompt_parts"; on by default."""
        pid = self.turn_prompt_id(name)
        p = (self.ruleset.data.get("prompts") or {}).get(pid) if pid != "turn" else None
        if isinstance(p, dict) and isinstance(p.get("parts"), dict) and k in p["parts"]:
            return p["parts"][k] is not False
        pp = self.ruleset.data.get("prompt_parts") if isinstance(self.ruleset.data.get("prompt_parts"), dict) else {}
        return pp.get(k, True) is not False

    def custom_prompt(self, pid) -> dict:
        p = (self.ruleset.data.get("prompts") or {}).get(pid) if isinstance(self.ruleset.data.get("prompts"), dict) else None
        p = p if isinstance(p, dict) else BUILT_IN.get(pid) or {}
        return {"id": pid, "name": p.get("name") or pid or "Choice", "parts": p.get("parts") or {},
                "text": p.get("text") or DEFAULT_TEXT, "why": p.get("why") is not False, "waiting": p.get("waiting"), "result": p.get("result"),
                "each": p.get("each") if isinstance(p.get("each"), dict) else {}}

    # -- what is said about each option ---------------------------------------
    def option_lines(self, p, name, chooser, note="", action=None, targets=(), lines=None) -> list[str]:
        """The prompt's lines for one character (an option): {actor…} is them, {target…} the one
        who chooses, {note}, {description} and the prompt's own values. When the option is
        an action: {doing} (its id), {action}, {about} (its description), {targets} (whom, with
        where they are and the action's target_info)."""
        import action_table
        from rules_engine import ActionContext, RuleError, _Missing, evaluate
        from ruleset import Action
        state = self.state_for(name) if name in self.agent.character_names else None
        values, lines = p["each"].get("values") or {}, (p["each"].get("lines") or []) if lines is None else lines
        ctx = ActionContext(self.ruleset, Action("_prompt", {"name": p["name"]}), name, state,
                            chooser, self.state_for(chooser) if chooser in self.agent.character_names else None)
        sheet = self.sheet_for(name) if state is not None else None
        desc = re.sub(r"^#+ .*$", "", sheet.body if sheet else "", flags=re.M).strip()
        ctx.vars.update(description=" ".join(desc.split()), note=note)
        a = self.ruleset.actions.get(action)
        whom = []
        for t in targets if a else ():
            where = self.battle_where(name, t) if t != name else None
            bits = [b for b in (where[1] if where else "", action_table.target_info(self, name, a, t)) if b]
            whom.append(f"{t} ({', '.join(bits)})" if bits else t)
        ctx.vars.update(doing=a.id if a else "", action=a.name if a else "", about=(a.description or "") if a else "",
                        targets=", ".join(whom))
        optional = {"note", "description", "doing", "action", "about", "targets", *values}
        for k, spec in values.items():
            try:
                v = evaluate(spec, ctx)
            except (RuleError, _Missing, ValueError, TypeError, KeyError, ZeroDivisionError) as e:
                console.print(f"[yellow]Prompt {escape(p['name'])}, {escape(k)} for {escape(name)}: {escape(str(e))}[/yellow]")
                v = ""
            ctx.vars[k] = "" if v is None or v is False else v
        out = []
        for line in lines:
            used = [m.strip() for m in re.findall(r"\{([^{}]+)\}", line)]
            if any(u in optional and ctx.vars.get(u) in ("", 0) for u in used):
                continue                       # nothing to say here
            try:
                out.append(str(ctx.render(line)).strip())
            except (RuleError, _Missing):
                continue
        return [x for x in out if x]

    # -- the prompt -----------------------------------------------------------
    def prompt_sections(self, p, name, options, waiting=(), question="", gm_input="", asks=(), extra=None, look=False) -> list[tuple]:
        """[(role, label, source, text)]. look: only to show it (no summary is written). asks: other choices made in the same answer [(key, label,
        description, choices)]; extra: more {words} for the text. options / waiting: [(label, [lines])]; waiting ones are
        shown but can't be picked. options None: a free answer, in plain words."""
        use = lambda k: p["parts"].get(k, True) is not False                       # noqa: E731
        src = {i: s for i, _, _, s in PARTS}
        lab = {i: n for i, n, _, _ in PARTS}
        out = []

        def add(k, text):
            role = next(r for i, _, r, _ in PARTS if i == k)
            if use(k) and str(text or "").strip():
                out.append((role, lab[k], src[k], text))
        add("system", self.SYSTEM_PROMPT.strip())
        add("character_instructions", "### Character Instructions\n" + self.CHARACTER_INSTRUCTIONS.strip())
        if self.ruleset.rules_text:
            add("rules", "### Game rules\n" + self.ruleset.rules_text.strip())
        if (self.submode_instruction_text or "").strip():
            add("mode", "### Submode Instructions\n" + self.submode_instruction_text.strip())
        add("phase", self.phase_instructions().strip())
        out = out or [("system", "System prompt", "built in", f"You play {name}." + (" Answer in JSON." if options is not None else ""))]
        user = []
        out_sys = out
        out = user
        add("scene_state", "### Scene state\n" + (self.scene_state_text() + self.phase_status_text(name) + self.place_status_text(name)).strip())
        sheet = self.sheet_for(name)
        if sheet is not None:
            add("description", f"### Your character: {name}\n" + self.prompt_description(name, p["id"]))
            add("stats", f"### Your current stats ({self.ruleset.name})\n" + self.prompt_state(self.state_for(name), name, p["id"]))
            add("memories", self.memory_prompt_text(name))
        around = self.battle_surroundings(name) if use("surroundings") and self.battle_for(name) else []
        import wording
        add("surroundings", f"### {wording.say(self.ruleset, 'around_heading_short')}\n" + "\n".join(f"- {a}" for a in around) if around else "")
        add("gm", f"The GM says:\n{gm_input.strip()}" if gm_input.strip() else "")

        def block(title, lines):
            return f"- {title}" + "".join(f"\n    {x}" for x in lines)
        listed = "\n".join(block(t, ls) for t, ls in options or ())
        if waiting and p.get("waiting") is not False:
            listed += "\n\n" + (p.get("waiting") or "Not possible right now:") + "\n" + "\n".join(block(t, ls) for t, ls in waiting)
        d, st = self.phase_now()
        words = {"who": name, "question": question, "options": listed, "last_action": self.last_action(name) or "(nothing yet)", "phase": d["name"] if d else "",
                 "round": st.get("round", 1) if st else "", "side": self.ruleset.category_name(self.ruleset.category_of(self.state_for(name)))}
        words.update(extra or {})
        text = re.sub(r"\{(\w+)\}", lambda m: str(words[m.group(1)]) if m.group(1) in words else m.group(0), p["text"]).strip()
        if options is not None and "{options}" not in p["text"]:
            text += "\n\n" + listed
        if sheet is not None:                          # the cards' own lines, in the prompt's order
            text = "\n\n".join(x for x in self.prompt_lines(name, p["id"], [text]) if x)
        out.append(("user", p["name"], "the ruleset's prompt", text))
        if options is not None:
            out.append(("user", "Turn instructions", "built in",
                        f"You are {name}. Pick exactly one of: {' | '.join(t for t, _ in options)}\n"
                        + "".join(f"Also answer {k} ({d or lab}): {' | '.join(ch)}\n" for k, lab, d, ch in asks)
                        + f"Answer with JSON only: {', '.join(['choice', *[a[0] for a in asks]])}" + (", why (a few words)." if p.get("why", True) else ". No reasons.")))
        if use("scene"):
            scene = self.scene_within(name, [s[3] for s in out_sys + out], look)
            if scene.strip():
                out.insert(0, ("user", lab["scene"], src["scene"], "Here is the scene so far:\n" + scene))
        return out_sys + out

    def scene_within(self, name, texts, look=False) -> str:
        """The scene as `name` saw it, for a prompt whose other parts are `texts`: like every prompt, the
        older checkpoints as summaries, written now if there's no room (batch.py, turns.py)."""
        prompts, viewer = [{"content": t} for t in texts], self.scene_viewer(name, False)
        if look:
            from prompt_preview import _scene_for_preview
            text, self.scene_note = _scene_for_preview(self, prompts, "", viewer)
            return text
        from turns import dynamic_summarize_scene
        return dynamic_summarize_scene(pm=self.pm, batcher=self.batcher, agent=self.agent, system_prompts=prompts, viewer=viewer)[0]

    @staticmethod
    def prompt_messages(sections) -> list[dict]:
        join = lambda role: "\n\n".join(t.strip() for r, _, _, t in sections if r == role)      # noqa: E731
        return [{"role": "system", "content": join("system")}, {"role": "user", "content": join("user")}]

    # -- a comment on the last action ------------------------------------------
    def last_action(self, viewer) -> str:
        """The last roll line of the scene with its effects, when `viewer` was there to see it
        (a roll carries no seen mark: the line said just before it does)."""
        lines = self.agent.read_active_scene().splitlines()
        for i in range(len(lines) - 1, -1, -1):
            if not lines[i].startswith("🎲"):
                continue
            said = next((x for x in reversed(lines[:i]) if x.strip() and not x.startswith((" ", "🎲", "#", "🖼"))), "")
            seen = seen_by(said)
            if seen is not None and viewer not in seen:
                continue
            out = [lines[i][1:].strip()]
            for x in lines[i + 1:]:
                if not (x.startswith("   ") and x.strip()):
                    break
                out.append("- " + x.strip())
            return "\n".join(out).replace("**", "")
        return ""

    def comment_line(self, name, direction="") -> str:
        """What `name` says about the last action ("" : nothing). Nothing is written."""
        from ollama_ttrpg_agent import clip_sentences      # (that module imports this one)
        msgs = self.prompt_messages(self.prompt_sections(self.custom_prompt("comment"), name, None, gm_input=direction))
        reply = self.agent.chat(msgs, stop=self.speaker_stops(name))
        reply = self.normalize_llm_output(clip_sentences(reply, MAX_REPLY_SENTENCES), name)
        return reply if reply.split(" : ", 1)[-1].strip() else ""

    def comment(self, name=None, direction="") -> bool:
        """`name` (else the selected character) comments on the last action. No decision, no roll, and
        not a turn: whoever's go it was still has it. One undo step; "try again" asks once more."""
        names = self.agent.character_names
        if not names:
            console.print("[red]No characters in Characters/Active — add a sheet there first.[/red]")
            return False
        name = name or names[self.agent.active_character_index]
        reply = self.comment_line(name, direction)
        if not reply:
            console.print(f"[yellow]{escape(name)} had nothing to say.[/yellow]")
            return False
        txn = self.journal.begin(f"{name}'s comment")
        try:
            self.agent.append_llm_output(reply)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        console.print(escape(reply))
        self.last_turn = {"txn": txn, "user_input": direction, "speaker_index": names.index(name),
                          "submode": self.current_submode, "answers": {}, "private_to": None, "comment": name}
        self.phase_sync_active()               # in an ordered phase, back to whoever's go it is
        return True

    def cmd_comment(self, arg):
        """/comment [@Name] [direction]"""
        name, text = None, (arg or "").strip()
        if text.startswith("@"):
            name, text = self._match_table_name(text[1:])
            if not name:
                console.print("[red]Usage: /comment \\[@Name] \\[direction]. Name must be at the table.[/red]")
                return
        self.comment(name, (text or "").strip())

    def ask_prompt(self, pid, name, options, waiting=(), question="", gm_input="") -> tuple[str, str]:
        """`name`'s model picks one of the options. Returns (label, why)."""
        return self.ask_prompt_more(pid, name, options, waiting, question, gm_input)[:2]

    def ask_prompt_more(self, pid, name, options, waiting=(), question="", gm_input="", asks=(), about="") -> tuple[str, str, dict]:
        """The same, with other choices made in one answer (asks: [(key, label, description, choices)]).
        about: {about} in the prompt's text. Returns (label, why, {key: choice}); no why when the
        prompt has "why": false."""
        labels, p = [t for t, _ in options], self.custom_prompt(pid)
        msgs = self.prompt_messages(self.prompt_sections(p, name, options, waiting, question, gm_input, asks, {"about": about}))
        props = {"choice": {"type": "string", "enum": labels}, **{k: {"type": "string", "enum": list(ch)} for k, _, _, ch in asks},
                 **({"why": {"type": "string"}} if p["why"] else {})}
        def read(raw):
            data = read_json(raw)
            pick = pick_from(data.get("choice"), labels, "choice")
            more = {k: pick_from(data.get(k), ch, k) for k, _, _, ch in asks}
            return pick, " ".join(str(data.get("why") or "").split())[:200] if p["why"] else "", more
        return self.ask_model(name, p["name"], msgs, {"type": "object", "properties": props, "required": list(props)}, read)

    # -- the dice before the words -----------------------------------------------
    def after_words(self, name, result) -> dict:
        """{action} and {results} for the "after_roll" prompt: what the rules told them ("tell"),
        else the roll line in plain words."""
        from utils import result_text
        tells = [t for n, t in result.tells if n == name and t.strip()]
        told = bool(tells)
        if not tells:
            plain = result_text(result.report().splitlines())
            tells = [plain.strip("()")] if plain else ["It's done."]
        o = self.phase_decided(name)
        aimed = result.target and result.target != name
        # (told what happened: who it really hit, and not the aim they set out with)
        did = o["label"] if o and not told else result.action.name + (f" → {result.target}" if aimed else "")
        more = [] if told else [] if o else [str(v) for k, v in result.params.items() if isinstance(v, str) and k in result.action.llm_params()]
        if more:
            did += f" ({'; '.join(more)})"
        from orders import order_param
        key = order_param(result.action)
        if key:                                      # what the one who orders should know about that action
            label = str(result.params.get(key) or "")
            a = max((a for a in self.ruleset.actions.values() if label.startswith(a.name)), key=lambda a: len(a.name), default=None)
            if a and a.raw.get("order_note"):
                from rules_engine import ActionContext, RuleError, _Missing, value_of
                who = result.target or name
                try:
                    note, state = a.raw["order_note"], self.state_for(who) or {}
                    note = value_of(self.ruleset, a, note, who, state) if isinstance(note, dict) else note
                    tells.append(ActionContext(self.ruleset, a, who, state).render(str(note or "")))
                except (RuleError, _Missing) as e:
                    console.print(f"[yellow]{escape(a.name)}: order_note: {escape(str(e))}[/yellow]")
        return {"action": did + (f" (ordered by {o['by']})" if o and o.get("by") else ""), "results": "\n".join(f"- {t}" for t in tells)}

    def after_messages(self, name, result, gm_input="") -> list[dict]:
        return self.prompt_messages(self.prompt_sections(self.custom_prompt("after_roll"), name, None, gm_input=gm_input,
                                                         extra=self.after_words(name, result)))

    def result_line(self, p, who, choice, why) -> str:
        words = {"who": who, "choice": choice, "why": why}
        return " ".join(re.sub(r"\{(who|choice|why)\}", lambda m: words[m.group(1)], p["result"] or "{who} chooses {choice}. {why}").split())
