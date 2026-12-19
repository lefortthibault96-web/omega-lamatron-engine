#!/usr/bin/env python3
import re
from pathlib import Path
from rich.console import Console
from rich.markup import escape
from snitch import SnitchEditor, write_vault_file, run_snitch_auto_detection
from dice import roll_dice
from LLM import OllamaAgent
from Prompt_Manager2000 import PromptManager
from config import (vault_root, characters_dir, scenes_active_dir, prompts_dir, HELP_LINES,
                    FULL_CHECKPOINTS_TO_KEEP, MIN_SUMMARY_CHECKPOINTS_TO_KEEP, MAX_REPLY_SENTENCES)
from turns import (close_older_checkpoints, collapse_checkpoints, dynamic_summarize_scene, ensure_current_checkpoint,
                   forget_summaries, next_checkpoint_header, renumber_checkpoints, scene_has_text,
                   summarize_finished_checkpoints, write_scene)
from batch import BatchManager
from utils import SceneDocument, read_vault_file, DEFAULT_MODEL_TOKEN_LIMIT, check_context_usage, remove_empty_checkpoints
from commands import build_default_registry, CommandParser
from mechanics import MechanicsMixin
from images import ImagesMixin
from player_turn import ASK_GM, GO, NO_ACTION, describe_decision
from scene_state import SceneStateMixin
from memory import MemoryMixin
from groups import GroupsMixin
from map import MapMixin
from battlemap import MOVE, BattleMixin
from phases import PhaseMixin
from battles import BattlesMixin
from answers import AnswersMixin
from custom_prompts import PromptsMixin
from orders import OrdersMixin
from places import PlacesMixin

# ---------- Configuration ----------
active_char = None
GM_input = ""
console = Console()

# End of a sentence: . ! ? … (repeated), then any closing quote/bracket/asterisk,
# then a space or the end of the text.
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’»)\]*_]*(?=\s|$)")


def clip_sentences(text: str, max_sentences: int) -> str:
    """Keep the first `max_sentences` sentences of `text` (0 or less = keep all)."""
    if max_sentences <= 0:
        return text
    for count, match in enumerate(_SENTENCE_END.finditer(text), start=1):
        if count == max_sentences:
            return text[:match.end()].rstrip()
    return text

# ---------- Command Processing ----------
class GMInterface(MechanicsMixin, ImagesMixin, SceneStateMixin, MemoryMixin, GroupsMixin, MapMixin, BattleMixin,
                  PhaseMixin, PlacesMixin, BattlesMixin, PromptsMixin, OrdersMixin, AnswersMixin):
    def __init__(self, agent: OllamaAgent, prompt_manager: PromptManager,
                 current_submode: str = "roleplay"):

        self.agent = agent
        self.pm = prompt_manager
        self.current_submode = current_submode
        self.submode_instruction_text = self.pm.submode(current_submode)
        # Cached base prompts
        self.SYSTEM_PROMPT = self.pm.system_prompt()
        self.CHARACTER_INSTRUCTIONS = self.pm.character_instructions()
        self.batcher = BatchManager(self.agent)
        import rules_engine
        rules_engine.SPACE_SOURCE = self.space_for       # place.* / world.* in formulas (places.py)
        rules_engine.BOARD_SOURCE = self.board_for       # the battle map in formulas and actions (units.py)
        rules_engine.STATE_SOURCE = self.state_for
        rules_engine.PHASE_SOURCE = self.phase_values      # phase.* in formulas (phases.py)
        rules_engine.LIST_SOURCE = self.list_source        # who a "list" can name
        rules_engine.GROUP_OF = self.group_entity_of        # "side": the faction someone belongs to
        rules_engine.GROUP_NAMES = self.group_entities      # every faction at the table
        rules_engine.BRING_IN = self.bring_in               # a list's entries come into play
        import ruleset as _rs
        _rs.GROUP_STATE = lambda cat: self.state_for(self.group_entity(cat)) if self.group_entity(cat) else None
        rules_engine.CAN_DO = self.can_do
        rules_engine.CHARACTER_PICKS = self.character_picks
        rules_engine.CASUALTY_PICKS = self.casualty_picks
        rules_engine.MOVE_CHOICES = self.battle_move_choices
        rules_engine.GOAL_CHOICES = self.goal_choices
        rules_engine.ORDER_CHOICES = lambda name: self.order_choices(name, yours=True, split=False)
        self.retry_feedback = []
        self.auto_mode = False

        # Expose console on the instance so commands.py can use gm.console
        self.console = console

        # Command system
        self.registry = build_default_registry()
        self.parser = CommandParser(self.registry)

        # Rules layer (ruleset pack, sheets, undo journal)
        self.init_mechanics()

        # Who sees appended scene lines (marks them while someone is out of the scene)
        self._private_to = None
        self.agent.seen_provider = self.current_witnesses
        # Memories are taken before any checkpoint gets summarized (turns.py calls this)
        self.agent.before_summarize = self.remember_finished_checkpoints
        self.journal.after_commit = self._finish_checkpoint      # a phase's automatic checkpoints
        self.phase_resume()                  # a phase was running when the game was closed

    # ------------------- CORE LLM HELPER -------------------
    def _send_to_llm(self, user_input: str, *, append_gm: bool = True,
                     base_input: str | None = None, prior_answers: dict | None = None,
                     gm_label: str = "GM"):
        """
        One player turn:
          1. (optional) the player DECIDES an action — structured JSON, low temperature
          2. the player SPEAKS in character, knowing what they decided
          3. the engine RESOLVES the action: rolls, DM questions, effects on sheets
        Everything after the GM's line is one undo/retry transaction.
        """
        if not self.agent.character_names:
            console.print("[red]No characters in Characters/Active — add a sheet there first.[/red]")
            return

        if append_gm:
            # A new message starts a fresh retry cycle
            self.retry_feedback = []
            if user_input.strip():
                self.agent.append_to_active_scene(f"{gm_label} : {user_input}")

        if self.phase_choosing()[0] and self.current_submode != "group" and not self._private_to:
            self._decide_next(user_input, base_input)
            return
        d, st = self.phase_now()                # sides take turns: only who can act now
        if d and d["order"] == "alternate" and st.get("order") and self.current_submode != "group" and not self._private_to:
            who = self.agent.character_names[self.agent.active_character_index]
            if not self.phase_choose(who):
                self._set_active(self._phase_current_name(st))
        speaker_index = self.agent.active_character_index
        speaker_name = self.agent.character_names[speaker_index]
        said = user_input                       # (a retry asks with this again)
        if not self._private_to and self.current_submode != "group":
            user_input = self.with_orders(speaker_name, user_input)      # why the chooser sent them
        group = self.current_submode == "group"
        active_char_sheet_text = "" if group else self.character_prompt_text(speaker_name)
        use_mechanics = self.mechanics and not group and self.ruleset.has_mechanics

        # ======================================================
        # Build dynamically summarized scene for LLM.
        # The budget is computed from the REAL prompts (voice and, if used,
        # decision) with an empty scene — whichever is larger.
        # ======================================================
        budget_prompts = self._build_messages(
            scene_text="", user_input=user_input,
            speaker_name=speaker_name, character_sheet=active_char_sheet_text,
        )
        import action_table
        reasons = use_mechanics and action_table.reasoning_of(self, speaker_name)[0] \
            and not self.carried_out(speaker_name) and not self.order_action(speaker_name)
        if reasons:
            intent_budget, _ = self.intent_messages(speaker_name, "", user_input)
            count = lambda ms: sum(self.agent.count_tokens_string(m["content"]) for m in ms)  # noqa: E731
            if count(intent_budget) > count(budget_prompts):
                budget_prompts = intent_budget

        candidate_text, included_summaries, included_fulls = dynamic_summarize_scene(
            pm=self.pm,
            batcher=self.batcher,
            agent=self.agent,
            system_prompts=budget_prompts,
            viewer=self.scene_viewer(speaker_name, group),   # only what this character saw
        )
        collapsed_scene = candidate_text

        # ======================================================
        # The turn itself (journaled: retry and /undo revert all of it)
        # ======================================================
        txn = self.journal.begin(f"{'Group' if group else speaker_name}'s turn")
        result = None
        try:
            in_order = not group and not self._private_to      # a private aside isn't a turn
            if not group:                  # battle map: the areas they stand in ("while inside")
                self.battle_stay_effects(speaker_name)
            if in_order:                   # the phase's start-of-turn hooks
                self.phase_turn_start(speaker_name)
            # --- 1. Decide ---
            decision = None
            voice_input = user_input
            if use_mechanics:
                if not group:
                    self.run_turn_start(speaker_name, prior_answers)
                decision = self.decide(speaker_name, collapsed_scene, user_input)
                plan = describe_decision(decision, self.ruleset)
                if plan:
                    voice_input = (
                        f"{user_input}\n\n(What you decided to do: {plan}. Act it out in character "
                        "— words and attempted action only. Do not describe the result or any dice."
                        f"{self.who_is_who(speaker_name, plan)})"
                    ).strip()

            # --- 1b. The dice before the words ("speak_after"): they tell what really happened
            after = bool(decision) and self.option("speak_after") and not self._private_to \
                and decision["action"] in self.ruleset.actions
            if after:
                self._ai_turn = True
                try:
                    result = self.resolve_and_record(speaker_name, decision, prior_answers)
                finally:
                    self._ai_turn = False
                after = result is not None

            # --- 2. Speak ---
            if not group:
                # Re-read: start-of-turn rolls may have changed the stats, and the
                # decide call already sent the fresh sheet (same text = cache reuse).
                active_char_sheet_text = self.character_prompt_text(speaker_name)
            messages = self.after_messages(speaker_name, result, said) if after else self._build_messages(
                scene_text=collapsed_scene, user_input=voice_input,
                speaker_name=speaker_name, character_sheet=active_char_sheet_text,
            )
            label = "Group" if group else speaker_name

            tokens_used, breakdown = self.agent.count_tokens(
                messages, model_to_use=self.agent.model, return_breakdown=True
            )
            console.print(f"[Token Usage] {tokens_used} tokens: {breakdown}")
            self.agent._last_token_usage = tokens_used
            check_context_usage(tokens_used, DEFAULT_MODEL_TOKEN_LIMIT)

            response = self.agent.chat(messages, stop=self.speaker_stops(speaker_name, group))
            if not group:
                response = clip_sentences(response, MAX_REPLY_SENTENCES)
            char_response = self.normalize_llm_output(response, label)
            console.print(char_response)
            self.agent.append_llm_output(char_response)

            # --- 3. Resolve ---
            asked = {}
            if after:
                pass                           # already done
            elif decision and decision["action"] == ASK_GM and ASK_GM not in self.ruleset.actions:
                asked = self.answer_question(speaker_name, decision, prior_answers)
            elif decision and decision["action"] == GO and GO not in self.ruleset.actions:
                asked = self.resolve_go(speaker_name, decision, prior_answers)
            elif decision and decision["action"] == MOVE and MOVE not in self.ruleset.actions:
                asked = self.resolve_move(speaker_name, decision, prior_answers)
            elif decision and decision["action"] != NO_ACTION:
                self._ai_turn = True               # choices inside the action are the characters' own
                try:
                    result = self.resolve_and_record(speaker_name, decision, prior_answers)
                finally:
                    self._ai_turn = False

            if in_order:                   # the place's "turn" steps; end-of-turn hooks; the next one's turn
                self.place_turn_done(speaker_name)
                self.phase_turn_done(speaker_name)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise

        self.last_turn = {
            "txn": txn,
            "user_input": base_input if base_input is not None else said,
            "speaker_index": speaker_index,
            "submode": self.current_submode,
            "answers": {**(dict(result.answers) if result else dict(prior_answers or {})), **asked},
            "private_to": self._private_to,
        }

    def _decide_next(self, user_input, base_input=None):
        """Nobody's turn yet: the phase's chooser decides who goes next (custom_prompts.py)."""
        who = self._phase_current_name(self.phase_now()[1])
        self._set_active(who)
        idx, mode = self.agent.active_character_index, self.current_submode
        txn = self.journal.begin(f"{who} decides")
        try:
            if not self.chooser_turn(user_input):      # it couldn't be done: still theirs to decide
                self.journal.abort()
                return
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        self.last_turn = {"txn": txn, "user_input": base_input if base_input is not None else user_input,
                          "speaker_index": idx, "submode": mode, "answers": {}, "private_to": None}

    # ------------------- AUTO NEXT -------------------
    def auto_next_character(self):
        d, st = self.phase_now()
        if not (d and st.get("order")):      # an ordered phase moves on by itself after each turn
            self.next_character()
        self._send_to_llm("")

    def show_help(self):
        for line in HELP_LINES:
            console.print(line, markup=False, highlight=False)
        return HELP_LINES
    
    def _build_messages(self, scene_text, user_input, speaker_name, character_sheet,
                        submode=None, submode_instructions=None):
        """Build the message stack for the current (or given) submode."""
        submode = submode or self.current_submode
        if submode == "group":
            return self.pm.build_group_messages(
                agent=self.agent,
                system_prompt=self.SYSTEM_PROMPT,
                scene_text=scene_text,
                user_input=user_input,
                scene_state=self.scene_state_text() + self.phase_status_text() + self.place_status_text(),
                present=self.group_speakers(),       # "/g mobs": only the mobs here
            )
        h = self.turn_head(speaker_name, submode, submode_instructions)
        return self.pm.build_single_character_messages(
            system_prompt=h["system"], character_instructions=h["character_instructions"],
            submode_instructions=h["mode"], character_sheet=character_sheet, speaker_name=speaker_name,
            scene_text=scene_text if self.turn_part("scene", speaker_name) else None, user_input=user_input,
            rules_text=h["rules"], scene_state=h["scene_state"],
        )

    def turn_head(self, speaker_name, submode=None, submode_instructions=None) -> dict:
        """The pieces both turn calls (decide, speak) start with, as the ruleset's "prompt_parts" allow."""
        on = lambda k: self.turn_part(k, speaker_name)      # noqa: E731
        mode = (submode_instructions if submode_instructions is not None else self.submode_instruction_text) if on("mode") else ""
        return {"system": self.SYSTEM_PROMPT if on("system") else "",
                "character_instructions": self.CHARACTER_INSTRUCTIONS if on("character_instructions") else "",
                "mode": (mode or "") + (self.phase_instructions() if on("phase") else ""),
                "rules": self.rules_in_prompt(submode) if on("rules") else "",
                "scene_state": (self.scene_state_text() + self.phase_status_text(speaker_name)
                                + self.place_status_text(speaker_name)) if on("scene_state") else ""}

    # ------------------- SHARED PROMPT HEAD (prompt cache) -------------------
    def rules_in_prompt(self, submode=None) -> str:
        """The ruleset text, when this turn uses mechanics.
        It sits in the shared system prompt of BOTH calls (decide and speak), so
        Ollama can reuse the cached prompt between them instead of re-reading it."""
        submode = submode or self.current_submode
        if not (self.mechanics and submode != "group" and self.ruleset.has_mechanics):
            return ""
        return self.ruleset.rules_text or ""

    def shared_prompt_head(self, speaker_name, scene_text, character_sheet):
        """(system, user_head): the part that decide and speak have in common.
        Order matters for Ollama's prompt cache: what changes least comes first
        (instructions, rules), then the scene (only grows at the end), then the
        character, so switching speaker only re-reads the last part."""
        h = self.turn_head(speaker_name)
        system = self.pm.shared_system(h["system"], h["character_instructions"], h["mode"], h["rules"])
        user_head = (self.pm.scene_block(scene_text if self.turn_part("scene", speaker_name) else None)
                     + self.pm.state_block(h["scene_state"])
                     + self.pm.character_block(speaker_name, character_sheet))
        return system, user_head

    def speaker_stops(self, speaker_name, group=False) -> list[str]:
        """Where generation must end: a new 'GM :' line, or (single-character
        modes) a line labelled with another character's name."""
        stops = ["\nGM :", "\nGM:", "\nGM (", "\n🎲"]
        if group:
            return stops                   # in group mode every character speaks
        own = set(speaker_name.split()) | {speaker_name}
        for name in self.agent.character_names:
            if name == speaker_name:
                continue
            labels = {name}
            first = name.split()[0]
            if len(first) > 2 and first not in own:
                labels.add(first)          # "Blarg :" as well as "Blarg Smashfist :"
            for label in labels:
                stops += [f"\n{label} :", f"\n{label}:"]
        return stops + [f"\n({n} —" for n in self.agent.character_names]

    def without_results(self, text: str) -> str:
        """A reply without the result lines it made up. Models read results as "(Durg — Attack → Jane:
        …)" and imitate them; in the scene, a made-up one would be taken for true by everyone after."""
        names = "|".join(re.escape(n) for n in sorted(self.agent.character_names, key=len, reverse=True))
        made_up = r"(?m)^[ \t*_]*(?:🎲" + (rf"|\((?:{names})\s+[—–-]+\s" if names else "") + r"|[—–]\s.*\bround \d+)"
        hit = re.search(made_up, text)
        if not hit:
            return text
        console.print(f"[yellow]Cut from the reply (a result it made up): {escape(text[hit.start():].strip()[:160])}[/yellow]")
        return text[:hit.start()].rstrip()

    def set_submode(self, mode: str):
        if mode != "group":
            self.group_targets = ()              # the chosen groups end when the mode changes
        self.current_submode = mode
        # Reload the instructions so the prompt actually changes
        self.submode_instruction_text = self.pm.submode(mode)
        if not self.submode_instruction_text and mode != "group":
            console.print(f"[yellow]Prompts/submode/{mode}.md is missing or empty.[/yellow]")
        console.print(f"[bold cyan]Submode switched to {mode}[/bold cyan]")

    def normalize_llm_output(self, response: str, speaker_name: str) -> str:
        """
        Strip any leading prefix if it looks like the speaker name or part of it,
        followed by a colon, then prepend the canonical speaker_name once.
        """
        response = response.lstrip()

        # Split the speaker name into words
        name_parts = speaker_name.split()
        # Build regex: match any starting substring of the full name followed by optional whitespace and colon
        patterns = []
        for i in range(1, len(name_parts) + 1):
            sub = " ".join(name_parts[:i])
            patterns.append(re.escape(sub))
        pattern = rf"^(?:{'|'.join(patterns)})\s*:"

        # Remove the prefix if it exists
        response = re.sub(pattern, '', response, count=1).lstrip()

        response = self.without_results(response)

        # Prepend canonical speaker
        return f"{speaker_name} : {response}"

    # --- Character helpers ---
    def list_characters(self):
        console.print("\n[bold cyan]Characters:[/bold cyan]")
        for i, name in enumerate(self.agent.character_names):
            marker = "[active]" if i == self.agent.active_character_index else ""
            console.print(f"{i+1}. {name} {marker}")
        console.print("")

    def switch_character(self, idx: int):
        if 1 <= idx <= len(self.agent.character_names):
            self.agent.active_character_index = idx - 1
            console.print(f"[green]Active character is now: {self.agent.character_names[idx-1]}[/green]")
        else:
            console.print("[red]Invalid character index[/red]")

    def next_character(self):
        if not self.agent.character_names:
            console.print("[red]No characters to switch[/red]")
            return
        if self.phase_skip():                # an ordered phase: Next skips this character's turn
            return
        names = self.agent.character_names
        here = set(self.present_names())
        # Next character in the same scene (or the same place on the map); when nobody
        # else is here, plain round-robin to whoever is next at the table.
        current = self.agent.active_character_index
        others = [i for i in range(len(names)) if i != current and names[i] in here]
        # Alone here: with a map, go on to the next place's people; without one, the
        # characters who left the scene stay skipped (as the "leave scene" button says).
        index = (current + 1) % len(names) if (self.map_active() or not here) else current
        for step in range(1, len(names)):
            candidate = (current + step) % len(names)
            if candidate in others:
                index = candidate
                break
        self.agent.active_character_index = index
        console.print(f"[green]Active character is now: {names[index]}[/green]")

    def handle_roll(self, expr: str):
        if "{" in expr or "|" in expr or re.match(r"^\s*\d+\s+of\s", expr, re.I):
            # a table / choice roll: /r {Goblin names}   /r 2 of {Quirks}   /r angry | sleepy
            import rolltables
            try:
                value = rolltables.roll(expr)
            except rolltables.RollError as e:
                console.print(f"[red]{escape(str(e))}[/red]")
                return
            shown = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
            console.print(f"[bold green]Rolled {escape(expr)}[/bold green] → [bold yellow]{escape(shown)}[/bold yellow]")
            return
        try:
            result = roll_dice(expr)
            console.print(f"[bold green]Roll: {expr}[/bold green]")
            if result["rolls"]:
                console.print(f"Rolls: {result['rolls']}")
            if "breakdown" in result:
                console.print(f"Breakdown: {result['breakdown']}")
            console.print(f"Total: [bold yellow]{result['total']}[/bold yellow]")
            if hasattr(self, "log_gm_roll"):
                self.log_gm_roll(expr, result)
        except Exception:
            console.print("[red]Invalid dice expression[/red]")

    # --- Regenerate last LLM response ---
    def regenerate_last(self):
        """
        Redo the last player turn: undo everything it did (reply, roll line,
        sheet changes) and play it again. Earlier DM answers are offered as
        defaults so you can just press Enter.
        """
        lt = self.last_turn
        if not lt or self.journal.last() is not lt["txn"]:
            console.print("[yellow]Nothing to retry (no turn yet, or it was undone).[/yellow]")
            return
        if not lt["txn"].scene_is_tail():
            console.print("[yellow]The scene changed after that turn (new checkpoint, summary or "
                          "narration) — retry cancelled. Use /undo or a normal message.[/yellow]")
            return

        undone, _ = self.journal.undo_last()
        self.forget_rolls_of(undone)
        self.last_turn = None

        user_input = lt["user_input"]
        if self.retry_feedback:
            user_input = user_input + "\n" + "\n".join(self.retry_feedback)

        if lt.get("comment"):                  # a comment, not a turn: asked again
            self.comment(lt["comment"], user_input)
            return

        # Same speaker and submode as the original turn
        previous_index, previous_submode = self.agent.active_character_index, self.current_submode
        self.agent.active_character_index = lt["speaker_index"]
        if lt["submode"] != self.current_submode:
            self.set_submode(lt["submode"])

        console.print("[cyan]Replaying last turn…[/cyan]")
        self._private_to = lt.get("private_to")      # a private aside stays private
        try:
            self._send_to_llm(user_input, append_gm=False, base_input=lt["user_input"],
                              prior_answers=lt["answers"])
        finally:
            self._private_to = None
            self.agent.active_character_index = previous_index
            if previous_submode != self.current_submode:
                self.set_submode(previous_submode)

    # ============================================================
    # COMMAND HANDLERS (used by commands.py)
    # ============================================================

    def _tidy_scene(self):
        """No empty checkpoints, numbered 1, 2, 3…"""
        path = self.agent.get_active_scene_path()
        text = path.read_text(encoding="utf-8")
        clean = "\n".join(remove_empty_checkpoints(text.splitlines())).strip() + "\n"
        if clean != text:
            write_scene(self.agent, path, clean)
        renumber_checkpoints(path, self.agent)

    def cmd_force_summarize(self, arg: str):
        """/s: a summary for every finished checkpoint, and the older ones into the Scene Summary.
        /s 5: keep the last 5 finished ones out of the Scene Summary. /s redo: every summary is
        written again from the full text."""
        arg = (arg or "").strip().lower()
        keep = int(arg) if arg.isdigit() else FULL_CHECKPOINTS_TO_KEEP + MIN_SUMMARY_CHECKPOINTS_TO_KEEP

        def work():
            self._tidy_scene()
            if arg == "redo":
                console.print("[cyan]Writing every summary again…[/cyan]")
                forget_summaries(self.agent)
            doc = SceneDocument(self.agent.read_active_scene(), lambda t: 0)
            done = [n for n in doc.finished_checkpoints() if n not in doc.collapsed_checkpoints()]
            old = done[:len(done) - keep] if keep else done
            if old:
                collapse_checkpoints(self.pm, self.batcher, self.agent, old)
            summarize_finished_checkpoints(self.agent)
        self.journal.join(work, self.agent.get_active_scene_path(), "Scene summarised")
        console.print("[green]Scene summarised.[/green]")

    # -- checkpoints -----------------------------------------------------
    def cmd_checkpoint(self):
        """/t: close the checkpoint being played (memories, summaries) and open the next. One undo step."""
        path = self.agent.get_active_scene_path()
        if not next_checkpoint_header(self.agent.read_active_scene()):
            console.print("[yellow]Nothing has happened since the last checkpoint.[/yellow]")
            return

        def work():
            self.agent.append_to_active_scene(next_checkpoint_header(self.agent.read_active_scene()), seen=False)
            self._checkpoint_closed()
        self.journal.join(work, path, "New checkpoint")

    def mark_checkpoint(self):
        """A new checkpoint starts here, inside the step being played (phases.py: "checkpoint"). The
        memories and summaries are written once the step is kept, and belong to it."""
        head = next_checkpoint_header(self.agent.read_active_scene())
        if not head:
            return                             # nothing new since the last one
        self.agent.append_to_active_scene(head, seen=False)
        if self.journal.current is not None:
            self.journal.current.meta["checkpoint"] = True
        else:
            self._finish_checkpoint(None)

    def _finish_checkpoint(self, txn):
        """After each undo step: the summaries of a checkpoint it closed."""
        if txn is not None and not txn.meta.pop("checkpoint", None):
            return
        say = getattr(self, "show_busy", None)
        if say:
            say("Summarising the checkpoint…")
        try:
            self.journal.join(self._checkpoint_closed, self.agent.get_active_scene_path(), "New checkpoint", into=txn)
        except Exception as e:                 # the go itself is played: it stays
            console.print(f"[yellow]The checkpoint is there, but its summaries couldn't be written ({escape(str(e))}). "
                          "They're tried again when needed, or with Summarise.[/yellow]")

    def _checkpoint_closed(self):
        path = self.agent.get_active_scene_path()
        self.remember_finished_checkpoints(include_in_progress=True)     # what each character saw in it
        close_older_checkpoints(path, self.agent)
        renumber_checkpoints(path, self.agent)
        summarize_finished_checkpoints(self.agent)
        dynamic_summarize_scene(pm=self.pm, batcher=self.batcher, agent=self.agent, closing=True)
        console.print("[cyan]New checkpoint.[/cyan]")

    def cmd_end_scene(self):
        """/end: the scene is summarised, filed in Scenes/Finished, and a clean one starts."""
        # 1. What each character saw, then the last checkpoint is closed too
        self.remember_finished_checkpoints(include_in_progress=True)
        self.agent.close_checkpoint_in_progress()
        self._tidy_scene()

        # 2. Everything the Scene Summary doesn't tell yet is added to it
        collapse_checkpoints(self.pm, self.batcher, self.agent)

        console.print("\n[bold green]Full scene summary written into scene file.[/bold green]")

        # 3. Each character's memories → one sentence under "## Memories" in their sheet
        self.condense_memories()

        # 4. The state, the file, the running phase: a clean start
        self.cmd_new_scene()

    def cmd_new_scene(self):
        """/newscene: file the scene away as it is (Scenes/Finished) and start a clean one. Nothing is
        summarised. The characters stay at the table; pinned facts stay; the running phase stops."""
        path = self.agent.get_active_scene_path()
        if path is None:
            console.print("[red]No active scene file found.[/red]")
            return
        old = path.read_text(encoding="utf-8")
        if not scene_has_text(old):
            console.print("[yellow]The scene is already empty.[/yellow]")
            return
        done = path.parent.parent / "Finished"
        done.mkdir(parents=True, exist_ok=True)
        used, dest, n = {p.name.lower() for p in done.iterdir()}, f"{path.stem}.md", 2
        while dest.lower() in used:
            dest, n = f"{path.stem} {n}.md", n + 1
        txn = self.journal.begin("New scene")
        try:
            d, st = self.phase_now()
            if d:
                self.save_phase(None)      # stopped, not played out: no end-of-phase steps
                if st.get("prev_mode") and d["mode"] and self.current_submode == d["mode"]:
                    self.set_submode(st["prev_mode"])
            for p in (done / dest, path, self.memory_log_path):
                txn.snapshot_sheet(p)
            (done / dest).write_text(self.close_scene_state(old), encoding="utf-8")
            path.write_text("# Description\n\n# Checkpoint 1 (In Progress)\n", encoding="utf-8")
            self.memory_log_path.unlink(missing_ok=True)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        self.last_turn = None
        console.print(f"[bold green]The scene is filed as Scenes/Finished/{escape(dest)}. A clean one starts.[/bold green]")

    # ---------- MAIN INTERACTIVE LOOP ----------
    def run(self):
        console.print("[bold cyan]GM Assistant Ready.[/bold cyan]\n")

        console.print(f"[cyan]Ruleset: {self.ruleset.name} · players roll on their own: "
                      f"{'ON' if self.mechanics else 'OFF'} · /h for commands[/cyan]")

        while True:
            who = (self.agent.character_names[self.agent.active_character_index]
                   if self.agent.character_names else "nobody")
            GM_input = input(
                f"\n({self.current_submode}) {who} GM> "
            ).strip()
            self.dispatch(GM_input)
            self.after_input()

    def after_input(self):
        """After each input: the map places' events (someone comes in, leaves, a formula turns true)."""
        if getattr(self, "_just_undone", False):
            self._just_undone = False          # an undo: nothing reacts to it
            return
        try:
            self.places_update()
        except Exception as e:      # never stop the game for this
            console.print(f"[red]Place events: {escape(str(e))}[/red]")

    def dispatch(self, GM_input: str):
        """Handle one line of GM input. Shared by the terminal loop and the web UI."""
        GM_input = (GM_input or "").strip()
        scene_path = self.agent.get_active_scene_path()
        ensure_current_checkpoint(scene_path)

        # 0) Private aside to one character: "@Jane text" (Jane answers), "@Jane .text" (no answer)
        if GM_input.startswith("@"):
            self.private_message(GM_input[1:])
            return

        # 0b) Narration-only append (starts with ".")
        if GM_input.startswith("."):
            narration_text = "GM : " + GM_input[1:].lstrip()
            self.agent.append_to_active_scene(narration_text)
            console.print("[Narration appended]", style="bold cyan")
            return

        # 1) Empty input → auto mode OR the active character acts
        if not GM_input:
            if self.auto_mode:
                self.auto_next_character()
            else:
                self._send_to_llm("")
            return

        # 2) Commands (including "*", try again)
        handler, arg = self.parser.parse(GM_input)
        if handler:
            handler.execute(self, arg)
            return

        # 3) Normal flow → send GM input to the active character
        self._send_to_llm(GM_input)

    # ---------- Main ----------
def main():
    agent = OllamaAgent(vault_root, characters_dir, scenes_active_dir)
    # Create PromptManager
    pm = PromptManager(prompts_dir)

    

    gm = GMInterface(
        agent=agent,
        prompt_manager=pm,
        current_submode="roleplay",
    )

    gm.run()

if __name__ == "__main__":
    main()
