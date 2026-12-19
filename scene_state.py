# scene_state.py — what is true in the scene right now, kept outside the story text.
#
# Stored in Scenes/Active/state.json (next to ground.json):
#   location, time   one line each
#   absent           table characters who are NOT in the scene (removed with a button)
#   extras           people here without a sheet at the table ("Night guard")
#   features         things here: {"rusty gate": "locked, chain and padlock"}
#   facts            [{"text": ..., "pinned": bool}] — established truths; pinned ones
#                    carry over to the next scene, the oldest unpinned drop out past MAX_FACTS
#   clocks           {"riot": {"value": 2, "max": 6}}
#
# The GM owns this file. The LLM only reads it (the "Scene state" prompt block) and
# can only aim at what it lists. Every change goes through apply_op(), shared by the
# GM commands, the web UI and the ask_gm action, and is journaled (undo / try again).

import json
import re
from pathlib import Path

from rich.console import Console
from rich.markup import escape

from config import MAX_FACTS

console = Console()

STATE_FILE = "state.json"


def empty_state() -> dict:
    return {"location": "", "time": "", "absent": [], "extras": [],
            "features": {}, "facts": [], "clocks": {}}


def normalize(data) -> dict:
    """Any loaded JSON → a valid state (bad or missing parts fall back to empty)."""
    st = empty_state()
    if not isinstance(data, dict):
        return st
    for key in ("location", "time"):
        if isinstance(data.get(key), str):
            st[key] = data[key].strip()
    for key in ("absent", "extras"):
        if isinstance(data.get(key), list):
            st[key] = _unique(str(x).strip() for x in data[key] if str(x).strip())
    if isinstance(data.get("features"), dict):
        st["features"] = {str(k).strip(): str(v or "").strip()
                          for k, v in data["features"].items() if str(k).strip()}
    if isinstance(data.get("facts"), list):
        for f in data["facts"]:
            if isinstance(f, str) and f.strip():
                st["facts"].append({"text": f.strip(), "pinned": False})
            elif isinstance(f, dict) and str(f.get("text", "")).strip():
                st["facts"].append({"text": str(f["text"]).strip(), "pinned": bool(f.get("pinned"))})
    if isinstance(data.get("clocks"), dict):
        for name, c in data["clocks"].items():
            try:
                cmax = max(1, int(c.get("max", 4)))
                st["clocks"][str(name).strip()] = {"value": min(cmax, max(0, int(c.get("value", 0)))),
                                                   "max": cmax}
            except (AttributeError, TypeError, ValueError):
                continue
    return st


def _unique(items):
    out = []
    for x in items:
        if x.lower() not in (o.lower() for o in out):
            out.append(x)
    return out


def load(path: Path) -> dict:
    try:
        return normalize(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return empty_state()


def is_empty(st: dict) -> bool:
    return st == empty_state()


def save(path: Path, st: dict):
    path = Path(path)
    if is_empty(st):
        path.unlink(missing_ok=True)          # no file = nothing set, like ground.json
        return
    path.write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------
def present(st: dict, table_names: list[str]) -> list[str]:
    """Everyone in the scene: table characters (unless absent), then extras."""
    away = {a.lower() for a in st["absent"]}
    here = [n for n in table_names if n.lower() not in away]
    return here + [e for e in st["extras"] if e.lower() not in (h.lower() for h in here)]


def is_present(st: dict, name: str) -> bool:
    return name.lower() not in {a.lower() for a in st["absent"]}


def find_feature(st: dict, name: str):
    """The feature's exact key for a typed or LLM-given name, or None."""
    low = (name or "").strip().lower()
    for key in st["features"]:
        if key.lower() == low:
            return key
    return None


def uses_targets(st: dict) -> bool:
    """True once the GM lists anyone or anything beyond the table characters."""
    return bool(st["extras"] or st["features"])


def target_names(st: dict, table_names: list[str]) -> list[str]:
    return present(st, table_names) + list(st["features"])


def prompt_text(st: dict, table_names: list[str]) -> str:
    """The 'Scene state' block for LLM prompts ('' when nothing is set)."""
    if is_empty(st):
        return ""
    lines = []
    if st["location"] or st["time"]:
        where = st["location"] or "(not said)"
        lines.append(f"Location: {where}" + (f" ({st['time']})" if st["time"] else ""))
    if st.get("_place_description"):
        lines.append(f"About this place: {st['_place_description']}")
    if "_exits" in st:                      # a map is in use (map.py)
        from map import exits_text
        lines.append("Ways from here: " + (exits_text(st["_exits"]) or "none"))
    if st.get("_far"):                      # a hex map: named places further away
        lines.append("Further away: " + "; ".join(st["_far"]))
    who = present(st, table_names)
    lines.append("Present: " + (", ".join(who) if who else "nobody"))
    if st["absent"]:
        lines.append("Not here: " + ", ".join(st["absent"]))
    if st["features"]:
        lines.append("Things here: " + "; ".join(
            f"{k} ({v})" if v else k for k, v in st["features"].items()))
    if st["facts"]:
        lines.append("Known facts:\n" + "\n".join(f"- {f['text']}" for f in st["facts"]))
    if st["clocks"]:
        lines.append("Clocks: " + ", ".join(f"{k} {c['value']}/{c['max']}" for k, c in st["clocks"].items()))
    return "\n".join(lines)


def end_of_scene_text(st: dict, table_names: list[str]) -> str:
    body = prompt_text(st, table_names)
    return f"## Final scene state\n{body}" if body else ""


def carry_over(st: dict) -> dict:
    """The state a new scene starts with: only the pinned facts."""
    new = empty_state()
    new["facts"] = [dict(f) for f in st["facts"] if f["pinned"]]
    return new


# ----------------------------------------------------------------------
# Changes (one place for commands, web UI and ask_gm)
# ----------------------------------------------------------------------
class StateError(ValueError):
    pass


def _fact_index(st, index) -> int:
    try:
        i = int(index)
    except (TypeError, ValueError):
        raise StateError("Give the fact's number, as in /state.")
    if not 1 <= i <= len(st["facts"]):
        raise StateError(f"There is no fact #{i} (there are {len(st['facts'])}).")
    return i - 1


def add_fact(st: dict, text: str, pinned: bool = False) -> str:
    text = " ".join(str(text or "").split())
    if not text:
        raise StateError("Write the fact.")
    if any(f["text"].lower() == text.lower() for f in st["facts"]):
        return f"Already known: {text}"
    st["facts"].append({"text": text, "pinned": bool(pinned)})
    dropped = []
    while len(st["facts"]) > MAX_FACTS:
        loose = next((i for i, f in enumerate(st["facts"]) if not f["pinned"]), None)
        if loose is None:
            break                           # everything is pinned: keep them all
        dropped.append(st["facts"].pop(loose)["text"])
    note = f" (forgot the oldest: {'; '.join(dropped)})" if dropped else ""
    return f"Fact{' (pinned)' if pinned else ''}: {text}{note}"


def apply_op(st: dict, op: str, table_names: list[str], **kw) -> str:
    """Change `st` in place. Returns a short label for the journal / log.
    Raises StateError for anything invalid (nothing is changed then)."""
    if op in ("location", "time"):
        st[op] = " ".join(str(kw.get("text") or "").split())
        return f"{op.title()}: {st[op] or '(cleared)'}"

    if op == "here":
        # A table character steps in or out; anyone else is an extra.
        name, on = str(kw.get("name") or "").strip(), bool(kw.get("on", True))
        if not name:
            raise StateError("Name who comes or goes.")
        table = next((n for n in table_names if n.lower() == name.lower()), None)
        if table:
            st["absent"] = [a for a in st["absent"] if a.lower() != table.lower()]
            if not on:
                st["absent"].append(table)
            return f"{table} {'is back in' if on else 'left'} the scene"
        st["extras"] = [e for e in st["extras"] if e.lower() != name.lower()]
        if on:
            st["extras"].append(name)
        return f"{name} {'is here' if on else 'left'}"

    if op == "feature":
        name = str(kw.get("name") or "").strip()
        if not name:
            raise StateError("Name the thing.")
        key = find_feature(st, name) or name
        if kw.get("remove"):
            if key not in st["features"]:
                raise StateError(f"Nothing called {name!r} here.")
            del st["features"][key]
            return f"Removed: {key}"
        st["features"][key] = " ".join(str(kw.get("text") or "").split())
        return f"Here: {key}" + (f" ({st['features'][key]})" if st["features"][key] else "")

    if op == "fact":
        return add_fact(st, kw.get("text"), bool(kw.get("pinned")))

    if op == "fact_remove":
        i = _fact_index(st, kw.get("index"))
        return f"Forgot: {st['facts'].pop(i)['text']}"

    if op == "fact_pin":
        i = _fact_index(st, kw.get("index"))
        st["facts"][i]["pinned"] = bool(kw.get("on", True))
        return f"{'Pinned' if st['facts'][i]['pinned'] else 'Unpinned'}: {st['facts'][i]['text']}"

    if op == "fact_edit":
        i = _fact_index(st, kw.get("index"))
        text = " ".join(str(kw.get("text") or "").split())
        if not text:
            raise StateError("Write the fact.")
        st["facts"][i]["text"] = text
        return f"Fact #{i + 1}: {text}"

    if op == "clock":
        name = str(kw.get("name") or "").strip()
        if not name:
            raise StateError("Name the clock.")
        key = next((k for k in st["clocks"] if k.lower() == name.lower()), name)
        if kw.get("remove"):
            if key not in st["clocks"]:
                raise StateError(f"No clock called {name!r}.")
            del st["clocks"][key]
            return f"Clock removed: {key}"
        clock = st["clocks"].get(key, {"value": 0, "max": 4})
        if kw.get("max") is not None:
            clock["max"] = max(1, int(kw["max"]))
        if kw.get("value") is not None:
            clock["value"] = int(kw["value"])
        if kw.get("delta") is not None:
            clock["value"] += int(kw["delta"])
        clock["value"] = min(clock["max"], max(0, clock["value"]))
        st["clocks"][key] = clock
        full = " — full!" if clock["value"] >= clock["max"] else ""
        return f"Clock {key}: {clock['value']}/{clock['max']}{full}"

    raise StateError(f"Unknown change {op!r}.")


# ----------------------------------------------------------------------
# GM commands → (op, kwargs)
# ----------------------------------------------------------------------
_CLOCK = re.compile(r"^(?P<name>.+?)\s+(?:(?P<delta>[+-]\d+)|(?P<value>\d+)\s*/\s*(?P<max>\d+)|(?P<set>\d+))$")


def parse_command(cmd: str, arg: str):
    """'/fact', 'The gate is rusted' → ('fact', {...}). Raises StateError with usage help."""
    arg = (arg or "").strip()
    if cmd in ("/loc", "/time"):
        return ("location" if cmd == "/loc" else "time"), {"text": arg}

    if cmd == "/here":
        if not arg or arg[0] not in "+-":
            raise StateError("Usage: /here +Name (comes in)   /here -Name (leaves)")
        return "here", {"name": arg[1:].strip(), "on": arg[0] == "+"}

    if cmd == "/feature":
        if arg.startswith("-"):
            return "feature", {"name": arg[1:].strip(), "remove": True}
        name, _, text = arg.partition(":")
        if not name.strip():
            raise StateError("Usage: /feature rusty gate: locked, heavy chain   ·   /feature -rusty gate")
        return "feature", {"name": name.strip(), "text": text.strip()}

    if cmd == "/fact":
        m = re.match(r"^(pin|unpin)\s+(\d+)$", arg, re.I)
        if m:
            return "fact_pin", {"index": m.group(2), "on": m.group(1).lower() == "pin"}
        m = re.match(r"^-(\d+)$", arg)
        if m:
            return "fact_remove", {"index": m.group(1)}
        if arg.startswith("!"):
            return "fact", {"text": arg[1:], "pinned": True}
        if not arg:
            raise StateError("Usage: /fact text   /fact !text (pinned)   /fact -3   /fact pin 3   /fact unpin 3")
        return "fact", {"text": arg}

    if cmd == "/clock":
        if arg.startswith("-") and not re.match(r"^-\d", arg):
            return "clock", {"name": arg[1:].strip(), "remove": True}
        m = _CLOCK.match(arg)
        if not m:
            raise StateError("Usage: /clock riot +1   /clock riot -1   /clock riot 0/6   /clock riot 3   /clock -riot")
        kw = {"name": m.group("name")}
        if m.group("delta"):
            kw["delta"] = int(m.group("delta"))
        elif m.group("max"):
            kw["value"], kw["max"] = int(m.group("value")), int(m.group("max"))
        else:
            kw["value"] = int(m.group("set"))
        return "clock", kw

    raise StateError(f"Unknown scene command {cmd}.")


def describe(st: dict, table_names: list[str]) -> str:
    """For /state: everything, with fact numbers."""
    who = present(st, table_names)
    lines = [f"Location: {st['location'] or '—'}    Time: {st['time'] or '—'}",
             "Present: " + (", ".join(who) or "nobody"),
             "Not here: " + (", ".join(st["absent"]) or "—"),
             "Things here: " + ("; ".join(f"{k} ({v})" if v else k for k, v in st["features"].items()) or "—"),
             "Facts:" + ("" if st["facts"] else " —")]
    lines += [f"  {i}. {'📌 ' if f['pinned'] else ''}{f['text']}" for i, f in enumerate(st["facts"], 1)]
    lines.append("Clocks: " + (", ".join(f"{k} {c['value']}/{c['max']}" for k, c in st["clocks"].items()) or "—"))
    if "_exits" in st:
        from map import exits_text
        lines.insert(1, "Ways from here: " + (exits_text(st["_exits"]) or "none"))
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Mixin for GMInterface
# ----------------------------------------------------------------------
class SceneStateMixin:
    @property
    def scene_state_path(self) -> Path:
        return self.agent.scenes_active_dir / STATE_FILE

    def load_scene_state(self) -> dict:
        return load(self.scene_state_path)

    def save_scene_state(self, st: dict):
        txn = self.journal.current
        if txn:
            txn.snapshot_sheet(self.scene_state_path)   # undo / try again restore it
        save(self.scene_state_path, st)

    def effective_scene_state(self) -> dict:
        """The scene state as the speaking character sees it: with a map, presence and
        location come from their place (map.py); without one, the state as saved."""
        st = self.load_scene_state()
        apply_map = getattr(self, "apply_map_to_state", None)
        return apply_map(st) if apply_map else st

    def scene_state_text(self) -> str:
        return prompt_text(self.effective_scene_state(), self.agent.character_names)

    def present_names(self) -> list[str]:
        return present(self.effective_scene_state(), self.agent.character_names)

    def scene_edit(self, op: str, **kw) -> bool:
        """One undo-able change to the scene state. Returns True when it worked."""
        with_map = getattr(self, "map_active", lambda: False)()
        if op == "here" and with_map and any(str(kw.get("name", "")).lower() == n.lower()
                                             for n in self.agent.character_names):
            console.print("[yellow]There is a map: move characters on the map (or with the 📍 tag on "
                          "their card).[/yellow]")
            return False
        st = self.load_scene_state()
        try:
            label = apply_op(st, op, self.agent.character_names, **kw)
        except (StateError, ValueError, TypeError) as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            return False
        self.journal.begin(label)
        try:
            self.save_scene_state(st)
            if op == "here" and with_map and kw.get("on", True):
                # someone without a sheet comes in: they are where the scene is looking
                m = self.load_map()
                m["positions"][str(kw.get("name")).strip()] = self.focus_place(m)
                self.save_map(m)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        console.print(f"[green]{escape(label)}[/green]")
        return True

    # -- the story itself: change or delete an entry (web UI: right-click → Edit text) ----
    def scene_lines_check(self, start, end, old):
        """None when lines [start, end) of the scene file are still `old` (lines joined with \n), else why not."""
        path = self.agent.get_active_scene_path()
        if not path or not Path(path).exists():
            return "There is no scene file."
        lines = re.split(r"\r?\n", Path(path).read_text(encoding="utf-8"))
        if not (isinstance(start, int) and isinstance(end, int)) or start < 0 or end > len(lines) or start >= end:
            return "That part of the scene isn't there any more."
        if "\n".join(lines[start:end]) != old:
            return "The scene changed since you opened this entry. Try again."
        return None

    def scene_lines_edit(self, start, end, old, text) -> bool:
        """Replace lines [start, end) of the scene file with `text` (empty: delete them). One undo step."""
        why = self.scene_lines_check(start, end, old)
        if why:
            console.print(f"[red]{escape(why)}[/red]")
            return False
        path = Path(self.agent.get_active_scene_path())
        before = path.read_bytes()
        raw = before.decode("utf-8")
        nl = "\r\n" if "\r\n" in raw else "\n"
        lines = re.split(r"\r?\n", raw)
        new = [l.rstrip() for l in str(text or "").replace("\r\n", "\n").split("\n")] if str(text or "").strip() else []
        out = lines[:start] + new + lines[end:]
        if not new:                       # deleted: don't leave a hole of blank lines behind
            while 0 < start < len(out) and out[start] == "" and start >= 2 and out[start - 1] == "" and out[start - 2] == "":
                del out[start]
        after = nl.join(out).encode("utf-8")
        if after == before:
            return True
        label = "Edited the story" if new else "Deleted a story entry"
        self.journal.begin(label)
        try:
            path.write_bytes(after)
            t = self.journal.current
            t.scene_file, t.scene_before, t.scene_after = path, before, after
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        self.agent.scene_raw = self.agent.read_active_scene()
        console.print(f"[green]{label}[/green]")
        return True

    # -- GM commands --------------------------------------------------
    def cmd_state(self, arg):
        console.print(describe(self.effective_scene_state(), self.agent.character_names), markup=False,
                      highlight=False)

    def cmd_scene_state(self, cmd, arg):
        try:
            op, kw = parse_command(cmd, arg)
        except StateError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            return
        self.scene_edit(op, **kw)

    # -- who sees what (the %%seen: …%% marks on scene lines) ---------
    def current_witnesses(self):
        """Who sees a line appended now. None = everyone (no mark needed).
        While someone at the table is out of the scene, there are two groups:
        the scene (present characters + extras) and those away. A line belongs
        to the group of the active character. "@Name" asides override this."""
        private = getattr(self, "_private_to", None)
        if private:
            return list(private)
        names = self.agent.character_names
        st = self.effective_scene_state()       # with a map: the active character's place
        away = [n for n in names if not is_present(st, n)]
        if not away:
            return None
        active = names[self.agent.active_character_index] if names else None
        if active in away and self.current_submode != "group":
            return away
        return present(st, names)

    def scene_viewer(self, speaker_name, group=False):
        """Whose eyes the LLM reads the scene with (see utils.strip_mechanics)."""
        if group:
            return self.group_speakers()     # the group call reads with its members' eyes
        return [speaker_name]

    def _match_table_name(self, text):
        """'Blarg Smashfist hello' → ('Blarg Smashfist', 'hello'); first names work too."""
        words = text.split()
        best = None
        for name in self.agent.character_names:
            nw = name.lower().split()
            low = [w.lower() for w in words]
            if low[:len(nw)] == nw:
                cand = (name, len(nw))
            elif low[:1] == nw[:1]:
                cand = (name, 1)
            else:
                continue
            if best is None or cand[1] > best[1]:
                best = cand
        if best is None:
            return None, text
        return best[0], " ".join(words[best[1]:])

    def private_message(self, rest: str):
        """'@Jane text': a private aside. Jane answers, and only she sees the exchange.
        '@Jane .text': private narration only, nobody answers."""
        name, text = self._match_table_name(rest.strip())
        if not name:
            console.print("[red]Usage: @Name text  (private aside, Name answers)  ·  @Name .text  "
                          "(private narration). Name must be at the table.[/red]")
            return
        if not text.strip():
            console.print(f"[red]What do you tell {escape(name)} privately?[/red]")
            return
        label = f"GM (to {name})"
        if text.startswith("."):
            self.journal.begin(f"Private note to {name}")
            try:
                self.agent.append_to_active_scene(f"{label} : {text[1:].strip()}", seen=[name])
                self.journal.commit()
            except BaseException:
                self.journal.abort()
                raise
            console.print(f"[cyan]Private note for {escape(name)} appended.[/cyan]")
            return
        self.agent.active_character_index = self.agent.character_names.index(name)
        self._private_to = [name]
        try:
            self._send_to_llm(text, gm_label=label)
        finally:
            self._private_to = None

    # -- ask_gm: a character asks, the GM's answer becomes a fact ------
    def answer_question(self, speaker, decision, prior_answers=None) -> dict:
        """Called inside the turn's journal transaction (undo / try again cover it).
        Returns {"__ask_gm__": answer} so a retry offers the same answer again."""
        question = (decision.get("question") or decision.get("intent") or "").strip() or "(no question given)"
        default = str((prior_answers or {}).get("__ask_gm__", ""))
        answer = self.ask_dm(f"{speaker} asks: {question}\nYour answer (saved as a known fact; "
                             "leave empty to answer in the chat instead)", "text", default)
        answer = " ".join(str(answer or "").split())
        if not answer:
            return {}
        self.agent.append_to_active_scene(f"GM : {answer}")
        st = self.load_scene_state()
        label = add_fact(st, f"{question.rstrip('?')}? {answer}")
        self.save_scene_state(st)
        console.print(f"[green]{escape(label)}[/green]")
        return {"__ask_gm__": answer}

    # -- end of scene -------------------------------------------------
    def close_scene_state(self, scene_text: str) -> str:
        """Inside an undo step: the scene's text with its final state under it; the next scene
        starts with only the pinned facts."""
        st = self.load_scene_state()
        if is_empty(st):
            return scene_text
        text = end_of_scene_text(st, self.agent.character_names)
        self.save_scene_state(carry_over(st))
        if text and "## Final scene state" not in scene_text:
            scene_text = scene_text.rstrip() + "\n\n" + text + "\n"
        return scene_text
