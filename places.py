# places.py — map places and the world as things with stats and traits, defined per ruleset.
#
# ruleset.json:
#   "place_sheet": {
#     "fields": {"waves": {"type": "number", "default": 0, "shown": false}, ...},   # every map place has these
#     "traits": {"spawner": {"name": "Spawner", "description": "..."}, ...},          # tags a place can have
#     "party": ["main"],               # groups that make "the party" (empty: everyone but what steps spawned)
#     "down": {...spec...},            # a character no longer counts as standing (actor.*), e.g. has downed
#     "events": {"enter": [steps], "leave": [steps], "turn": [steps],
#                "when": [{"name": "No foes left", "if": {...spec...}, "steps": [steps]}]}
#   },
#   "world_sheet": {"fields": {"control": {"type": "number", "default": 100, "shown": true}}}
#
# Formulas read place.<stat>, place.here.<group> / place.here.all / place.here.party / place.here.others
# (characters standing there), has("place", "trait", "spawner"), target_place.<stat>, world.<stat>.
# Actions change them like a sheet: place.waves -= 1, add condition "cleared" to place (a place trait).
# "place" is where the character acting is (or, in a step, the place the step is about).
#
# Commands: /mod place waves -1, /set place:Cellblock_1 waves 3, /trait place +cleared, /mod world control +5
#   ("place" alone: the place a step is about, else where the scene is; place:<name or id>).
# Steps (phases.py) can run "for each place" and have the types change / trait / spawn too.
#
# Events, checked after each input: enter (the first of the party comes in), leave (the last one goes),
# turn (after each character's turn there), when (a formula about the place turns true while the
# party is there, e.g. place.here.others == 0).
# Values: Scenes/Active/map_state.json (per ruleset; undo covers it). Who was where and what the
# "when" formulas were: Scenes/Active/map_track.json (bookkeeping, outside undo; resynced after undo).

import copy
import json
import re

from rich.console import Console
from rich.markup import escape

console = Console()

STATE_FILE = "map_state.json"
TRACK_FILE = "map_track.json"
FIELD_TYPES = ("number", "text", "bool")
PLACE_EVENTS = ("enter", "leave", "turn")
SPACE_ROLES = ("place", "target_place", "world")
COMPUTED = ("here", "_name", "_space")


class PlaceError(ValueError):
    pass


# ----------------------------------------------------------------------
# Definitions
# ----------------------------------------------------------------------
def _fields(raw) -> dict:
    out = {}
    for k, f in (raw or {}).items() if isinstance(raw, dict) else []:
        f = f if isinstance(f, dict) else {}
        t = f.get("type") if f.get("type") in FIELD_TYPES else "number"
        dflt = f.get("default", 0 if t == "number" else False if t == "bool" else "")
        out[str(k)] = {"type": t, "default": dflt, "shown": bool(f.get("shown")),
                       "label": str(f.get("label") or k)}
    return out


def place_sheet(ruleset) -> dict:
    raw = ruleset.data.get("place_sheet") if isinstance(ruleset.data.get("place_sheet"), dict) else {}
    from phases import normalize_hook
    ev = raw.get("events") if isinstance(raw.get("events"), dict) else {}
    steps = lambda hs: [x for x in (normalize_hook(h) for h in hs or []) if x]   # noqa: E731
    traits = raw.get("traits") if isinstance(raw.get("traits"), dict) else {}
    return {
        "fields": _fields(raw.get("fields")),
        "traits": {str(k): {"name": str((v or {}).get("name") or k), "description": str((v or {}).get("description") or ""),
                            "shown": (v or {}).get("shown", True) is not False}
                   for k, v in traits.items()},
        "party": [str(g) for g in raw.get("party") or []] if isinstance(raw.get("party"), list) else [],
        "down": raw.get("down"),
        "events": {**{e: steps(ev.get(e)) for e in PLACE_EVENTS},
                   "when": [{"name": str(w.get("name") or f"when {i + 1}"), "if": w.get("if"), "steps": steps(w.get("steps"))}
                            for i, w in enumerate(ev.get("when") or []) if isinstance(w, dict) and w.get("if") is not None]},
    }


def world_sheet(ruleset) -> dict:
    raw = ruleset.data.get("world_sheet") if isinstance(ruleset.data.get("world_sheet"), dict) else {}
    return {"fields": _fields(raw.get("fields"))}


def validate(data) -> list[str]:
    from phases import validate_steps
    problems = []
    cats = data.get("categories") or {}
    for key in ("place_sheet", "world_sheet"):
        raw = data.get(key)
        if raw is None:
            continue
        where = "place sheet" if key == "place_sheet" else "world sheet"
        if not isinstance(raw, dict):
            problems.append(f"{key} must be an object")
            continue
        fields = raw.get("fields")
        if fields is not None and not isinstance(fields, dict):
            problems.append(f"{where}: fields must be an object: name → {{type, default}}")
        for k, f in (fields or {}).items() if isinstance(fields, dict) else []:
            if not re.match(r"^[A-Za-z_][\w]*$", str(k)):
                problems.append(f"{where}: {k!r} isn't a usable stat name (letters, digits, _)")
            if k in COMPUTED or k == "traits":
                problems.append(f"{where}: {k!r} is taken (choose another name)")
            if isinstance(f, dict) and f.get("type", "number") not in FIELD_TYPES:
                problems.append(f"{where}: {k} has an unknown type (use {', '.join(FIELD_TYPES)})")
        if key == "place_sheet":
            for g in raw.get("party") or []:
                if g not in cats:
                    problems.append(f"place sheet: the party names an unknown group {g}")
            ev = raw.get("events")
            if ev is not None:
                if not isinstance(ev, dict):
                    problems.append("place sheet: events must be an object")
                    continue
                for e, hs in ev.items():
                    if e in PLACE_EVENTS:
                        problems += validate_steps(hs, f"place event {e}", data, per_character=e == "turn", place=True)
                    elif e == "when":
                        for i, w in enumerate(hs if isinstance(hs, list) else [None], 1):
                            if not isinstance(w, dict) or w.get("if") is None:
                                problems.append(f"place event when {i}: needs a formula (if)")
                                continue
                            problems += validate_steps(w.get("steps"), f"place event when {i}", data, place=True)
                    else:
                        problems.append(f"place sheet: unknown event {e} (use {', '.join(PLACE_EVENTS)}, when)")
    return problems


# ----------------------------------------------------------------------
# Mixin for GMInterface
# ----------------------------------------------------------------------
class PlacesMixin:
    _hook_place = None           # the place a step is about, while it runs

    # -- storage ---------------------------------------------------------------
    @property
    def map_state_path(self):
        return self.agent.scenes_active_dir / STATE_FILE

    @property
    def map_track_path(self):
        return self.agent.scenes_active_dir / TRACK_FILE

    def _load_json(self, path) -> dict:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _ms(self) -> dict:
        """This ruleset's part of map_state.json (a fresh copy)."""
        d = self._load_json(self.map_state_path).get(self.ruleset.id)
        d = d if isinstance(d, dict) else {}
        d.setdefault("world", {})
        d.setdefault("places", {})
        d.setdefault("spawned", [])
        return d

    def _save_ms(self, ms):
        allv = self._load_json(self.map_state_path)
        allv[self.ruleset.id] = ms
        txn = self.journal.current
        if txn:
            txn.snapshot_sheet(self.map_state_path)
        self.map_state_path.write_text(json.dumps(allv, indent=1, ensure_ascii=False), encoding="utf-8")

    def _track(self) -> dict:
        d = self._load_json(self.map_track_path).get(self.ruleset.id)
        d = d if isinstance(d, dict) else {}
        d.setdefault("party_at", [])
        d.setdefault("when", {})
        return d

    def _save_track(self, t):
        allv = self._load_json(self.map_track_path)
        allv[self.ruleset.id] = t
        self.map_track_path.write_text(json.dumps(allv, indent=1, ensure_ascii=False), encoding="utf-8")

    # -- states ------------------------------------------------------------------
    @staticmethod
    def _with_defaults(fields, stored) -> dict:
        st = {k: copy.deepcopy(f["default"]) for k, f in fields.items()}
        st.update({k: v for k, v in (stored or {}).items() if k not in COMPUTED})
        st.setdefault("traits", [])
        return st

    def place_ids(self, m=None) -> list[str]:
        m = m if m is not None else self.load_map()
        return [pid for pid, p in (m.get("places") or {}).items() if not p.get("draft")]

    def place_state(self, pid, m=None, ms=None, here=None) -> dict:
        """A place's stats and traits, with who stands there (place.here.*)."""
        m = m if m is not None else self.load_map()
        ms = ms if ms is not None else self._ms()
        st = self._with_defaults(place_sheet(self.ruleset)["fields"], ms["places"].get(pid))
        st["here"] = here if here is not None else self._here_counts(pid, m)
        st["_name"] = (m.get("places") or {}).get(pid, {}).get("name", pid)
        st["_space"] = f"place:{pid}"
        return st

    def world_state(self) -> dict:
        st = self._with_defaults(world_sheet(self.ruleset)["fields"], self._ms()["world"])
        st["_name"], st["_space"] = "the world", "world"
        return st

    def save_space(self, st):
        """Write a place / world state back (computed values left out)."""
        key = st.get("_space")
        clean = {k: v for k, v in st.items() if k not in COMPUTED}
        ms = self._ms()
        if key == "world":
            ms["world"] = clean
        elif isinstance(key, str) and key.startswith("place:"):
            ms["places"][key[6:]] = clean
        else:
            return
        self._save_ms(ms)

    def space_for(self, role, names):
        """The rules engine's place / target_place / world (read lazily). None: there is none."""
        if role == "world":
            return self.world_state()
        if not self.live_map(m := self.load_map()):
            return None
        if role == "place":
            pid = self._hook_place or (m.get("positions") or {}).get(names.get("actor") or "") or self.focus_place(m)
        else:
            pid = (m.get("positions") or {}).get(names.get("target") or "")
        return self.place_state(pid, m) if pid in (m.get("places") or {}) else None

    # -- who stands where -----------------------------------------------------------
    def spawned_names(self) -> list[str]:
        names = set(self.agent.character_names)
        return [n for n in self._ms()["spawned"] if n in names]

    def party_names(self) -> list[str]:
        ps = place_sheet(self.ruleset)
        if ps["party"]:
            return [n for n in self.agent.character_names
                    if self.ruleset.category_of(self.state_for(n)) in ps["party"]]
        spawned = set(self.spawned_names())
        return [n for n in self.agent.character_names if n not in spawned]

    def is_down(self, name) -> bool:
        spec = place_sheet(self.ruleset)["down"]
        if spec is None:
            return False
        if getattr(self, "_downing", False):
            return False                     # (a "down" formula that reads place.here: no loop)
        from rules_engine import value_of
        from ruleset import Action
        self._downing = True
        try:
            return bool(value_of(self.ruleset, Action("down", {}), spec, name, self.state_for(name) or {}))
        finally:
            self._downing = False

    def _here_counts(self, pid, m) -> dict:
        pos = m.get("positions") or {}
        party = set(self.party_names())
        standing = [n for n in self.agent.character_names if pos.get(n) == pid and not self.is_down(n)]
        out = {"all": len(standing), "party": sum(n in party for n in standing),
               "others": sum(n not in party for n in standing)}
        for g in self.ruleset.categories:
            out[g] = sum(self.ruleset.category_of(self.state_for(n)) == g for n in standing)
        return out

    def party_places(self, m=None) -> list[str]:
        m = m if m is not None else self.load_map()
        pos = m.get("positions") or {}
        out = []
        for n in self.party_names():
            pid = pos.get(n)
            if pid and pid not in out:
                out.append(pid)
        return out

    def find_place(self, text, m=None) -> str:
        m = m if m is not None else self.load_map()
        places = m.get("places") or {}
        t = str(text or "").strip()
        if t in places:
            return t
        norm = lambda s: re.sub(r"[\s_'’-]+", "", str(s).lower())   # noqa: E731
        hits = [pid for pid, p in places.items() if norm(p.get("name", "")) == norm(t) or norm(pid) == norm(t)]
        if not hits:
            hits = [pid for pid, p in places.items() if norm(p.get("name", "")).startswith(norm(t))]
        if len(hits) == 1:
            return hits[0]
        raise PlaceError(f"No single place matches {t!r} on the map.")

    # -- commands: /mod place … ----------------------------------------------------------
    def space_token(self, token):
        """'place', 'place:<name>', 'world' → '@world' / '@place:<id>'; None: not a place / world."""
        low = str(token or "").lower()
        if low == "world":
            return "@world"
        if low == "place" or low.startswith("place:"):
            m = self.load_map()
            if low == "place":
                pid = self._hook_place or self.focus_place(m)
                if not pid:
                    raise PlaceError("There's no map place here.")
                return f"@place:{pid}"
            return f"@place:{self.find_place(token[6:], m)}"
        return None

    def edit_space(self, ref, label, fn):
        st = self.world_state() if ref == "@world" else self.place_state(ref[7:])
        inside = self.journal.current is not None
        self.journal.begin(label)
        try:
            fn(st)
            self.save_space(st)
            if not inside:
                self.journal.commit()
        except (KeyError, ValueError, IndexError, TypeError) as e:
            if not inside:
                self.journal.abort()
            console.print(f"[red]Could not change {escape(st.get('_name', ref))}: {escape(str(e))}[/red]")
            return False
        console.print(f"[green]{escape(label)}[/green]")
        return True

    def space_name(self, ref) -> str:
        if ref == "@world":
            return "World"
        m = self.load_map()
        return (m.get("places") or {}).get(ref[7:], {}).get("name", ref[7:])

    # -- spawning ---------------------------------------------------------------------------
    def spawn_at(self, what, count, pid) -> list[str]:
        """`count` characters from a roll table (each entry names a sheet) or a sheet, at place `pid`."""
        import rolltables as rt
        from character_store import CharError, list_characters, roll_spawn, spawn_copies
        from config import characters_root
        count = max(0, min(int(count or 0), 20))
        if not count:
            return []
        what = str(what or "").strip()
        tables = {t.lower(): t for t in rt.list_tables()}
        bases = {}
        for _ in range(count):
            if what.lower() in tables:
                got = str(rt.roll("{" + tables[what.lower()] + "}")).strip()
            else:
                got = what
            bases[got] = bases.get(got, 0) + 1
        sheets = {c["name"].lower(): c for c in list_characters(characters_root)}
        made = []
        txn = self.journal.current
        for base, k in bases.items():
            c = sheets.get(base.lower())
            if not c:
                console.print(f"[red]Spawn: no sheet named {escape(base)}" +
                              (f" (rolled on {escape(what)})" if base != what else "") + ".[/red]")
                continue
            try:
                rolled = roll_spawn(characters_root, c["name"], c["loc"], k, self.ruleset, taken=made)
                made += spawn_copies(characters_root, c["name"], c["loc"], k,
                                     before_write=txn.snapshot_sheet if txn else None,
                                     rolled=rolled or None, ruleset_id=self.ruleset.id)
            except CharError as e:
                console.print(f"[red]Spawn: {escape(str(e))}[/red]")
        if not made:
            return []
        self.reload_characters()
        m = self.load_map()
        if pid in (m.get("places") or {}):
            for n in made:
                m.setdefault("positions", {})[n] = pid
            self.save_map(m)
        ms = self._ms()
        ms["spawned"] = [n for n in ms["spawned"] if n in set(self.agent.character_names)] + made
        self._save_ms(ms)
        where = (m.get("places") or {}).get(pid, {}).get("name", "")
        line = f"{', '.join(made)} appear{'s' if len(made) == 1 else ''}" + (f" in {where}" if where else "")
        self.agent.append_to_active_scene(f"*{line}.*")      # the characters read who came in
        console.print(f"[bold yellow]{escape(line)}[/bold yellow]")
        return made

    def cmd_spawn(self, arg):
        """/spawn <table or sheet> <count or dice> [at <place>]"""
        text = (arg or "").strip()
        place_txt = None
        mt = re.search(r"\s+at\s+(.+)$", text, re.I)
        if mt:
            place_txt, text = mt.group(1), text[:mt.start()]
        mc = re.search(r"\s+(\d*d\d+(?:[+-]\d+)?|\d+)$", text, re.I)
        if not mc:
            console.print("[red]Usage: /spawn <table or sheet> <count or dice> [at <place>][/red]")
            return
        what, cnt = text[:mc.start()].strip(), mc.group(1)
        from dice import roll_dice
        n = int(cnt) if cnt.isdigit() else roll_dice(cnt)["total"]
        m = self.load_map()
        try:
            pid = self.find_place(place_txt, m) if place_txt else (self._hook_place or self.focus_place(m))
        except PlaceError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            return
        own = self.journal.current is None
        if own:
            self.journal.begin(f"Spawned {what}")
        try:
            self.spawn_at(what, n, pid)
            if own:
                self.journal.commit()
        except BaseException:
            if own:
                self.journal.abort()
            raise

    # -- events -----------------------------------------------------------------------------
    def _when_value(self, w, pid) -> bool:
        from rules_engine import value_of
        from ruleset import Action
        saved, self._hook_place = self._hook_place, pid
        try:
            return bool(value_of(self.ruleset, Action("when", {}), w["if"], "", {}))
        finally:
            self._hook_place = saved

    def places_sync(self):
        """Take who is where and the 'when' formulas as they are now, without running anything (after undo)."""
        if not self.live_map(self.load_map()):
            return
        ps = place_sheet(self.ruleset)
        t = self._track()
        t["party_at"] = self.party_places()
        t["when"] = {f"{i}|{pid}": self._when_value(w, pid) for i, w in enumerate(ps["events"]["when"]) for pid in t["party_at"]}
        self._save_track(t)

    def places_update(self):
        """After each input: enter / leave / when events. One undo step when any step runs."""
        m = self.load_map()
        if not self.live_map(m):
            return
        ps = place_sheet(self.ruleset)
        ev = ps["events"]
        t = self._track()
        before = list(t["party_at"])
        has_events = any(ev[e] for e in ("enter", "leave")) or ev["when"]
        if not has_events:
            now = self.party_places(m)
            if now != before:
                t["party_at"] = now
                self._save_track(t)
            return
        opened = False

        def open_txn():
            nonlocal opened
            if not opened and self.journal.current is None:
                self.journal.begin("Place events")
                opened = True

        try:
            for _round in range(6):              # steps may move people or change what the formulas see
                m = self.load_map()
                now = self.party_places(m)
                prev = set(t["party_at"])
                entered = [p for p in now if p not in prev]
                left = [p for p in t["party_at"] if p not in now]
                fired = False
                for pid in left:
                    if ev["leave"]:
                        open_txn()
                        self.run_place_steps(ev["leave"], pid, "leave")
                        fired = True
                    for k in [k for k in t["when"] if k.endswith(f"|{pid}")]:
                        del t["when"][k]
                for pid in entered:
                    if ev["enter"]:
                        open_txn()
                        self.run_place_steps(ev["enter"], pid, "enter")
                        fired = True
                t["party_at"] = now
                for i, w in enumerate(ev["when"]):
                    for pid in self.party_places():
                        key = f"{i}|{pid}"
                        v = self._when_value(w, pid)
                        was = t["when"].get(key)
                        t["when"][key] = v
                        if was is None and pid in entered:
                            continue             # coming in: this is the starting point
                        if v and not was:
                            open_txn()
                            self.run_place_steps(w["steps"], pid, w["name"])
                            fired = True
                            t["when"][key] = self._when_value(w, pid)
                if not fired:
                    break
            self._save_track(t)
            if opened:
                self.journal.commit()
        except BaseException:
            if opened:
                self.journal.abort()
            raise

    def place_turn_done(self, speaker):
        """Inside a character's turn (its undo step): the place's 'turn' steps, if the party is there."""
        ev = place_sheet(self.ruleset)["events"]
        if not ev["turn"]:
            return
        m = self.load_map()
        if not self.live_map(m):
            return
        pid = (m.get("positions") or {}).get(speaker)
        if pid and pid in self.party_places(m):
            self.run_place_steps(ev["turn"], pid, "turn", who=speaker)

    def run_place_steps(self, steps, pid, event, who=None):
        d = {"name": (self.load_map().get("places") or {}).get(pid, {}).get("name", pid)}
        saved, self._hook_place = self._hook_place, pid
        try:
            self.run_steps(d, {}, steps, who=who, event=event, place=pid)
        finally:
            self._hook_place = saved

    # -- prompts and the page ------------------------------------------------------------------
    def place_status_text(self, speaker=None) -> str:
        """Shown stats and traits of the speaker's place (or the scene's) and of the world."""
        out = []
        wf = world_sheet(self.ruleset)["fields"]
        shown_w = [k for k, f in wf.items() if f["shown"]]
        if shown_w:
            w = self.world_state()
            out.append("World: " + ", ".join(f"{wf[k]['label']} {w.get(k)}" for k in shown_w))
        m = self.load_map()
        if self.live_map(m):
            pid = (m.get("positions") or {}).get(speaker or "") or self.focus_place(m)
            if pid in (m.get("places") or {}):
                ps = place_sheet(self.ruleset)
                st = self.place_state(pid, m)
                bits = [f"{f['label']} {st.get(k)}" for k, f in ps["fields"].items() if f["shown"]]
                tr = [ps["traits"].get(x, {}).get("name", x) for x in st.get("traits", [])
                      if ps["traits"].get(x, {}).get("shown", True)]
                if bits or tr:
                    out.append(f"{st['_name']}: " + ", ".join(bits + tr))
        return ("\n".join(out) + "\n") if out else ""

    def places_payload(self) -> dict:
        ps = place_sheet(self.ruleset)
        ws = world_sheet(self.ruleset)
        m = self.load_map()
        out = {"fields": ps["fields"], "traits": ps["traits"], "world_fields": ws["fields"],
               "world": {k: v for k, v in self.world_state().items() if k not in COMPUTED},
               "places": {}}
        if ps["fields"] or ps["traits"]:
            ms = self._ms()
            occupied = set((m.get("positions") or {}).values())
            nobody = {"all": 0, "party": 0, "others": 0, **{g: 0 for g in self.ruleset.categories}}
            for pid in self.place_ids(m):     # (who stands where: only worked out where someone is)
                st = self.place_state(pid, m, ms, None if pid in occupied else nobody)
                out["places"][pid] = {k: v for k, v in st.items() if k not in ("_space", "_name")}
        return out
