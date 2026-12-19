#!/usr/bin/env python3
# webui.py — LAMATRON in the browser.
#
#   python webui.py            → opens http://127.0.0.1:8765
#
# The game engine is unchanged: the page sends the same lines you'd type in
# the terminal ("/undo", "try again", "/c", plain text...), and questions the
# rules engine asks the GM ("Target number?") show up as cards on the page.
# Standard library only — no extra dependencies.
#
# Restart (Settings → Restart): `python webui.py` is a small launcher that runs the game
# server as a child process (`--child`) and starts it again when it exits with RESTART_CODE,
# in the same console window. Ctrl+C stops both.

import os
import subprocess
import sys

RESTART_CODE = 75


def _launcher():
    """Run the server; run it again each time it asks for a restart."""
    args = [sys.executable, os.path.abspath(__file__), "--child"] + [a for a in sys.argv[1:] if a != "--child"]
    env = dict(os.environ, LAMATRON_LAUNCHER="1")
    first = True
    while True:
        child = subprocess.Popen(args + ([] if first else ["--no-browser"]), env=env)
        try:
            code = child.wait()
        except KeyboardInterrupt:          # Ctrl+C reaches the child too: let it stop
            try:
                child.wait(timeout=10)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                child.kill()
            return 0
        if code != RESTART_CODE:
            return code
        first = False
        print("\n↻ Restarting LAMATRON…\n", flush=True)


if __name__ == "__main__" and "--child" not in sys.argv and not os.environ.get("LAMATRON_NO_LAUNCHER"):
    sys.exit(_launcher())

import json

import action_table
import ai_packages
import items as itm
from rules_engine import derived_values, stat_view
import scene_state
import memory as mem
import groups as grp
import map as gmap
import queue
import re
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rich.console import Console
from rich.text import Text

HOST, PORT = "127.0.0.1", 8765
STATIC_DIR = Path(__file__).resolve().parent / "webui"


# ======================================================================
# Event hub: a version counter the page listens to, plus a short log
# ======================================================================
class Hub:
    def __init__(self):
        self.cond = threading.Condition()
        self.version = 0
        self.log = []          # [{id, level, text, t}]
        self._log_id = 0

    def bump(self):
        with self.cond:
            self.version += 1
            self.cond.notify_all()

    def add_log(self, level, text):
        text = text.strip()
        if not text:
            return
        with self.cond:
            self._log_id += 1
            self.log.append({"id": self._log_id, "level": level, "text": text, "t": time.time()})
            del self.log[:-80]
            self.version += 1
            self.cond.notify_all()

    def wait(self, since, timeout=15):
        with self.cond:
            if self.version == since:
                self.cond.wait(timeout)
            return self.version


HUB = Hub()

# Console lines that the page already shows elsewhere, or that are just noise.
_SKIP_LOG = re.compile(
    r"^(\[Token Usage\]|🎲|Rolls:|Total:|Roll:|Breakdown:|\[decision\]|Loaded character|\[Character Loading\]"
    r"|Token limit for|Requesting LLM summary"
    r"|Scene summary: checkpoints|✓ Checkpoint|→ Summarizing)"
)


class UIConsole(Console):
    """A rich Console that also forwards readable lines to the page."""

    def print(self, *objects, **kwargs):
        super().print(*objects, **kwargs)
        raw = " ".join(str(o) for o in objects)
        try:
            plain = Text.from_markup(raw).plain
        except Exception:
            plain = raw
        plain = plain.strip()
        if not plain or _SKIP_LOG.match(plain) or "[decision]" in raw or self._is_scene_line(plain):
            return
        low = raw.lower()
        level = ("error" if "[red" in low or "bold red" in str(kwargs.get("style", "")) else
                 "warn" if "[yellow" in low else
                 "ok" if "[green" in low else "info")
        HUB.add_log(level, plain)

    gm = None  # set after startup, to recognise character lines

    def _is_scene_line(self, plain):
        gm = UIConsole.gm
        if gm is None:
            return False
        return any(plain.startswith(f"{n} :") for n in gm.agent.character_names + ["Group"])


UI_CONSOLE = UIConsole()


def install_console():
    """Swap every LAMATRON module's console for the UI console."""
    import sys
    for name in ("ollama_ttrpg_agent", "mechanics", "turns", "utils", "LLM", "ruleset",
                 "sheets", "journal", "player_turn", "batch", "Prompt_Manager2000", "snitch",
                 "images", "character_store", "ruleset_store", "scene_state", "memory", "groups", "map",
                 "action_table", "rolltables", "ai_packages", "battlemap", "phases", "places", "battles", "custom_prompts"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "console"):
            mod.console = UI_CONSOLE


# ======================================================================
# Game wrapper
# ======================================================================
class Cancelled(Exception):
    pass


def build_game():
    install_console()
    from ollama_ttrpg_agent import GMInterface, OllamaAgent, PromptManager
    from config import vault_root, characters_dir, scenes_active_dir, prompts_dir
    install_console()  # modules imported just now

    class WebGM(GMInterface):
        """GMInterface whose DM questions are answered from the page."""

        def __init__(self, *a, **kw):
            self.question = None
            self._answer_q = queue.Queue()
            self._qid = 0
            super().__init__(*a, **kw)
            self.console = UI_CONSOLE

        def pick_bodies(self, name, cells, lose, board, problem=""):
            """Which bodies fall: you click them on the battle map (drawn as it is right now,
            in the middle of the action)."""
            ans = self.ask_dm(f"{name} loses {lose} of {len(cells)}: click who falls on the battle map."
                              + (f" {problem}" if problem else ""), kind="bodies",
                              extra={"name": name, "lose": lose, "cells": cells, "key": self.battle_key(name),
                                     "tokens": board.bm["tokens"], "bodies": board.bm.get("bodies") or {}})
            return ans if isinstance(ans, list) else None

        def pick_move(self, name, text, labels, board):
            """Where to: one of the labels, or a click on the battle map ("to 12,9")."""
            return self.ask_dm(f"{name}: {text} Pick below, or click a square on the battle map.", kind="moves", choices=labels,
                               extra={"name": name, "key": self.battle_key(name), "tokens": board.bm["tokens"],
                                      "bodies": board.bm.get("bodies") or {}, "facts": getattr(board, "facts", None)})

        def ask_dm(self, prompt, kind="number", default=None, choices=None, extra=None):
            from rules_engine import RuleError
            self._qid += 1
            self.question = {"id": self._qid, "prompt": prompt, "kind": kind,
                             "default": default, "choices": list(choices) if choices else None, **(extra or {})}
            HUB.bump()
            while True:
                qid, value, cancel = self._answer_q.get()
                if qid != self._qid:
                    continue
                break
            self.question = None
            HUB.bump()
            if cancel:
                raise RuleError("cancelled by the GM")
            if (value is None or value == "") and default is not None:
                return default
            if choices and value not in choices:
                # tolerate index answers
                if str(value).isdigit() and 1 <= int(value) <= len(choices):
                    return choices[int(value) - 1]
            return value

        def answer(self, qid, value, cancel=False):
            self._answer_q.put((qid, value, cancel))

    agent = OllamaAgent(vault_root, characters_dir, scenes_active_dir)
    gm = WebGM(agent, PromptManager(prompts_dir))
    UIConsole.gm = gm
    return gm


class Game:
    def __init__(self):
        from config import characters_root
        from character_store import ensure_folders
        moved = ensure_folders(characters_root)     # Characters / Mobs / NPCs; loose sheets → Characters
        self.gm = build_game()
        self.gm.show_busy = self._show_busy
        if moved:
            HUB.add_log("ok", f"Moved {len(moved)} sheet(s) into Characters/Characters: {', '.join(moved)}. "
                              "Promote or demote them in Characters.")
        self.jobs = queue.Queue()
        self.busy = None          # label of what's running, or None
        self.lock = threading.Lock()
        self.test_result = None   # last ruleset-editor test roll
        threading.Thread(target=self._worker, daemon=True).start()

    # -- ruleset editor: test roll (no changes to sheets or scene) ---------
    def test_action(self, data, action_id, actor, target, args):
        from config import RULESETS_DIR
        from ruleset import Ruleset
        from rules_engine import RuleError, resolve_action, describe_effect
        from sheets import Sheet, import_state_from_body

        def run():
            gm = self.gm
            try:
                rs = Ruleset(data, RULESETS_DIR / str(data.get("id", "draft")))
                action = rs.actions.get(action_id)
                if action is None:
                    raise RuleError(f"No action {action_id!r} in this draft.")

                def state_of(name):
                    if not name or name not in gm.agent.character_names:
                        return None
                    sheet = Sheet(gm.agent.character_paths[gm.agent.character_names.index(name)])
                    st = sheet.state(rs.id)
                    if st is None:   # preview what an import would give, without writing
                        st = rs.default_state()
                        st.update(import_state_from_body(sheet.body, rs))
                    return st

                a_state = state_of(actor)
                t_name = target or None
                t_match = gm.find_character(target) if target else None
                t_state = state_of(t_match) if t_match else None
                if t_match:
                    t_name = t_match
                if t_match and t_match == actor:
                    t_state = a_state
                result = resolve_action(rs, action, actor or "Tester", a_state, t_name, t_state,
                                        args=args, ask=gm.ask_dm)
                self.test_result = {"ok": True, "report": result.report(),
                                    "effects": [describe_effect(e) for e in result.effects],
                                    "action": action_id, "t": time.time()}
            except RuleError as e:
                self.test_result = {"ok": False, "report": str(e), "action": action_id, "t": time.time()}
            except Exception as e:
                self.test_result = {"ok": False, "report": f"{type(e).__name__}: {e}",
                                    "action": action_id, "t": time.time()}
            HUB.bump()

        self.submit_call("Testing the action…", run)

    def submit(self, text):
        self.jobs.put(text)
        HUB.bump()

    def submit_call(self, label, fn):
        """Queue a Python callable on the game thread (keeps one-thing-at-a-time)."""
        self.jobs.put((label, fn))
        HUB.bump()

    def _show_busy(self, label):
        """What's going on changed, in the middle of a job."""
        self.busy = label
        HUB.bump()

    def _label_for(self, text):
        gm = self.gm
        t = (text or "").strip()
        if t.startswith("/") or t == "*" or t.startswith("."):
            if t.lower().split(" ")[0] in ("/img", "/pic", "/picture"):
                return "Painting a picture… (about a minute)"
            if t.lower().startswith("/check"):
                return "Rolling…"
            if t.lower().split(" ")[0] in ("/t", "/checkpoint", "/s", "/end", "/scrunch"):
                return "Summarising…"
            return None
        if t.lower().startswith("try again"):
            return "Replaying the last turn…"
        if not gm.agent.character_names:
            return None
        who = "The group" if gm.current_submode == "group" else \
            gm.agent.character_names[gm.agent.active_character_index]
        return f"{who} is thinking…"

    def _worker(self):
        while True:
            job = self.jobs.get()
            if isinstance(job, tuple):
                label, fn = job
            else:
                label, fn = self._label_for(job), (lambda t=job: self.gm.dispatch(t))
            self.busy = label or "Working…"
            HUB.bump()
            try:
                with self.lock:
                    fn()
                    self.gm.after_input()            # map places: their events
            except Exception as e:  # keep the server alive whatever happens
                traceback.print_exc()
                msg = str(e)
                if "connect" in msg.lower() or "refused" in msg.lower():
                    msg = "Can't reach Ollama. Start it, then try again."
                HUB.add_log("error", f"{type(e).__name__}: {msg}")
            finally:
                self.busy = None
                HUB.bump()

    # -- state for the page ------------------------------------------------
    def state(self):
        from sheets import Sheet
        from ruleset import list_rulesets
        from config import RULESETS_DIR
        from utils import DEFAULT_MODEL_TOKEN_LIMIT
        import rolltables

        gm = self.gm
        rs = gm.ruleset
        sst = gm.effective_scene_state()          # with a map: the active character's place
        mp = gm.load_map()
        map_on = gm.live_map(mp)                   # off when the ruleset turns the world map off
        fast = gm.fast_decisions()                 # off: everyone reasons, whatever their setting
        focus = gm.focus_place(mp) if map_on else None
        raw_extras = gm.load_scene_state()["extras"]
        who_all = list(gm.agent.character_names) + [e for e in raw_extras if e not in gm.agent.character_names]
        chars = []
        for i, (name, path) in enumerate(zip(gm.agent.character_names, gm.agent.character_paths)):
            try:
                sh = Sheet(path)                 # fresh, read-only copy
                st, copy_of = sh.state(rs.id), sh.frontmatter.get("copy_of")
                profile = sh.frontmatter.get("profile")
                memories = mem.normalize(sh.frontmatter.get("memory"))
                pk_name, pk_from = ai_packages.assigned_name(rs, gm.agent.characters_dir.parent, path,
                                                             sh.frontmatter, st)
                own = sh.frontmatter.get("reasoning")
                reasons = (True, "everyone reasons") if not fast else \
                    (own, "this character") if isinstance(own, bool) else \
                    action_table.inherited_reasoning(rs, gm.agent.characters_dir.parent, path, sh.frontmatter, st)
            except Exception:
                st, copy_of, memories, reasons = None, None, [], (True, "default")
                profile = None
                pk_name, pk_from = None, ""
            chars.append({
                "index": i + 1, "name": name,
                "active": i == gm.agent.active_character_index,
                "state": st,
                "derived": derived_values(rs, name, st),
                "mods": stat_view(rs, name, st),
                "category": rs.category_of(st),
                "items": [itm.view(rs, k, e) for k, e in itm.carried(st).items() if isinstance(e, dict)],
                "copy_of": copy_of if isinstance(copy_of, str) else None,
                "profile": profile,
                "here": scene_state.is_present(sst, name),
                "memory": memories,
                "reasoning": {"on": reasons[0], "from": reasons[1]},
                "ai": {"name": pk_name, "from": pk_from} if pk_name else None,
                "place": (mp["places"][gmap.place_of(mp, name)]["name"] if map_on else None),
            })

        scene_path = gm.agent.get_active_scene_path()
        try:
            scene_raw = scene_path.read_text(encoding="utf-8") if scene_path else ""
        except OSError:
            scene_raw = ""

        lt = gm.last_turn
        can_retry = bool(lt and gm.journal.last() is lt["txn"] and lt["txn"].scene_is_tail())
        last = gm.journal.last()

        dice = [{k: v for k, v in d.items() if k != "txn"} for d in gm.dice_log[-100:]]

        return {
            "version": HUB.version,
            "busy": self.busy,
            "queued": self.jobs.qsize(),
            "ground": [{"key": k, "from": (e or {}).get("from"), **itm.view(rs, k, e or {})}
                       for k, e in gm.load_ground().items()],
            "ruleset": {"id": rs.id, "name": rs.name, "has_actions": rs.has_mechanics, "options": dict(rs.options),
                        "fast": fast,
                        "fields": {k: {"type": (f or {}).get("type", "text"), **({"lower_better": True} if f.get("lower_better") else {}),
                                       **({"short": str(f["short"])} if isinstance(f, dict) and f.get("short") else {})}
                                   for k, f in rs.sheet_fields.items()
                                   if isinstance(f, dict)},
                        "hidden_traits": [k for k, t in rs.traits.items()
                                          if isinstance(t, dict) and t.get("show_on_card") is False],
                        "hidden_conditions": [k for k, t in rs.conditions.items()
                                              if isinstance(t, dict) and t.get("show_on_card") is False],
                        "slots": [{"id": k, "name": (v or {}).get("name") or k} for k, v in rs.slots.items()],
                        "categories": [{"id": k, "name": rs.category_name(k)} for k in rs.categories]},
            "rulesets": list_rulesets(RULESETS_DIR),
            "battles": [{"id": i, "name": b.get("name") or i, "description": b.get("description") or ""}
                        for i, b in (rs.data.get("battles") or {}).items() if isinstance(b, dict)]
                       if isinstance(rs.data.get("battles"), dict) else [],
            "submode": gm.current_submode,
            "phase": gm.phase_payload(),
            "mechanics": gm.mechanics,
            "auto_mode": gm.auto_mode,
            "characters": chars,
            "scene_state": {**sst, "present": scene_state.present(sst, gm.agent.character_names)},
            "map": {
                "active": map_on, "focus": focus,
                "places": [{"id": pid, **p, "here": [] if p.get("draft") else
                            [w for w in who_all if gmap.place_of(mp, w) == pid]}
                           for pid, p in mp["places"].items()],
                "paths": mp["paths"],
                "grid": gmap.hex_grid(mp),                       # a hexcrawl map, or None
            },
            "places": gm.places_payload(),                       # place / world sheets (places.py)
            "tables": rolltables.list_tables(),
            "groups": [{"id": gid, "name": rs.category_name(gid),
                        "memory": (g or {}).get("memory", True) is not False,
                        "folder": rs.folder_of_kind(gid),
                        "reasoning": (g or {}).get("reasoning") if isinstance((g or {}).get("reasoning"), bool) else None,
                        "player": (g or {}).get("player"),
                        "ai": (g or {}).get("ai") if isinstance((g or {}).get("ai"), str) else None}
                       for gid, g in rs.categories.items()],
            "group_targets": list(gm.group_targets),
            "ai_packages": [p["name"] for p in ai_packages.list_packages()],
            "scene": {"name": scene_path.stem if scene_path else None, "raw": scene_raw},
            "dice": dice,
            "log": HUB.log[-30:],
            "question": gm.question,
            "can_retry": can_retry,
            "undo_label": last.label if last else None,
            "tokens": getattr(gm.agent, "_last_token_usage", None),
            "token_limit": DEFAULT_MODEL_TOKEN_LIMIT,
            "test_result": self.test_result,
        }


GAME: Game | None = None

SCENE_OPS = {"location", "time", "here", "feature", "fact", "fact_remove", "fact_pin", "fact_edit", "clock"}
MAP_OPS = {"place_add", "place_edit", "place_xy", "place_remove", "link", "path_edit", "unlink", "move",
           "place_hex", "grid",
           "drafts_keep", "drafts_discard"}
SCENE_KEYS = ("text", "name", "on", "remove", "index", "pinned", "value", "max", "delta")


# ======================================================================
# HTTP
# ======================================================================
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"))

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, (STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/state":
            return self._json(GAME.state())
        if self.path.startswith("/api/events"):
            return self._events()
        if self.path.startswith("/img/"):
            return self._image()
        if self.path.startswith("/api/chars") or self.path.startswith("/api/char?"):
            return self._char_get()
        if self.path == "/api/ai":
            return self._ai_get()
        if self.path.startswith("/api/table?"):
            return self._table_get()
        if self.path.startswith("/api/actions?"):
            return self._actions_get()
        if self.path == "/api/battle" or self.path.startswith("/api/battle?"):
            return self._battle(None)
        if self.path == "/api/settings":
            import settings_store
            return self._json(settings_store.describe())
        if self.path.startswith("/api/prompt?"):
            return self._prompt_get()
        if self.path == "/api/catalog":
            import catalog
            return self._json(catalog.as_json())
        if self.path == "/api/context/words":
            import wording
            return self._json({"defaults": wording.DEFAULTS, "groups": wording.GROUPS})
        if self.path.startswith("/api/ruleset/"):
            from config import RULESETS_DIR
            from ruleset_store import StoreError, read_pack
            rid = self.path.rsplit("/", 1)[-1]
            try:
                return self._json(read_pack(RULESETS_DIR, rid))
            except StoreError as e:
                return self._json({"error": str(e)}, 404)
        self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "bad json"}, 400)
        if self.path == "/api/send":
            GAME.submit(str(data.get("text", "")))
            return self._json({"ok": True})
        if self.path == "/api/answer":
            GAME.gm.answer(data.get("id"), data.get("value"), bool(data.get("cancel")))
            return self._json({"ok": True})
        if self.path == "/api/prompt/try":
            return self._prompt_try(data)
        if self.path == "/api/context/try":
            return self._context_try(data)
        if self.path == "/api/context/around_default":       # today's "Around you", as steps, with these words
            import wording

            class _R:
                pass
            r = _R()
            r.data = {"battlemap": {"words": data.get("words") if isinstance(data.get("words"), dict) else {}}}
            return self._json(wording.default_around(r))
        if self.path.startswith("/api/ruleset"):
            return self._ruleset_post(data)
        if self.path == "/api/char/edit":
            return self._char_edit(data)
        if self.path == "/api/scene/edit":
            return self._scene_edit(data)
        if self.path == "/api/scene/lines":
            return self._scene_lines(data)
        if self.path == "/api/memory/edit":
            return self._memory_edit(data)
        if self.path in ("/api/ai", "/api/ai/preview"):
            return self._ai_post(data)
        if self.path == "/api/groups":
            return self._groups(data)
        if self.path == "/api/map":
            return self._map(data)
        if self.path == "/api/places":
            return self._places(data)
        if self.path == "/api/battle":
            return self._battle(data)
        if self.path == "/api/act":          # you take a character's turn (no LLM)
            gm, name = GAME.gm, GAME.gm.find_character(str(data.get("name", "")))
            if not name:
                return self._json({"error": "Not at the table."}, 404)
            decision = {k: data.get(k) for k in ("action", "target", "args", "move")}
            GAME.submit_call(f"{name} acts…", lambda: gm.play_action(name, decision))
            return self._json({"ok": True})
        if self.path == "/api/restart":
            if not os.environ.get("LAMATRON_LAUNCHER"):
                return self._json({"error": "Lamatron wasn't started with start.bat / python webui.py, so it can't "
                                            "restart itself: close it and start it again."}, 409)
            if not GAME.lock.acquire(timeout=2):     # not halfway through a turn
                return self._json({"error": "The game is busy (a turn is running): try again in a moment."}, 409)
            HUB.add_log("ok", "Restarting…")
            threading.Thread(target=_restart_soon, daemon=True).start()   # after this answer is sent
            return self._json({"ok": True})
        if self.path == "/api/settings":
            import settings_store
            if not GAME.lock.acquire(timeout=2):     # not halfway through a turn
                return self._json({"error": "The game is busy (a turn is running): save again in a moment."}, 409)
            try:
                out = settings_store.save(data.get("values"))
            except (settings_store.SettingsError, OSError, SyntaxError) as e:
                return self._json({"error": str(e)}, 400)
            finally:
                GAME.lock.release()
            if out["changed"]:
                HUB.add_log("ok", "Settings saved to config.py: " + ", ".join(out["changed"]) +
                            (f" (restart for {', '.join(out['restart'])})" if out["restart"] else ""))
            return self._json({**out, **settings_store.describe()})
        if self.path.startswith("/api/char/") or self.path.startswith("/api/ground/") or self.path == "/api/folders":
            return self._char_post(data)
        self._json({"error": "not found"}, 404)

    def _image(self):
        """Serve a picture from Scenes/Images (file name only, no paths)."""
        from urllib.parse import unquote
        from config import IMAGES_DIR
        name = unquote(self.path[len("/img/"):].split("?")[0])
        if "/" in name or "\\" in name or name.startswith(".") or not name:
            return self._send(404, b"")
        path = IMAGES_DIR / name
        if not path.is_file():
            return self._send(404, b"")
        ext = path.suffix.lower()
        ctype = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                 ".webp": "image/webp", ".gif": "image/gif"}.get(ext)
        if not ctype:
            return self._send(404, b"")
        self.send_response(200)
        data = path.read_bytes()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=86400")
        self.end_headers()
        self.wfile.write(data)

    # -- character editor -------------------------------------------------
    def _char_get(self):
        from urllib.parse import parse_qs, urlparse
        from config import characters_root
        from character_store import BUILTIN_FOLDERS, CharError, folders, list_characters, read_character
        from action_table import folder_settings, weights_of
        rs = GAME.gm.ruleset
        fsettings = folder_settings(characters_root)
        u = urlparse(self.path)
        if u.path == "/api/chars":
            import rolltables
            return self._json({
                "characters": list_characters(characters_root),
                "folders": [{"name": f, "builtin": f in BUILTIN_FOLDERS, "kind": rs.kind_for_folder(f),
                             "starts": rs.starting_kind(f) if rs.categories else None,
                             "reasoning": (fsettings.get(f) or {}).get("reasoning", True) is not False,
                             "ai": (fsettings.get(f) or {}).get("ai")}
                            for f in folders(characters_root)],
                "tables": rolltables.list_tables(),
                "ruleset": {"id": rs.id, "name": rs.name, "fields": rs.sheet_fields,
                            "categories": [{"id": k, "name": rs.category_name(k)} for k in rs.categories],
                            "slots": [{"id": k, "name": (v or {}).get("name") or k} for k, v in rs.slots.items()],
                            "items": {k: {"name": (v or {}).get("name") or k, "slot": (v or {}).get("slot")}
                                      for k, v in rs.items.items() if isinstance(v, dict)},
                            "conditions": list(rs.conditions.keys()),
                            "traits": list(rs.traits.keys())},
            })
        q = parse_qs(u.query)
        try:
            out = read_character(characters_root, q.get("name", [""])[0], q.get("loc", ["table"])[0], rs)
            out["derived"] = derived_values(rs, out["name"], out.get("state") or out.get("state_preview"))
            out["mods"] = stat_view(rs, out["name"], out.get("state") or out.get("state_preview"))
            st_ = out.get("state") or out.get("state_preview") or {}
            out["items_allowed"] = [k for k in rs.items if itm.allowed(rs, k, out["name"], st_)]
            return self._json(out)
        except CharError as e:
            return self._json({"error": str(e)}, 404)

    # -- AI packages ---------------------------------------------------------
    def _ai_get(self):
        import ai_packages as aip
        gm = GAME.gm
        pkgs = aip.list_packages()
        tags = sorted(set(aip.ruleset_tags(gm.ruleset)) | {t for p in pkgs for t in p["tags"]})
        for p in pkgs:
            p["users"] = aip.users(gm, p["name"])
        return self._json({"packages": pkgs, "tags": tags, "ruleset_tags": aip.ruleset_tags(gm.ruleset),
                           "ruleset": gm.ruleset.name, "has_strength": gm.ruleset.data.get("strength") is not None,
                           "groups": bool(gm.ruleset.categories),
                           "actions": [{"id": a.id, "name": a.name, "tags": [str(t).lower() for t in a.raw.get("tags") or []]}
                                       for a in gm.ruleset.actions.values() if not a.automatic],
                           "table": list(gm.agent.character_names)})

    def _table_get(self):
        """A character's action table right now (the card's 🎲 tooltip)."""
        from urllib.parse import parse_qs, urlparse
        gm = GAME.gm
        name = gm.find_character(parse_qs(urlparse(self.path).query).get("name", [""])[0])
        if not name:
            return self._json({"error": "Not at the table."}, 404)
        if not GAME.lock.acquire(timeout=1):
            return self._json({"busy": True})
        try:
            rows, notes = action_table.table(gm, name)
            pkg, where = ai_packages.package_of(gm, name)
            on, why = action_table.reasoning_of(gm, name)
            return self._json({"rows": rows, "notes": notes, "package": pkg["name"] if pkg else None,
                               "package_from": where, "reasoning": on, "reasoning_from": why})
        finally:
            GAME.lock.release()

    def _actions_get(self):
        """What a character can do right now (the Actions panel)."""
        from urllib.parse import parse_qs, urlparse
        gm = GAME.gm
        name = gm.find_character(parse_qs(urlparse(self.path).query).get("name", [""])[0])
        if not name:
            return self._json({"error": "Not at the table."}, 404)
        if not GAME.lock.acquire(timeout=1):
            return self._json({"busy": True})
        try:
            return self._json(gm.available_now(name))
        finally:
            GAME.lock.release()

    def _battle(self, data):
        """GET: the battle map of ?key=<place id> (default: the scene's place).
        POST {key, op: on|size|grid|token|object_add|object_edit|object_cells|object_move|object_remove|move, ...}:
        applied at once (undo-able), the new map answered."""
        from urllib.parse import parse_qs, urlparse
        from battlemap import BattleError
        gm = GAME.gm
        key = parse_qs(urlparse(self.path).query).get("key", [None])[0] if data is None else data.get("key")
        if data is None:                       # reading only: no need to wait for a turn to end
            return self._json(gm.battle_payload(key))
        if not GAME.lock.acquire(timeout=2):
            return self._json({"error": "A turn is in progress. Try again when it's done."}, 409)
        try:
            if data is not None:
                op = str(data.get("op") or "")
                kw = {k: data[k] for k in ("name", "x", "y", "w", "h", "id", "kind", "note", "value",
                                           "ow", "oh", "traits", "effects", "shape", "orient", "cells", "body", "owner",
                                           "conditions", "stats", "trait_values") if k in data}
                if op == "move":               # "toward Durg", "north-east 3"…: like /move
                    who = gm.find_character(str(data.get("name", "")))
                    if not who:
                        return self._json({"error": "Who moves?"}, 400)
                    if not gm.battle_move(who, str(data.get("how", ""))):
                        return self._json({"error": "That move isn't possible (see the log)."}, 400)
                else:
                    try:
                        label = gm.battle_edit(key or "", op, **kw)
                    except BattleError as e:
                        return self._json({"error": str(e)}, 400)
                    if op not in ("token", "object_move", "object_cells"):
                        HUB.add_log("ok", label + ".")
                HUB.bump()
            return self._json(gm.battle_payload(key))
        finally:
            GAME.lock.release()

    def _ai_post(self, data):
        import ai_packages as aip
        gm = GAME.gm
        if self.path == "/api/ai/preview":
            # the table a character at the table would roll with this (unsaved) package
            who = gm.find_character(str(data.get("who", "")))
            if not who:
                return self._json({"error": "Pick someone at the table."}, 400)
            if not GAME.lock.acquire(timeout=2):
                return self._json({"error": "A turn is in progress. Try again when it's done."}, 409)
            try:
                pkg = {"name": data.get("name") or "this package", **aip.normalize(data.get("data") or {})}
                rows, notes = action_table.table(gm, who, package=pkg)
                base, _ = action_table.table(gm, who, package=None)
                return self._json({"rows": rows, "notes": notes, "without": base})
            finally:
                GAME.lock.release()
        try:
            op = data.get("op")
            if op == "save":
                name = aip.save(str(data.get("name", "")), data.get("data") or {}, str(data.get("description", "")),
                                old_name=data.get("old") or None)
                HUB.add_log("ok", f"Saved AI package {name}.")
            elif op == "delete":
                aip.delete(str(data.get("name", "")))
                name = None
                HUB.add_log("ok", f"Deleted AI package {data.get('name')}.")
            else:
                return self._json({"error": "Unknown change."}, 400)
        except aip.PackageError as e:
            return self._json({"error": str(e)}, 400)
        HUB.bump()
        return self._json({"ok": True, "name": name})

    def _prompt_get(self):
        """What a character's next turn would send to the LLM, section by section."""
        from urllib.parse import parse_qs, urlparse
        from prompt_preview import preview
        q = parse_qs(urlparse(self.path).query)
        if not GAME.lock.acquire(timeout=2):
            return self._json({"error": "A turn is in progress. Try again when it's done."}, 409)
        try:
            return self._json(preview(GAME.gm, q.get("name", [""])[0], q.get("gm", [""])[0]))
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        finally:
            GAME.lock.release()

    def _prompt_try(self, data):
        """The editor's preview of a (maybe unsaved) prompt, with the game as it is now."""
        from config import RULESETS_DIR
        from prompt_preview import custom
        from ruleset import Ruleset
        gm = GAME.gm
        if not GAME.lock.acquire(timeout=2):
            return self._json({"error": "A turn is in progress. Try again when it's done."}, 409)
        was = gm.ruleset
        try:
            draft = data.get("data") or {}
            if draft.get("id") != was.id:
                return self._json({"error": f"Switch the game to this ruleset first (it's playing {was.name})."}, 409)
            gm.ruleset = Ruleset(draft, RULESETS_DIR / was.id)
            p = gm.custom_prompt(str(data.get("prompt") or ""))
            if p["id"] == "comment" and gm.agent.character_names:
                return self._json(custom(gm, p, gm.agent.character_names[gm.agent.active_character_index], None))
            d, _ = gm.phase_choosing()
            if d:
                c = gm.phase_choice()
                for o in c["options"] + c["waiting"]:          # this prompt's lines, even if the phase uses another
                    if p["id"] != c["prompt"]["id"]:
                        o["lines"] = gm.option_lines(p, o["name"], c["who"], "", o["action"], o.get("targets") or ())
                return self._json(custom(gm, p, c["who"], [(o["label"], o["lines"]) for o in c["options"]],
                                         [(o["name"], o["lines"]) for o in c["waiting"]], "Who goes next?"))
            names = gm.in_play()
            who = gm.agent.character_names[gm.agent.active_character_index] if gm.agent.character_names else None
            if not who:
                return self._json({"error": "Nobody is at the table."}, 400)
            side = action_table.relation
            opts = [n for n in names if side(gm, who, n) != "foe"] or [who]
            return self._json(custom(gm, p, who, [(n, gm.option_lines(p, n, who)) for n in opts], (), "Who goes next?"))
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        finally:
            gm.ruleset = was
            GAME.lock.release()

    def _context_try(self, data):
        """The editor's Dynamic context preview: what a character would read before choosing an action
        (Around you, goals with what they'd come to, warnings), with a (maybe unsaved) ruleset."""
        from config import RULESETS_DIR
        from ruleset import Ruleset
        gm = GAME.gm
        if not GAME.lock.acquire(timeout=2):
            return self._json({"error": "A turn is in progress. Try again when it's done."}, 409)
        was = gm.ruleset
        try:
            draft = data.get("data") or {}
            if draft.get("id") != was.id:
                return self._json({"error": f"Switch the game to this ruleset first (it's playing {was.name})."}, 409)
            names = gm.agent.character_names
            who = str(data.get("who") or "") or (names[gm.agent.active_character_index] if names else "")
            if who not in names:
                return self._json({"error": "Nobody is at the table." if not names else f"{who} isn't at the table."}, 400)
            gm.ruleset = Ruleset(draft, RULESETS_DIR / was.id)
            self._drop_caches(gm)
            import utils
            story, utils.STORY_RESULTS = utils.STORY_RESULTS, gm.option("story_results")
            try:
                msgs, _ = gm.intent_messages(who, "", gm.with_orders(who, ""))
            finally:
                utils.STORY_RESULTS = story
            return self._json({"who": who, "names": list(names), "text": msgs[-1]["content"]})
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        finally:
            gm.ruleset = was
            self._drop_caches(gm)
            GAME.lock.release()

    @staticmethod
    def _drop_caches(gm):
        for k in ("_battle_cache", "_goal_cache", "_can_cache"):    # kept per file change, not per ruleset
            if hasattr(gm, k):
                delattr(gm, k)

    def _char_post(self, data):
        from config import characters_root
        from character_store import (CharError, add_folder, change_folder, create_character,
                                     move_character, preview_import, remove_copy, remove_folder,
                                     save_character, spawn_copies)
        gm = GAME.gm
        if self.path == "/api/char/import":
            return self._json({"state": preview_import(data.get("body", ""), gm.ruleset)})
        if self.path == "/api/char/spawn/preview":
            from character_store import roll_spawn
            from rolltables import RollError
            try:
                rolled = roll_spawn(characters_root, str(data.get("name", "")), data.get("loc", "table"),
                                    data.get("count", 1), gm.ruleset, taken=data.get("taken") or [],
                                    only=data.get("only") or None, current=data.get("current"))
            except (CharError, RollError) as e:
                return self._json({"error": str(e)}, 400)
            return self._json({"rolled": rolled})

        # Everything below writes files: wait for the game thread to be free.
        if not GAME.lock.acquire(timeout=2):
            return self._json({"busy": True, "message": "A turn is in progress. Answer any question "
                               "on screen, then save again."}, 409)
        try:
            name, loc = str(data.get("name", "")).strip(), data.get("loc", "table")
            if self.path == "/api/char/save":
                txn = gm.journal.begin(f"Edited {name}'s sheet")
                try:
                    out = save_character(
                        characters_root, name, loc, gm.ruleset,
                        expected_hash=data.get("hash", ""), body=data.get("body"),
                        state=data.get("state"), frontmatter_yaml=data.get("frontmatter_yaml"),
                        appearance=data.get("appearance"), spawn=data.get("spawn"),
                        reasoning=data["reasoning"] if "reasoning" in data else ...,
                        ai=data["ai"] if "ai" in data else ...,
                        force=bool(data.get("force")), before_write=txn.snapshot_sheet)
                    gm.journal.commit()
                except BaseException:
                    gm.journal.abort()
                    raise
                if out.get("saved") and not out.get("unchanged"):
                    HUB.add_log("ok", f"Saved {name}'s sheet.")
                HUB.bump()
                return self._json(out)
            if self.path == "/api/char/new":
                where = "shelf" if data.get("loc") == "shelf" else "table"
                path = create_character(characters_root, name, data.get("folder"), where)
                gm.reload_characters()
                HUB.add_log("ok", f"{name} joined the table." if where == "table"
                            else f"New sheet: Characters/{path.parent.name}/{name}.")
                return self._json({"ok": True, "name": name, "loc": where})
            if self.path == "/api/folders":
                op = data.get("op")
                if op == "ai":
                    from action_table import set_folder_setting
                    from character_store import match_folder
                    f = match_folder(characters_root, data.get("folder"))
                    if not f:
                        raise CharError("That folder doesn't exist any more.")
                    pk = str(data.get("package") or "").strip() or None
                    set_folder_setting(characters_root, f, "ai", pk)
                    HUB.add_log("ok", f"{f}: AI package {pk}." if pk else f"{f}: no AI package.")
                    return self._json({"ok": True, "folder": f})
                if op == "reasoning":
                    from action_table import set_folder_setting
                    from character_store import match_folder
                    f = match_folder(characters_root, data.get("folder"))
                    if not f:
                        raise CharError("That folder doesn't exist any more.")
                    on = bool(data.get("on"))
                    set_folder_setting(characters_root, f, "reasoning", None if on else False)
                    HUB.add_log("ok", f"{f}: {'reason before acting' if on else 'roll on their action table'}.")
                    return self._json({"ok": True, "folder": f})
                if op == "add":
                    f = add_folder(characters_root, str(data.get("folder", "")))
                    HUB.add_log("ok", f"New folder: Characters/{f}.")
                elif op == "remove":
                    f = remove_folder(characters_root, str(data.get("folder", "")))
                    HUB.add_log("ok", f"Folder removed: Characters/{f}.")
                else:
                    raise CharError("Unknown folder change.")
                return self._json({"ok": True, "folder": f})
            if self.path == "/api/char/folder":
                to = str(data.get("folder", ""))
                txn = gm.journal.begin(f"{name} → {to}")
                try:
                    out = change_folder(characters_root, name, loc, to, gm.ruleset,
                                        before_write=txn.snapshot_sheet)
                    gm.journal.commit()
                except BaseException:
                    gm.journal.abort()
                    raise
                gm.reload_characters()
                bits = [f"{name}: {out['from']} → {out['folder']}"]
                if out["kind"]:
                    bits.append(f"group {gm.ruleset.category_name(out['kind'])}")
                if out["added"]:
                    bits.append(f"new stats {', '.join(out['added'])}")
                if out["was_copy"]:
                    bits.append("now a sheet of its own")
                HUB.add_log("ok", " · ".join(bits) + ".")
                return self._json({"ok": True, **out})
            if self.path in ("/api/ground/give", "/api/ground/discard"):
                ground = gm.load_ground()
                key = data.get("item")
                if key not in ground:
                    raise CharError(f"{key} isn't on the ground any more.")
                give = self.path.endswith("give")
                to = gm.find_character(data.get("to", "")) if give else None
                if give and not to:
                    raise CharError("Pick someone at the table.")
                txn = gm.journal.begin(f"{to} picked up {key}" if give else f"Discarded {key}")
                try:
                    entry = ground.pop(key)
                    entry.pop("from", None)
                    if give:
                        sheet = gm.sheet_for(to)
                        txn.snapshot_sheet(sheet.path)
                        from sheets import ensure_state
                        state = ensure_state(sheet, gm.ruleset)
                        inv = state.setdefault("items", {})
                        inv[itm.unique_name(inv, key)] = entry
                        sheet.set_state(gm.ruleset.id, state)
                    gm.save_ground(ground)
                    gm.journal.commit()
                except BaseException:
                    gm.journal.abort()
                    raise
                HUB.add_log("ok", f"{to} picked up {key}." if give else f"{key} discarded.")
                return self._json({"ok": True})
            if self.path in ("/api/char/spawn", "/api/char/remove"):
                spawn = self.path.endswith("spawn")
                label = f"Spawned copies of {name}" if spawn else f"Removed {name}"
                txn = gm.journal.begin(label)
                try:
                    if spawn:
                        rolled = data.get("rolled") if isinstance(data.get("rolled"), list) else None
                        made = spawn_copies(characters_root, name, loc, data.get("count", 1),
                                            before_write=txn.snapshot_sheet, rolled=rolled,
                                            ruleset_id=gm.ruleset.id)
                    else:
                        remove_copy(characters_root, name, before_write=txn.snapshot_sheet)
                        made = []
                    gm.journal.commit()
                except BaseException:
                    gm.journal.abort()
                    raise
                gm.reload_characters()
                HUB.add_log("ok", f"{', '.join(made)} joined the table." if spawn else f"{name} left the table.")
                return self._json({"ok": True, "made": made})
            if self.path == "/api/char/move":
                dst = data.get("to")
                move_character(characters_root, name, loc, dst)
                gm.reload_characters()
                HUB.add_log("ok", f"{name} {'joined' if dst == 'table' else 'left'} the table.")
                return self._json({"ok": True, "name": name, "loc": dst})
        except CharError as e:
            return self._json({"error": str(e)}, 400)
        finally:
            GAME.lock.release()
            HUB.bump()
        return self._json({"error": "not found"}, 404)

    def _char_edit(self, data):
        """Quick change to one character's stats from the table (undo-able, on the game thread):
        {name, op: "set"|"add", path, value}  or  {name, op: "condition"|"trait", value, on: bool}"""
        from sheets import get_path, set_path
        gm = GAME.gm
        name = gm.find_character(str(data.get("name", "")))
        if not name or gm.sheet_for(name) is None:
            return self._json({"error": "That character isn't at the table any more."}, 400)
        op, path, value = data.get("op"), str(data.get("path") or ""), data.get("value")
        if op in ("set", "add"):
            if not path or path in ("category", "conditions", "traits", "items"):
                return self._json({"error": "Pick a stat to change."}, 400)
            fdef = gm.ruleset.sheet_fields.get(path.split(".")[0]) or {}
            if fdef.get("type") == "derived":
                return self._json({"error": f"{path} is calculated: change what it's made of instead."}, 400)
            if op == "add" and (isinstance(value, bool) or not isinstance(value, (int, float))):
                return self._json({"error": "Add a number, like +2 or -3."}, 400)

            def apply(st):
                if op == "set":
                    set_path(st, path, value)
                else:
                    try:
                        before = get_path(st, path)
                    except KeyError:
                        before = 0
                    if isinstance(before, bool) or not isinstance(before, (int, float)):
                        raise ValueError(f"{path} isn't a number")
                    set_path(st, path, before + value)

            label = f"{name}: {path} {value:+g}" if op == "add" else f"{name}: {path} = {value}"
        elif op == "unset":
            top = path.split(".")[0]
            if not path or top in ("category", "conditions", "traits", "items") or top in gm.ruleset.sheet_fields:
                return self._json({"error": "Only a sheet's own stats can be removed (everyone's stats: Edit rules)."}, 400)

            def apply(st):
                if top not in st:
                    raise ValueError(f"{name} has no stat {top}")
                st.pop(top)

            label = f"{name}: removed own stat {top}"
        elif op in ("condition", "trait"):
            item, on = str(value or "").strip(), bool(data.get("on", True))
            if not item:
                return self._json({"error": f"Name the {op}."}, 400)
            key = "conditions" if op == "condition" else "traits"
            vals = data.get("values") if op == "trait" and isinstance(data.get("values"), dict) else None

            def apply(st):
                items = st.setdefault(key, [])
                if on and item not in items:
                    items.append(item)
                elif not on and item in items:
                    items.remove(item)
                if op == "trait":                    # how the trait is set for them ("captured": "inside")
                    tv = st.get("trait_values") if isinstance(st.get("trait_values"), dict) else {}
                    if on and vals:
                        tv[item] = vals
                    elif not on:
                        tv.pop(item, None)
                    if tv:
                        st["trait_values"] = tv
                    else:
                        st.pop("trait_values", None)

            label = f"{name}: {'+' if on else '-'}{item}"
        else:
            return self._json({"error": "Unknown change."}, 400)
        GAME.submit_call(f"Editing {name}…", lambda: gm._edit_state(name, label, apply))
        return self._json({"ok": True, "queued": True})

    def _scene_edit(self, data):
        """One change to Scenes/Active/state.json, queued on the game thread (undo-able):
        {op, text?, name?, on?, remove?, index?, pinned?, value?, max?, delta?}"""
        op = str(data.get("op") or "")
        if op not in SCENE_OPS:
            return self._json({"error": "Unknown change."}, 400)
        kw = {k: data[k] for k in SCENE_KEYS if k in data}
        gm = GAME.gm
        GAME.submit_call("Updating the scene…", lambda: gm.scene_edit(op, **kw))
        return self._json({"ok": True, "queued": True})

    def _scene_lines(self, data):
        """Change or delete one entry of the story: {start, end (lines, end excluded), old (those lines), text ("" deletes)}.
        Checked now (so the page can say why not), done on the game thread (undo-able)."""
        gm = GAME.gm
        try:
            start, end = int(data.get("start")), int(data.get("end"))
        except (TypeError, ValueError):
            return self._json({"error": "Which lines?"}, 400)
        old, text = str(data.get("old") or ""), str(data.get("text") or "")
        if GAME.busy:
            return self._json({"busy": True, "message": "Wait for the turn to finish before editing the story."})
        why = gm.scene_lines_check(start, end, old)
        if why:
            return self._json({"error": why})
        GAME.submit_call("Editing the story…", lambda: gm.scene_lines_edit(start, end, old, text))
        return self._json({"ok": True, "queued": True})

    def _memory_edit(self, data):
        """Forget or rewrite one of a character's memories: {name, op: remove|edit, index (1-based), text?}"""
        gm = GAME.gm
        name = gm.find_character(str(data.get("name", "")))
        op = data.get("op")
        if not name or op not in ("remove", "edit"):
            return self._json({"error": "Unknown change."}, 400)
        GAME.submit_call(f"Editing {name}'s memories…",
                         lambda: gm.memory_edit(name, op, data.get("index"), data.get("text")))
        return self._json({"ok": True, "queued": True})

    def _map(self, data):
        """Map changes, queued on the game thread (undo-able, except dragging places around):
        {op: place_add|place_edit|place_xy|place_remove|link|path_edit|unlink|move|drafts_keep|
        drafts_discard|draft, ...}"""
        op = str(data.get("op") or "")
        keys = ("id", "name", "description", "x", "y", "near", "a", "b", "label", "locked", "who",
                "c", "r", "shape", "orient", "w", "h")
        kw = {k: data[k] for k in keys if k in data}
        gm = GAME.gm
        if op == "scene_place":
            GAME.submit_call("Moving the scene…", lambda: gm.map_set_scene_place(data.get("name", "")))
            return self._json({"ok": True, "queued": True})
        if op == "paint":                      # hex map: a place trait on hexes
            GAME.submit_call("Painting the map…", lambda: gm.map_paint(data.get("cells"), data.get("trait"),
                                                                       data.get("add", True) is not False))
            return self._json({"ok": True, "queued": True})
        if op == "draft":
            GAME.submit_call("Drafting places… (two small calls)",
                             lambda: gm.map_draft(data.get("text", ""), data.get("near")))
            return self._json({"ok": True, "queued": True})
        if op not in MAP_OPS:
            return self._json({"error": "Unknown change."}, 400)
        GAME.submit_call("Updating the map…", lambda: gm.map_edit(op, journaled=op != "place_xy", **kw))
        return self._json({"ok": True, "queued": True})

    def _places(self, data):
        """A place's or the world's stats and traits, set by hand (undo-able):
        {on: "world" | place id, field, value} or {on, trait, add: true|false}"""
        gm = GAME.gm
        on = str(data.get("on") or "")
        ref = "@world" if on == "world" else f"@place:{on}"
        if "field" in data:
            field = str(data["field"])
            value = data.get("value")
            label = f"{field} = {value}"
            fn = lambda st: st.__setitem__(field, value)          # noqa: E731
        elif "trait" in data:
            trait, add = str(data["trait"]), bool(data.get("add"))
            label = ("+" if add else "-") + trait

            def fn(st):
                items = st.setdefault("traits", [])
                if add and trait not in items:
                    items.append(trait)
                if not add and trait in items:
                    items.remove(trait)
        else:
            return self._json({"error": "Nothing to change."}, 400)
        GAME.submit_call("Changing the map…", lambda: gm.edit_space(ref, f"{gm.space_name(ref)}: {label}", fn))
        return self._json({"ok": True, "queued": True})

    def _groups(self, data):
        """Groups = the active ruleset's kinds. {op: add|rename|remove|memory|move|folder, id?, folder?, name?, on?, who?}
        Queued on the game thread; ruleset.json is saved (with history) and reloaded."""
        op = data.get("op")
        if op not in ("add", "rename", "remove", "memory", "move", "folder", "reasoning", "ai", "player"):
            return self._json({"error": "Unknown change."}, 400)
        gm = GAME.gm

        def run():
            from config import RULESETS_DIR
            from ruleset_store import read_pack, save_pack, StoreError
            rid = gm.ruleset.id
            try:
                if op == "move":
                    who = gm.find_character(str(data.get("who", "")))
                    gid = data.get("id")
                    if not who or gid not in gm.ruleset.categories:
                        raise grp.GroupError("Pick a character at the table and a group.")
                    gm._edit_state(who, f"{who} → {gm.group_name(gid)}",
                                   lambda st: st.__setitem__("category", gid))
                    return
                pack = read_pack(RULESETS_DIR, rid)
                if pack["data"] is None:
                    raise grp.GroupError("This ruleset's file is broken: fix it in Edit rules first.")
                d = pack["data"]
                gid = data.get("id")
                if op == "add":
                    gid = grp.add_group(d, str(data.get("name", "")))
                    label = f"New group: {data.get('name')}"
                elif op == "rename":
                    grp.rename_group(d, gid, str(data.get("name", "")))
                    label = f"Group renamed: {data.get('name')}"
                elif op == "ai":
                    pk = str(data.get("package") or "").strip() or None
                    grp.set_option(d, gid, "ai", pk)
                    label = f"{gm.group_name(gid)}: " + (f"AI package {pk}" if pk else "AI package as their folder says")
                elif op == "player":
                    v = data.get("value") if data.get("value") in ("you", "ai") else None
                    grp.set_option(d, gid, "player", v)
                    label = f"{gm.group_name(gid)}: played by " + {"you": "you", "ai": "the AI"}.get(v, "whoever plays the turn")
                elif op == "reasoning":
                    v = data.get("value")
                    grp.set_option(d, gid, "reasoning", v if isinstance(v, bool) else None)
                    label = (f"{gm.group_name(gid)}: " + ("reason before acting" if v is True else
                             "roll on their action table" if v is False else "as their folder says"))
                elif op == "memory":
                    grp.set_option(d, gid, "memory", bool(data.get("on")))
                    label = f"{gm.group_name(gid)}: {'keep' if data.get('on') else 'no'} memories"
                elif op == "folder":
                    # "in this ruleset, <folder> sheets are <group>" (gid may be new: name given)
                    if not gid and data.get("name"):
                        gid = grp.add_group(d, str(data.get("name", "")))
                    folder = str(data.get("folder") or "")
                    if gid:
                        grp.set_option(d, gid, "folder", folder)
                    else:                       # untie the folder from every group
                        for g in list(grp.categories(d)):
                            if str((grp.categories(d)[g] or {}).get("folder") or "").lower() == folder.lower():
                                grp.set_option(d, g, "folder", "")
                    name_now = (grp.categories(d).get(gid) or {}).get("name") or gid if gid else None
                    label = (f"In {gm.ruleset.name}, {folder} are {name_now}" if gid
                             else f"In {gm.ruleset.name}, {folder} use the first group")
                else:
                    members = [n for n in gm.agent.character_names if gm.group_of(n) == gid]
                    grp.remove_group(d, gid, members)
                    label = f"Group removed: {gm.group_name(gid)}"
                out = save_pack(RULESETS_DIR, rid, d, None)
                if not out["saved"]:
                    raise grp.GroupError("Not saved: " + "; ".join(out["problems"][:3]))
                gm.load_ruleset(rid)
                HUB.add_log("ok", label)
            except (grp.GroupError, StoreError) as e:
                HUB.add_log("error", str(e))

        GAME.submit_call("Updating groups…", run)
        return self._json({"ok": True, "queued": True})

    def _ruleset_post(self, data):
        from config import RULESETS_DIR
        from ruleset_store import StoreError, check, create_pack, delete_pack, save_pack
        try:
            if self.path == "/api/ruleset/check":
                return self._json({"problems": check(data.get("data"), None)})
            if self.path == "/api/ruleset/new":
                pack = create_pack(RULESETS_DIR, str(data.get("id", "")).strip(),
                                   str(data.get("name", "")).strip(), data.get("copy_from") or None)
                HUB.bump()
                return self._json(pack)
            if self.path.startswith("/api/ruleset/delete/"):
                return self._ruleset_delete(self.path.rsplit("/", 1)[-1], RULESETS_DIR)
            if self.path == "/api/ruleset/test":
                GAME.test_result = None
                GAME.test_action(data.get("data") or {}, data.get("action"), data.get("actor"),
                                 data.get("target") or "", data.get("args") or {})
                return self._json({"ok": True})
            if self.path.startswith("/api/ruleset/save/"):
                rid = self.path.rsplit("/", 1)[-1]
                out = save_pack(RULESETS_DIR, rid, data.get("data"), data.get("rules_md"),
                                force=bool(data.get("force")))
                if out["saved"] and GAME.gm.ruleset.id == rid:
                    GAME.submit(f"/ruleset {rid}")      # reload the live ruleset on the game thread
                if out["saved"]:
                    HUB.add_log("ok", f"Saved ruleset {rid}.")
                return self._json(out)
        except StoreError as e:
            return self._json({"error": str(e)}, 400)
        self._json({"error": "not found"}, 404)

    def _ruleset_delete(self, rid, rulesets_dir):
        """Delete a ruleset for good. The one in use: the game switches first."""
        from ruleset import FREEFORM_ID, list_rulesets
        from ruleset_store import BUILTIN_MSG, StoreError, delete_pack
        if rid == FREEFORM_ID:
            return self._json({"error": BUILTIN_MSG}, 400)
        if rid not in list_rulesets(rulesets_dir):
            return self._json({"error": f"There's no ruleset called {rid!r}."}, 400)
        gm = GAME.gm
        switch_to = FREEFORM_ID if gm.ruleset.id == rid else None     # Freeform is always there

        def run():                                # on the game thread: never mid-turn
            if switch_to:
                gm.load_ruleset(switch_to)
            try:
                delete_pack(rulesets_dir, rid)
            except (StoreError, OSError) as e:
                HUB.add_log("error", f"Couldn't delete ruleset {rid}: {e}")
                return
            HUB.add_log("ok", f"Deleted ruleset {rid}." + (f" Now using {switch_to}." if switch_to else ""))
            HUB.bump()

        GAME.submit_call(f"Deleting ruleset {rid}…", run)
        return self._json({"ok": True, "queued": True, "switch_to": switch_to})

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        seen = -1
        try:
            while True:
                v = HUB.wait(seen, timeout=15)
                msg = f"data: {v}\n\n" if v != seen else ": ping\n\n"
                seen = v
                self.wfile.write(msg.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass


SERVER = None
RESTARTING = threading.Event()


def _restart_soon():
    """Stop serving: main() then exits with RESTART_CODE and the launcher starts Lamatron again.
    Called with GAME.lock held, so no turn is halfway through (and none starts)."""
    time.sleep(0.3)                      # let the answer reach the page
    RESTARTING.set()
    if SERVER:
        SERVER.shutdown()
    else:
        os._exit(RESTART_CODE)


def main(open_browser=True):
    global GAME, SERVER
    GAME = Game()
    server = SERVER = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    url = f"http://{HOST}:{PORT}"
    print(f"\nLAMATRON is running at {url}  (Ctrl+C to stop)\n")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    if RESTARTING.is_set():
        server.server_close()            # free the port for the next one
        sys.stdout.flush()
        os._exit(RESTART_CODE)           # past the game's own threads


if __name__ == "__main__":
    main(open_browser="--no-browser" not in sys.argv)
