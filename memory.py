# memory.py — each character's short private memory of what they witnessed.
#
# Stored in the sheet's frontmatter, outside any ruleset:
#
#   memory:
#     - {key: note_from_guard, text: "A guard slipped me a note: midnight, east wall"}
#
# Written after each checkpoint closes (/t, or a phase does it), one small structured LLM call per character,
# from the lines THAT character saw (the %%seen%% marks). Python enforces the limits.
# Read back in the character's own prompt ("### What you remember"), so a secret
# survives after its checkpoint has been summarized away (summaries only keep shared lines).
# At /end the slots are condensed into one sentence under "## Memories" in the
# sheet body, then emptied for the next scene.
#
# Memories are always taken BEFORE a checkpoint is summarized: the summarizers in turns.py
# call agent.before_summarize() first. Checkpoints are recognised by a fingerprint of their
# text (Scenes/Active/memory_log.json), so renumbering doesn't matter.

import hashlib
import json
import re

from rich.console import Console
from rich.markup import escape

from config import (MEMORY_INCLUDE_COPIES, MEMORY_NEW_PER_CHECKPOINT, MEMORY_SLOTS,
                    SUMMARY_TEMPERATURE)
from groups import keeps_memories
from utils import strip_mechanics

console = Console()

MAX_TEXT = 120
LOG_FILE = "memory_log.json"
_CHECKPOINT_H = re.compile(r"^#{1,3}\s*(?:Checkpoint|Turn)\s+(\d+)(.*)$", re.I)
_FULL = re.compile(r"^##\s*Full (?:Checkpoint|Turn)\s*$", re.I | re.M)
_FINAL_STATE = re.compile(r"^##\s*Final scene state\s*$", re.I | re.M)


# ----------------------------------------------------------------------
# Pure helpers (no files, no LLM)
# ----------------------------------------------------------------------
def scene_checkpoints(text: str) -> list[dict]:
    """Checkpoints of a scene file: [{index, live, text}] — text is the full text, without
    its summary or the end-of-scene state block."""
    parts, cur = [], None
    for line in text.splitlines():
        m = _CHECKPOINT_H.match(line)
        if m:
            cur = {"index": int(m.group(1)), "live": "in progress" in m.group(2).lower(), "lines": []}
            parts.append(cur)
            continue
        if line.startswith("# "):
            cur = None                      # another top-level section (Scene Summary, …)
            continue
        if cur is not None:
            cur["lines"].append(line)
    out = []
    for t in parts:
        body = "\n".join(t["lines"])
        full = _FULL.search(body)
        if full:
            body = body[full.end():]
        final = _FINAL_STATE.search(body)
        if final:
            body = body[:final.start()]
        out.append({"index": t["index"], "live": t["live"], "text": body.strip()})
    return out


def fingerprint(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).encode("utf-8")).hexdigest()[:16]


def clean_key(key: str) -> str:
    k = re.sub(r"[^a-z0-9]+", "_", str(key or "").lower()).strip("_")
    return k[:40] or "memory"


def clip(text: str, limit: int = MAX_TEXT) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit - 1].rsplit(" ", 1)[0]
    return cut + "…"


def normalize(raw) -> list[dict]:
    """Whatever is in the frontmatter → [{key, text}] (bad entries dropped)."""
    out = []
    if isinstance(raw, list):
        for m in raw:
            if isinstance(m, dict) and str(m.get("text", "")).strip():
                out.append({"key": clean_key(m.get("key") or m["text"]), "text": clip(m["text"])})
            elif isinstance(m, str) and m.strip():
                out.append({"key": clean_key(m), "text": clip(m)})
    return out


def apply_update(memories: list[dict], update: dict, slots: int = None, new_max: int = None):
    """Apply a model's {remember: [{key, text}], forget: [key]} with the limits.
    Returns (new_memories, changed_keys, forgotten_keys, dropped_texts)."""
    slots = MEMORY_SLOTS if slots is None else slots
    new_max = MEMORY_NEW_PER_CHECKPOINT if new_max is None else new_max
    mems = [dict(m) for m in memories]
    forgotten = []
    for key in (update.get("forget") or [])[:new_max]:
        k = clean_key(key)
        if any(m["key"] == k for m in mems):
            mems = [m for m in mems if m["key"] != k]
            forgotten.append(k)
    changed = []
    for item in (update.get("remember") or [])[:new_max]:
        if not isinstance(item, dict):
            continue
        text = clip(item.get("text"))
        if not text:
            continue
        key = clean_key(item.get("key") or text)
        mems = [m for m in mems if m["key"] != key]      # an update replaces the old one…
        mems.append({"key": key, "text": text})          # …and counts as the newest
        changed.append(key)
    dropped = []
    while len(mems) > slots:
        dropped.append(mems.pop(0)["text"])
    return mems, changed, forgotten, dropped


def prompt_block(memories: list[dict]) -> str:
    if not memories:
        return ""
    return "### What you remember\n" + "\n".join(f"- {m['text']}" for m in memories)


UPDATE_SCHEMA = {
    "type": "object",
    "properties": {
        "remember": {
            "type": "array", "maxItems": MEMORY_NEW_PER_CHECKPOINT,
            "items": {"type": "object",
                      "properties": {"key": {"type": "string", "description": "short_snake_case id"},
                                     "text": {"type": "string", "description": "first person, max 120 characters"}},
                      "required": ["key", "text"]},
        },
        "forget": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["remember", "forget"],
}


def update_messages(summary_prompt, name, description, memories, facts, seen_text) -> list[dict]:
    current = "\n".join(f"- {m['key']}: {m['text']}" for m in memories) or "(nothing yet)"
    known = "\n".join(f"- {f}" for f in facts) or "(none)"
    user = (
        f"Character: {name}\n{description}\n\n"
        f"{name}'s current memories (key: text):\n{current}\n\n"
        f"Known facts (everyone knows these: don't repeat them):\n{known}\n\n"
        f"What {name} just witnessed:\n{seen_text}\n\n"
        f"What of this will matter to {name} later? Promises, secrets, threats, debts, injuries, "
        f"who did what to {name}, and what {name} did or said that others will remember.\n"
        f"- At most {MEMORY_NEW_PER_CHECKPOINT} memories, each written by {name} in the first person, "
        f"at most {MAX_TEXT} characters.\n"
        "- To update a memory, reuse its key. Put keys of memories that are no longer true in 'forget'.\n"
        "- Nothing worth remembering: return empty lists.\n"
        "Answer with JSON only: remember, forget."
    )
    return [{"role": "system", "content": summary_prompt}, {"role": "user", "content": user}]


def condense_messages(summary_prompt, name, memories) -> list[dict]:
    lines = "\n".join(f"- {m['text']}" for m in memories)
    user = (
        f"These are {name}'s memories of the scene that just ended:\n{lines}\n\n"
        f"Write ONE sentence, in the third person, starting with \"{name} remembers\", that keeps "
        "what matters most. No list, no heading, just the sentence."
    )
    return [{"role": "system", "content": summary_prompt}, {"role": "user", "content": user}]


def add_to_memories_section(body: str, sentence: str) -> str:
    """Add '- sentence' as the last bullet of the '## Memories' section (made at the end if missing)."""
    bullet = f"- {sentence}"
    lines = body.rstrip("\n").split("\n")
    start = next((i for i, l in enumerate(lines) if re.match(r"^##\s*Memories\s*$", l, re.I)), None)
    if start is None:
        return body.rstrip("\n") + f"\n\n## Memories\n{bullet}\n"
    end = next((i for i in range(start + 1, len(lines)) if re.match(r"^#{1,2}\s", lines[i])), len(lines))
    insert_at = end
    while insert_at - 1 > start and not lines[insert_at - 1].strip():
        insert_at -= 1                     # before the blank lines that end the section
    lines.insert(insert_at, bullet)
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------
# Mixin for GMInterface
# ----------------------------------------------------------------------
class MemoryMixin:
    @property
    def memory_log_path(self):
        return self.agent.scenes_active_dir / LOG_FILE

    def memories_of(self, name) -> list[dict]:
        sheet = self.sheet_for(name)
        return normalize(sheet.frontmatter.get("memory")) if sheet else []

    def memory_prompt_text(self, name) -> str:
        return prompt_block(self.memories_of(name)) if MEMORY_SLOTS > 0 else ""

    def _write_memories(self, name, memories):
        sheet = self.sheet_for(name)
        if sheet is None:
            return
        txn = self.journal.current
        if txn:
            txn.snapshot_sheet(sheet.path)
        if memories:
            sheet.frontmatter["memory"] = memories
        else:
            sheet.frontmatter.pop("memory", None)
        _rewrite(sheet)

    # -- which checkpoints still need memories ---------------------------------
    def _load_log(self, scene_name):
        try:
            data = json.loads(self.memory_log_path.read_text(encoding="utf-8"))
            if data.get("scene") == scene_name and isinstance(data.get("done"), list):
                return data
        except (OSError, ValueError, AttributeError):
            pass
        return None

    def _save_log(self, log):
        txn = self.journal.current
        if txn:
            txn.snapshot_sheet(self.memory_log_path)
        log["done"] = log["done"][-300:]
        self.memory_log_path.write_text(json.dumps(log), encoding="utf-8")

    def _rememberers(self):
        """Table characters who keep memories (copies like 'Goblin 2' are skipped by default)."""
        out = []
        for name in self.agent.character_names:
            sheet = self.sheet_for(name)
            if sheet is None:
                continue
            if not MEMORY_INCLUDE_COPIES and isinstance(sheet.frontmatter.get("copy_of"), str):
                continue
            if not keeps_memories(self.ruleset, sheet.state(self.ruleset.id)):
                continue                     # the group says its members keep no memories
            out.append(name)
        return out

    def remember_finished_checkpoints(self, include_in_progress=False):
        """Take memories for every checkpoint that doesn't have them yet. Called before any
        summary (agent.before_summarize) and when a checkpoint closes. Safe to call often."""
        if MEMORY_SLOTS <= 0:
            return
        scene_path = self.agent.get_active_scene_path()
        if not scene_path or not scene_path.exists():
            return
        parts = [t for t in scene_checkpoints(scene_path.read_text(encoding="utf-8")) if t["text"]]
        log = self._load_log(scene_path.name)
        if log is None:
            # First use in this scene: older ones count as done (no flood of calls).
            log = {"scene": scene_path.name,
                   "done": [fingerprint(t["text"]) for t in parts if not t["live"]]}
            with self.journal.within("Memory log started"):
                self._save_log(log)
        todo = [t for t in parts if fingerprint(t["text"]) not in log["done"]
                and (include_in_progress or not t["live"])]
        for t in todo:
            self._memorize_checkpoint(t, log)

    def _memorize_checkpoint(self, part, log):
        facts = [f["text"] for f in self.load_scene_state()["facts"]]
        with self.journal.within(f"Memories after checkpoint {part['index']}"):
            for name in self._rememberers():
                seen = strip_mechanics(part["text"], name).strip()
                if not seen:
                    continue                        # saw nothing of it: no call
                sheet = self.sheet_for(name)
                description = clip(sheet.body.replace("## Description", "").strip(), 500)
                current = self.memories_of(name)
                msgs = update_messages(self.pm.summary_prompt(), name, description, current, facts, seen)
                try:
                    raw = self.agent.chat(msgs, temperature=SUMMARY_TEMPERATURE, format=UPDATE_SCHEMA)
                    update = json.loads(raw)
                    if not isinstance(update, dict):
                        raise ValueError("not an object")
                except (ValueError, TypeError) as e:
                    console.print(f"[yellow]{escape(name)}: unreadable memory update ({escape(str(e))}) — kept as is.[/yellow]")
                    continue
                mems, changed, forgotten, dropped = apply_update(current, update)
                if mems != current:
                    self._write_memories(name, mems)
                if changed:
                    console.print(f"[dim cyan]{escape(name)} remembers: {escape(', '.join(changed))}[/dim cyan]")
                if forgotten:
                    console.print(f"[dim cyan]{escape(name)} forgot: {escape(', '.join(forgotten))}[/dim cyan]")
                for d in dropped:
                    console.print(f"[dim]{escape(name)}'s oldest memory made room: {escape(d)}[/dim]")
            log["done"].append(fingerprint(part["text"]))
            self._save_log(log)

    # -- end of scene ----------------------------------------------------
    def condense_memories(self):
        """/end: each character's memories become one sentence under '## Memories'."""
        if MEMORY_SLOTS <= 0:
            return
        self.journal.begin("End of scene: memories condensed")
        try:
            for name in self._rememberers():
                mems = self.memories_of(name)
                if not mems:
                    continue
                raw = self.agent.chat(condense_messages(self.pm.summary_prompt(), name, mems),
                                      temperature=SUMMARY_TEMPERATURE)
                sentence = " ".join(str(raw or "").split()).strip().lstrip("-• ").strip()
                if not sentence:
                    console.print(f"[yellow]{escape(name)}: no summary came back — memories kept.[/yellow]")
                    continue
                sheet = self.sheet_for(name)
                txn = self.journal.current
                if txn:
                    txn.snapshot_sheet(sheet.path)
                sheet.body = add_to_memories_section(sheet.body, clip(sentence, 400))
                sheet.frontmatter.pop("memory", None)
                _rewrite(sheet)
                console.print(f"[cyan]{escape(name)}'s memories of this scene → ## Memories[/cyan]")
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise

    # -- GM edits (web UI) ---------------------------------------------
    def memory_edit(self, name, op, index=None, text=None) -> bool:
        mems = self.memories_of(name)
        try:
            i = int(index) - 1
            if not 0 <= i < len(mems):
                raise ValueError
        except (TypeError, ValueError):
            console.print(f"[red]{escape(name)} has no memory #{escape(str(index))}.[/red]")
            return False
        if op == "remove":
            label = f"{name} forgot: {mems.pop(i)['text']}"
        elif op == "edit" and clip(text):
            mems[i] = {"key": mems[i]["key"], "text": clip(text)}
            label = f"{name}'s memory #{i + 1}: {mems[i]['text']}"
        else:
            console.print("[red]Unknown memory change.[/red]")
            return False
        self.journal.begin(label)
        try:
            self._write_memories(name, mems)
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        console.print(f"[green]{escape(label)}[/green]")
        return True


def _rewrite(sheet):
    """Write a sheet's frontmatter + body back to its file."""
    from sheets import join_frontmatter
    text = join_frontmatter(sheet.frontmatter, sheet.body)
    sheet.path.write_text(text, encoding="utf-8")
    sheet.text = text
