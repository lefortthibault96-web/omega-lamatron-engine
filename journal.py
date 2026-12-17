# journal.py — undo support for anything that changes the scene or sheets.
#
# Each player turn / roll / GM edit is one Transaction:
#   - scene appends are recorded as exact bytes, so they can be removed
#     only if they are still the tail of the scene file;
#   - a step that rewrites the scene file (a new checkpoint, summaries) keeps it whole, before
#     and after; a rewrite that isn't a step of its own (rewrote()) moves the earlier steps along,
#     so they can still be undone;
#   - sheet files are snapshotted (before/after), and restored only if the
#     sheet hasn't been edited since.
# If something changed in between, undo does the safe thing and says so.
#
# The history is kept in a file (undo.json next to config.py) after each step, so it
# survives a restart. That's safe for the same reason: undo only touches a file that is
# still exactly as the step left it.

import base64
import json
from contextlib import contextmanager
from pathlib import Path
from rich.console import Console

console = Console()


class Transaction:
    def __init__(self, label: str):
        self.label = label
        self.scene_file: Path | None = None
        self.scene_offset: int | None = None
        self.scene_payloads: list[bytes] = []
        self.scene_before: bytes | None = None    # the whole file, when this step rewrote it
        self.scene_after: bytes | None = None
        self.sheets: dict[Path, dict] = {}   # path -> {"before": str, "after": str}
        self.meta: dict = {}

    # -- recording ---------------------------------------------------------
    def record_append(self, file: Path, offset: int, payload: bytes):
        if self.scene_file is None:
            self.scene_file, self.scene_offset = Path(file), offset
        if Path(file) == self.scene_file:
            self.scene_payloads.append(payload)

    def snapshot_sheet(self, path: Path):
        path = Path(path)
        if path not in self.sheets:      # before=None: the file didn't exist (a spawned copy)
            before = path.read_text(encoding="utf-8") if path.exists() else None
            self.sheets[path] = {"before": before, "after": None}

    def finalize(self):
        for path, snap in self.sheets.items():
            snap["after"] = path.read_text(encoding="utf-8") if path.exists() else None

    # -- kept on disk ---------------------------------------------------------
    def to_dict(self) -> dict:
        return {"label": self.label,
                "scene_file": str(self.scene_file) if self.scene_file else None,
                "scene_offset": self.scene_offset,
                "scene_payloads": [base64.b64encode(b).decode("ascii") for b in self.scene_payloads],
                **({"scene_before": base64.b64encode(self.scene_before).decode("ascii"),
                    "scene_after": base64.b64encode(self.scene_after).decode("ascii")} if self.scene_after is not None else {}),
                "sheets": [{"path": str(p), "before": s["before"], "after": s["after"]} for p, s in self.sheets.items()]}

    @classmethod
    def from_dict(cls, d: dict) -> "Transaction":
        t = cls(str(d["label"]))
        t.scene_file = Path(d["scene_file"]) if d.get("scene_file") else None
        t.scene_offset = d.get("scene_offset")
        t.scene_payloads = [base64.b64decode(x) for x in d.get("scene_payloads") or []]
        if d.get("scene_after") is not None and t.scene_file:
            t.scene_before, t.scene_after = base64.b64decode(d["scene_before"]), base64.b64decode(d["scene_after"])
        for s in d.get("sheets") or []:
            t.sheets[Path(s["path"])] = {"before": s.get("before"), "after": s.get("after")}
        if t.scene_payloads and (t.scene_file is None or not isinstance(t.scene_offset, int)):
            raise ValueError("scene step without its file")
        return t

    @property
    def empty(self) -> bool:
        return not self.scene_payloads and self.scene_before == self.scene_after and not any(
            s["before"] != s["after"] for s in self.sheets.values())

    # -- undo ------------------------------------------------------------
    def scene_is_tail(self) -> bool:
        if not self.scene_payloads and self.scene_after is None:
            return True
        try:
            data = self.scene_file.read_bytes()
        except OSError:
            return False
        if self.scene_after is not None:
            return data == self.scene_after
        blob = b"".join(self.scene_payloads)
        return len(data) == self.scene_offset + len(blob) and data[self.scene_offset:] == blob

    def undo(self, append_note=None) -> list[str]:
        """Revert. Returns human-readable notes about anything that couldn't be reverted."""
        notes = []
        for path, snap in self.sheets.items():
            if snap["before"] == snap["after"]:
                continue
            current = path.read_text(encoding="utf-8") if path.exists() else None
            if current == snap["after"]:
                if snap["before"] is None:          # it was created: remove it again
                    path.unlink(missing_ok=True)
                else:                               # edited or deleted: put it back
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(snap["before"], encoding="utf-8")
            else:
                notes.append(f"{path.stem}: sheet was edited since — left as is")

        if self.scene_payloads or self.scene_after is not None:
            if self.scene_is_tail() and self.scene_after is not None:
                self.scene_file.write_bytes(self.scene_before)
            elif self.scene_is_tail():
                with open(self.scene_file, "r+b") as f:
                    f.truncate(self.scene_offset)
            else:
                notes.append("scene text kept (other lines were added after it)")
                if append_note:
                    append_note(f"*[GM undid: {self.label}]*")
        return notes


class Journal:
    def __init__(self, depth: int = 30, path: Path | None = None):
        self.depth = depth
        self.stack: list[Transaction] = []
        self.current: Transaction | None = None
        self.path = Path(path) if path else None     # where the history is kept (None: memory only)
        self.after_commit = None      # called once a step is kept (a checkpoint's summaries: they join it)
        self._joining = False
        self._load()

    def _load(self):
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.stack = [Transaction.from_dict(d) for d in data.get("steps") or []][-self.depth:]
        except (OSError, ValueError, KeyError, TypeError) as e:
            console.print(f"[yellow]Couldn't read the undo history ({self.path.name}): {e}. Starting a new one.[/yellow]")
            self.stack = []
        if self.stack:
            console.print(f"[dim]Undo history: {len(self.stack)} step(s) kept from last time.[/dim]")

    def save(self):
        if not self.path:
            return
        try:
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps({"version": 1, "steps": [t.to_dict() for t in self.stack]}, ensure_ascii=False),
                           encoding="utf-8")
            tmp.replace(self.path)
        except (OSError, TypeError, ValueError) as e:
            console.print(f"[yellow]Couldn't save the undo history: {e}[/yellow]")

    def begin(self, label: str) -> Transaction:
        if self.current is not None:  # nested begin: keep the outer one
            return self.current
        self.current = Transaction(label)
        return self.current

    def commit(self):
        txn, self.current = self.current, None
        if txn is None:
            return None
        txn.finalize()
        if not txn.empty:
            self.stack.append(txn)
            if not self._joining:
                del self.stack[:-self.depth]
            self.save()
        if self.after_commit and not self._joining:
            self.after_commit(txn)
        return txn

    # -- the scene file rewritten ---------------------------------------------
    def rewrote(self, path, before: bytes, after: bytes):
        """The scene file went from `before` to `after` outside an append (summaries higher up). The
        steps whose lines are still there, unchanged at the end, move along with them."""
        path = Path(path)
        if self._joining or before == after:
            return
        same, most = 0, min(len(before), len(after))
        while same < most and before[-1 - same] == after[-1 - same]:
            same += 1
        start, shift, end = len(before) - same, len(after) - len(before), len(before)
        moved = False
        for t in [self.current] * (self.current is not None) + self.stack[::-1]:
            if t.scene_file != path:
                continue
            if t.scene_after is not None:          # (it knows the whole file: the older ones are behind it)
                if before[:end] == t.scene_after:
                    t.scene_after, moved = after[:end + shift], True
                break
            if t.scene_payloads:
                if t.scene_offset < start:     # what it wrote is in the part that changed: it keeps the whole
                    if t is not self.current and before[t.scene_offset:end] == b"".join(t.scene_payloads):
                        t.scene_before, t.scene_after, moved = before[:t.scene_offset], after[:end + shift], True
                        t.scene_payloads, t.scene_offset = [], None
                    break
                end = t.scene_offset           # (the older steps end where it began)
                t.scene_offset, moved = t.scene_offset + shift, True
        if moved:
            self.save()

    def join(self, work, path, label=None, into=None):
        """Run work() and make everything it changes (the scene file `path`, sheets, its own steps)
        one step: part of `into` (the last step), else a new one called `label`."""
        path, was = Path(path), len(self.stack)
        before = path.read_bytes()
        if into is None or self.last() is not into or not into.scene_is_tail():
            into = None
        self._joining = True
        try:
            work()
        finally:
            self._joining = False
            inner, self.stack = self.stack[was:], self.stack[:was]
            txn = into or Transaction(label or "Checkpoint")
            after = path.read_bytes()
            if after != before:
                if txn.scene_after is None:
                    txn.scene_before = before[:txn.scene_offset] if txn.scene_payloads else before
                txn.scene_file, txn.scene_after = path, after
                txn.scene_payloads, txn.scene_offset = [], None
            for t in inner:
                for p, s in t.sheets.items():
                    if p in txn.sheets:
                        txn.sheets[p]["after"] = s["after"]
                    else:
                        txn.sheets[p] = dict(s)
            if into is None and not txn.empty:
                self.stack.append(txn)
            del self.stack[:-self.depth]
            self.save()
        return txn

    @contextmanager
    def within(self, label):
        """A change of its own, or part of the step being played when there is one."""
        if self.current is not None:
            yield self.current
            return
        self.begin(label)
        try:
            yield self.current
            self.commit()
        except BaseException:
            self.abort()
            raise

    def abort(self):
        """Roll back an in-progress transaction (e.g. an error mid-turn)."""
        txn, self.current = self.current, None
        if txn is not None:
            txn.finalize()
            txn.undo()

    def last(self) -> Transaction | None:
        return self.stack[-1] if self.stack else None

    def undo_last(self, append_note=None):
        if not self.stack:
            return None, []
        txn = self.stack.pop()
        notes = txn.undo(append_note)
        self.save()
        return txn, notes
