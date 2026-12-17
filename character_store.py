# character_store.py — list, read, save, create and move character sheets.
# Used by the web UI's character editor. The game itself keeps using sheets.py.
#
# "table" = Characters/Active (playing)
# "shelf" = a folder in Characters (not playing): Characters/Characters, Characters/Mobs,
#           Characters/NPCs, or any folder you add. The folder is the sheet's type, the same
#           in every game; a sheet at the table keeps its folder in its frontmatter (`type:`).
#           Each ruleset can tie one of its groups to a folder ("in Risus, Mobs are Goons").

import hashlib
import re
from pathlib import Path

import yaml

import rolltables as rt
from sheets import (get_path, import_state_from_body, join_frontmatter, set_path, split_frontmatter,
                    validate_state)

BAD_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


class CharError(Exception):
    pass


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


BUILTIN_FOLDERS = ("Characters", "Mobs", "NPCs")
DEFAULT_FOLDER = "Characters"
TABLE_DIR = "Active"


def folders(characters_root: Path) -> list[str]:
    """The shelf folders: the three built-in ones first, then the ones you added (A→Z)."""
    extra = []
    if characters_root.exists():
        extra = sorted((d.name for d in characters_root.iterdir()
                        if d.is_dir() and d.name.lower() != TABLE_DIR.lower()
                        and not d.name.startswith((".", "_"))
                        and d.name.lower() not in {b.lower() for b in BUILTIN_FOLDERS}),
                       key=str.lower)
    return list(BUILTIN_FOLDERS) + extra


def match_folder(characters_root: Path, folder) -> str | None:
    """The existing folder called `folder` (any case), or None."""
    low = str(folder or "").strip().lower()
    return next((f for f in folders(characters_root) if f.lower() == low), None)


def check_folder_name(name: str) -> str:
    name = " ".join(str(name or "").split())
    if not name or BAD_NAME.search(name) or name.startswith((".", "_")) or name.lower() == TABLE_DIR.lower():
        raise CharError('A folder name can\'t be empty, "Active", or contain \\ / : * ? " < > |')
    return name


def add_folder(characters_root: Path, name: str) -> str:
    name = check_folder_name(name)
    if match_folder(characters_root, name):
        raise CharError(f"There's already a {name} folder.")
    (characters_root / name).mkdir(parents=True)
    return name


def remove_folder(characters_root: Path, name: str) -> str:
    folder = match_folder(characters_root, name)
    if not folder:
        raise CharError(f"There's no {name} folder.")
    if folder in BUILTIN_FOLDERS:
        raise CharError(f"{folder} is one of the three built-in folders.")
    d = characters_root / folder
    if any(d.iterdir()):
        raise CharError(f"Move the sheets out of {folder} first.")
    d.rmdir()
    return folder


def ensure_folders(characters_root: Path) -> list[str]:
    """Make the built-in folders; move sheets lying loose in Characters into Characters/Characters
    (with files of the same name next to them, e.g. Name.json). Returns the names moved."""
    for f in BUILTIN_FOLDERS:
        (characters_root / f).mkdir(parents=True, exist_ok=True)
    moved = []
    dest = characters_root / DEFAULT_FOLDER
    for p in sorted(characters_root.glob("*.md")):
        if _anywhere(characters_root, p.stem, skip=p):
            continue                       # a sheet of that name already exists elsewhere: leave it
        for q in characters_root.glob(f"{glob_escape(p.stem)}.*"):
            if q.is_file() and not (dest / q.name).exists():
                q.rename(dest / q.name)
        moved.append(p.stem)
    return moved


def glob_escape(s: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", s)


def _check_name(name: str) -> str:
    name = (name or "").strip()
    if not name or BAD_NAME.search(name) or name.startswith("."):
        raise CharError('A name can\'t be empty or contain \\ / : * ? " < > |')
    return name


def _shelf_paths(characters_root: Path):
    for f in folders(characters_root):
        d = characters_root / f
        if d.exists():
            for p in d.glob("*.md"):
                yield f, p
    for p in characters_root.glob("*.md"):            # not sorted into a folder yet
        yield DEFAULT_FOLDER, p


def _anywhere(characters_root: Path, name: str, skip=None) -> Path | None:
    """The sheet called `name` (any case) at the table or on the shelf, or None."""
    low = name.lower()
    t = characters_root / TABLE_DIR
    cands = list(t.glob("*.md")) if t.exists() else []
    cands += [p for _, p in _shelf_paths(characters_root)]
    return next((p for p in cands if p.stem.lower() == low and p != skip), None)


def _dir(characters_root: Path, loc: str, folder: str | None = None) -> Path:
    if loc == "table":
        return characters_root / TABLE_DIR
    if loc == "shelf":
        return characters_root / (match_folder(characters_root, folder) or check_folder_name(folder)
                                  if folder else DEFAULT_FOLDER)
    raise CharError(f"Unknown place {loc!r}.")


def _path(characters_root: Path, name: str, loc: str, folder: str | None = None) -> Path:
    """Where the sheet is (or would go). On the shelf without a folder: wherever it already is."""
    name = _check_name(name)
    if loc == "shelf" and not folder:
        for _, p in _shelf_paths(characters_root):
            if p.stem == name:
                return p
    return _dir(characters_root, loc, folder) / f"{name}.md"


def folder_of(characters_root: Path, path: Path, fm: dict | None = None) -> str:
    """A sheet's folder (type): the shelf folder it's in, or the one it came from (`type:`)."""
    if path.parent == characters_root / TABLE_DIR:
        if fm is None:
            try:
                fm, _ = split_frontmatter(path.read_text(encoding="utf-8"))
            except OSError:
                fm = {}
        return match_folder(characters_root, fm.get("type")) or (
            str(fm["type"]) if isinstance(fm.get("type"), str) and fm["type"].strip() else DEFAULT_FOLDER)
    if path.parent.parent == characters_root:
        return path.parent.name
    return DEFAULT_FOLDER


def list_characters(characters_root: Path) -> list[dict]:
    out = []
    t = characters_root / TABLE_DIR
    if t.exists():
        for p in sorted(t.glob("*.md"), key=lambda p: p.stem.lower()):
            out.append({"name": p.stem, "loc": "table", "folder": folder_of(characters_root, p)})
    for f, p in sorted(_shelf_paths(characters_root), key=lambda fp: fp[1].stem.lower()):
        out.append({"name": p.stem, "loc": "shelf", "folder": f})
    return out


def read_character(characters_root: Path, name: str, loc: str, ruleset) -> dict:
    path = _path(characters_root, name, loc)
    if not path.exists():
        raise CharError(f"{name} isn't there any more.")
    text = path.read_text(encoding="utf-8")
    fm, body = split_frontmatter(text)
    state = fm.get(ruleset.id) if isinstance(fm.get(ruleset.id), dict) else None
    imported = None
    if state is None and ruleset.sheet_fields:
        imported = ruleset.default_state()
        imported.update(import_state_from_body(body, ruleset))
    return {
        "name": name, "loc": loc, "hash": text_hash(text),
        "body": body,
        "state": state,
        "state_preview": imported,          # what would be filled in if none yet
        "frontmatter_yaml": yaml.safe_dump(fm, sort_keys=False, allow_unicode=True,
                                           default_flow_style=None, width=100) if fm else "",
        "other_rulesets": [k for k, v in fm.items() if k != ruleset.id and isinstance(v, dict)],
        "appearance": fm.get("appearance") if isinstance(fm.get("appearance"), str) else "",
        "copy_of": fm.get("copy_of") if isinstance(fm.get("copy_of"), str) else None,
        "fill_on_ask": bool(fm.get("fill_on_ask")),
        "spawn": fm.get("spawn") if isinstance(fm.get("spawn"), str) else "",
        "folder": folder_of(characters_root, path, fm),
        "reasoning": fm.get("reasoning") if isinstance(fm.get("reasoning"), bool) else None,
        "inherited_reasoning": list(__import__("action_table").inherited_reasoning(
            ruleset, characters_root, path, fm, fm.get(ruleset.id))),
        "ai": fm.get("ai") if isinstance(fm.get("ai"), str) else None,
        "inherited_ai": list(__import__("ai_packages").assigned_name(
            ruleset, characters_root, path, fm, fm.get(ruleset.id), own=False)),
    }


def preview_import(body: str, ruleset) -> dict:
    st = ruleset.default_state()
    st.update(import_state_from_body(body or "", ruleset))
    return st


def save_character(characters_root: Path, name: str, loc: str, ruleset, *, expected_hash: str,
                   body: str, state: dict | None = None, frontmatter_yaml: str | None = None,
                   appearance: str | None = None, spawn: str | None = None,
                   reasoning=..., ai=..., force: bool = False, before_write=None) -> dict:
    """
    Save body + either the ruleset state (form mode) or the whole frontmatter (raw mode).
    Refuses if the file changed since it was read, unless force=True.
    `before_write(path)` is called right before writing (used to snapshot for undo).
    """
    path = _path(characters_root, name, loc)
    if not path.exists():
        raise CharError(f"{name} isn't there any more.")
    current = path.read_text(encoding="utf-8")
    if text_hash(current) != expected_hash and not force:
        return {"saved": False, "conflict": True,
                "message": f"{name}'s sheet changed since you opened it (a roll during play, "
                           "or an edit in Obsidian)."}

    fm, _old_body = split_frontmatter(current)
    warnings = []
    if frontmatter_yaml is not None:
        try:
            new_fm = yaml.safe_load(frontmatter_yaml) if frontmatter_yaml.strip() else {}
        except yaml.YAMLError as e:
            return {"saved": False, "problems": [f"Frontmatter isn't valid YAML: {e}"]}
        if not isinstance(new_fm, dict):
            return {"saved": False, "problems": ["Frontmatter must be a set of key: value lines."]}
        fm = new_fm
    elif state is not None:
        if not isinstance(state, dict):
            return {"saved": False, "problems": ["Stats must be an object."]}
        state.setdefault("conditions", [])
        import items as itm
        no = itm.refused(ruleset, name, state)
        if no:
            return {"saved": False, "problems": no}
        fm[ruleset.id] = state
    if frontmatter_yaml is None and appearance is not None:
        if appearance.strip():
            fm["appearance"] = appearance.strip()
        else:
            fm.pop("appearance", None)
    if frontmatter_yaml is None and reasoning is not ...:
        if isinstance(reasoning, bool):
            fm["reasoning"] = reasoning          # this character, whatever its group / folder says
        else:
            fm.pop("reasoning", None)
    if frontmatter_yaml is None and ai is not ...:
        if isinstance(ai, str) and ai.strip():
            fm["ai"] = ai.strip()                # this character's AI package
        else:
            fm.pop("ai", None)
    if frontmatter_yaml is None and spawn is not None:
        problems = check_spawn_rules(spawn, fm.get(ruleset.id), ruleset)
        if problems:
            return {"saved": False, "problems": problems}
        text = "\n".join(l.rstrip() for l in spawn.strip().splitlines())
        if text:
            fm["spawn"] = text + "\n"          # plain text (a "|" block), so it isn't taken for stats
        else:
            fm.pop("spawn", None)
    if isinstance(fm.get(ruleset.id), dict):
        warnings = validate_state(fm[ruleset.id], ruleset)

    new_text = join_frontmatter(fm, body if body is not None else _old_body)
    if not new_text.endswith("\n"):
        new_text += "\n"
    if new_text == current:
        return {"saved": True, "unchanged": True, "hash": text_hash(current), "problems": warnings}
    if before_write:
        before_write(path)
    path.write_text(new_text, encoding="utf-8")
    return {"saved": True, "hash": text_hash(new_text), "problems": warnings}


def create_character(characters_root: Path, name: str, folder: str | None = None,
                     loc: str = "table") -> Path:
    """A new sheet: at the table (remembering its folder) or on the shelf in `folder`."""
    name = _check_name(name)
    if _anywhere(characters_root, name):
        raise CharError(f"There's already a character called {name}.")
    folder = match_folder(characters_root, folder) or DEFAULT_FOLDER
    path = _path(characters_root, name, loc, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"## Description\n{name} is…\n"
    if loc == "table":
        text = join_frontmatter({"type": folder}, text)
    path.write_text(text, encoding="utf-8")
    return path


def move_character(characters_root: Path, name: str, src: str, dst: str) -> Path:
    """Table ↔ shelf. Going to the table, the sheet notes its folder (`type:`); coming back,
    it goes into that folder."""
    a = _path(characters_root, name, src)
    if src == dst:
        return a
    if not a.exists():
        raise CharError(f"{name} isn't there any more.")
    text = a.read_text(encoding="utf-8")
    fm, body = split_frontmatter(text)
    folder = folder_of(characters_root, a, fm)
    if dst == "table":
        b = _path(characters_root, name, "table")
        if fm.get("type") != folder:
            fm["type"] = folder
            text = join_frontmatter(fm, body)
    else:
        if not match_folder(characters_root, folder):
            folder = add_folder(characters_root, folder) if _ok_folder(folder) else DEFAULT_FOLDER
        b = _path(characters_root, name, "shelf", folder)
    if b.exists():
        raise CharError(f"There's already a {name} in Characters/{b.parent.name}.")
    b.parent.mkdir(parents=True, exist_ok=True)
    b.write_text(text, encoding="utf-8")
    a.unlink()
    return b


def _ok_folder(name) -> bool:
    try:
        check_folder_name(name)
        return True
    except CharError:
        return False


def change_folder(characters_root: Path, name: str, loc: str, folder: str, ruleset,
                  before_write=None) -> dict:
    """Promote / demote: the sheet's folder becomes `folder` (a shelf sheet moves there).
    In the current ruleset it joins the group tied to that folder (else the first group) and
    gets that group's default stats it doesn't have yet; other rulesets pick their group again
    the next time they load it. A copy becomes a sheet of its own."""
    path = _path(characters_root, name, loc)
    if not path.exists():
        raise CharError(f"{name} isn't there any more.")
    target = match_folder(characters_root, folder)
    if not target:
        raise CharError(f"There's no {folder} folder.")
    text = path.read_text(encoding="utf-8")
    fm, body = split_frontmatter(text)
    old = folder_of(characters_root, path, fm)
    was_copy = fm.pop("copy_of", None)
    fm["type"] = target
    kind, added = None, []
    for rid, st in list(fm.items()):
        if rid != ruleset.id and isinstance(st, dict) and "category" in st:
            st.pop("category")             # that ruleset puts it in the group of its new folder
    state = fm.get(ruleset.id) if isinstance(fm.get(ruleset.id), dict) else None
    if ruleset.sheet_fields and state is not None:
        if ruleset.categories:
            kind = ruleset.starting_kind(target)
            state["category"] = kind
        for k, v in ruleset.default_state(kind).items():
            if k not in state:
                state[k] = v
                added.append(k)
    new_text = join_frontmatter(fm, body)
    if not new_text.endswith("\n"):
        new_text += "\n"
    dest = path if loc == "table" else _path(characters_root, name, "shelf", target)
    if dest != path and dest.exists():
        raise CharError(f"There's already a {name} in Characters/{target}.")
    if before_write:
        before_write(path)
        if dest != path:
            before_write(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(new_text, encoding="utf-8")
    if dest != path:
        path.unlink()
    return {"name": name, "loc": loc, "folder": target, "from": old, "kind": kind,
            "added": added, "was_copy": bool(was_copy)}


def check_spawn_rules(text: str, state, ruleset) -> list[str]:
    """Problems with a sheet's spawn rules (bad lines, unknown tables), found by a test roll."""
    try:
        rules = rt.parse_rules(text)
        for _ in range(3):
            rt.roll_copy(rules, state if isinstance(state, dict) else {}, ruleset.sheet_fields)
    except rt.RollError as e:
        return [f"Spawn rolls: {e}"]
    return []


def spawn_rules_of(characters_root: Path, name: str, loc: str) -> tuple[str, str, dict]:
    """(base name, spawn rules text, frontmatter of the sheet spawned from). A copy rolls with its base's rules."""
    src = _path(characters_root, name, loc)
    if not src.exists():
        raise CharError(f"{name} isn't there any more.")
    fm, _ = split_frontmatter(src.read_text(encoding="utf-8"))
    base = fm.get("copy_of") if isinstance(fm.get("copy_of"), str) else name
    rules = fm.get("spawn") if isinstance(fm.get("spawn"), str) else ""
    if not rules and base != name:
        for bloc in ("shelf", "table"):
            try:
                bp = _path(characters_root, base, bloc)
            except CharError:
                break
            if bp.exists():
                bfm, _ = split_frontmatter(bp.read_text(encoding="utf-8"))
                rules = bfm.get("spawn") if isinstance(bfm.get("spawn"), str) else ""
                break
    return base, rules, fm


def roll_spawn(characters_root: Path, name: str, loc: str, count: int, ruleset, taken=(),
               only: str | None = None, current: dict | None = None) -> list[dict]:
    """Roll `count` copies with the base sheet's spawn rules (nothing to roll: []).
    With `only` and `current`: roll just that rule again for one previewed copy."""
    base, rules_text, fm = spawn_rules_of(characters_root, name, loc)
    rules = rt.parse_rules(rules_text)
    if not rules:
        return []
    state = fm.get(ruleset.id) if isinstance(fm.get(ruleset.id), dict) else {}
    used = {c["name"].lower() for c in list_characters(characters_root)} | {t.lower() for t in taken}
    if only and isinstance(current, dict):
        before = dict(current.get("items") or []).get(only)
        for _try in range(12):             # something new (when the roll can give anything else)
            part = rt.roll_copy(rules, state, ruleset.sheet_fields, only=only)
            shown = dict(part["items"]).get(only)
            if only == "name" and (_clean_name(part["name"]) or "").lower() in used:
                continue
            if shown != before:
                break
        r = rt.merge(current, part)
        if only == "name":
            r["name"] = _free_name(_clean_name(r["name"]), base, used)
            r["items"] = [[k, r["name"] if k == "name" else t] for k, t in r["items"]]
        r["summary"] = rt.summary(r)
        return [r]
    out = []
    for _ in range(max(1, min(int(count or 1), 20))):
        for _try in range(12):             # a name already in use: roll again before numbering it
            r = rt.roll_copy(rules, state, ruleset.sheet_fields)
            if not r["name"] or (_clean_name(r["name"]) or "").lower() not in used:
                break
        r["name"] = _free_name(_clean_name(r["name"]) if r["name"] else None, base, used)
        r["items"] = [[k, r["name"] if k == "name" else t] for k, t in r["items"]]
        used.add(r["name"].lower())
        r["summary"] = rt.summary(r)
        out.append(r)
    return out


def _clean_name(name):
    return " ".join(BAD_NAME.sub("", str(name or "")).split()).lstrip(".")[:60] or None


def _free_name(name, base, used):
    """A rolled name, or 'Base N', not used by anyone yet ('Snag 2' when Snag exists)."""
    if name:
        cand, n = name, 2
        while cand.lower() in used:
            cand, n = f"{name} {n}", n + 1
        return cand
    rx = re.compile(rf"^{re.escape(base.lower())} (\d+)$")
    n = max([int(m.group(1)) for u in used if (m := rx.match(u))], default=0) + 1
    return f"{base} {n}"


def spawn_copies(characters_root: Path, name: str, loc: str, count: int, before_write=None,
                 rolled: list | None = None, ruleset_id: str | None = None) -> list[str]:
    """Copies of a character at the table. Without `rolled`: numbered (Goblin 1, Goblin 2…),
    identical. With `rolled` (from roll_spawn, maybe re-rolled in the preview): one copy per
    entry, named and changed as rolled. Each copy remembers its base in `copy_of`."""
    src = _path(characters_root, name, loc)
    if not src.exists():
        raise CharError(f"{name} isn't there any more.")
    fm, body = split_frontmatter(src.read_text(encoding="utf-8"))
    base = fm.get("copy_of") if isinstance(fm.get("copy_of"), str) else name
    folder = folder_of(characters_root, src, fm)
    fm = dict(fm)
    fm["copy_of"] = base
    fm["type"] = folder
    fm.pop("spawn", None)                  # the rules stay on the base sheet
    fm.pop("memory", None)                 # a copy starts with no memories
    used = {c["name"].lower() for c in list_characters(characters_root)}
    if not rolled:
        rolled = [{"name": None} for _ in range(max(1, min(int(count or 1), 20)))]
    made = []
    for r in rolled[:20]:
        new = _free_name(_clean_name(r.get("name")), base, used)
        used.add(new.lower())
        cfm = yaml.safe_load(yaml.safe_dump(fm, allow_unicode=True))      # deep copy
        cbody = body
        if ruleset_id:
            state = cfm.get(ruleset_id) if isinstance(cfm.get(ruleset_id), dict) else {}
            for path, value in r.get("sets") or []:
                set_path(state, str(path), value)
            for path, values in r.get("adds") or []:
                try:
                    cur = get_path(state, str(path))
                except KeyError:
                    cur = None
                if not isinstance(cur, list):
                    cur = []
                    set_path(state, str(path), cur)
                    cur = get_path(state, str(path))
                for v in values if isinstance(values, list) else [values]:
                    if v not in cur:
                        cur.append(v)
            if state:
                cfm[ruleset_id] = state
        if r.get("appearance"):
            cfm["appearance"] = str(r["appearance"])
        if r.get("description"):
            cbody = cbody.rstrip("\n") + f"\n\n{r['description']}\n"
        text = join_frontmatter(cfm, cbody)
        if not text.endswith("\n"):
            text += "\n"
        path = _path(characters_root, new, "table")
        if before_write:
            before_write(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        made.append(new)
    return made


def remove_copy(characters_root: Path, name: str, before_write=None) -> None:
    """Delete a spawned copy (only copies: originals are moved off the table instead)."""
    path = _path(characters_root, name, "table")
    if not path.exists():
        raise CharError(f"{name} isn't there any more.")
    fm, _ = split_frontmatter(path.read_text(encoding="utf-8"))
    if not fm.get("copy_of"):
        raise CharError(f"{name} isn't a spawned copy. Move them off the table instead.")
    if before_write:
        before_write(path)
    path.unlink()
