# ruleset_store.py — read, check, save and create ruleset packs on disk.
# Used by the web UI's ruleset editor. Every save keeps the previous version
# in Rulesets/<id>/history/ so nothing is ever lost.

import json
import re
import shutil
import time
from pathlib import Path

from ruleset import FREEFORM_ID, FREEFORM_RULES, PACK_FORMAT, Ruleset, freeform_pack

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
HISTORY_KEEP = 20


class StoreError(Exception):
    pass


BUILTIN_MSG = "Freeform is built in (play without a ruleset): it can't be changed or deleted. Make a new ruleset from a copy of it instead."


def _folder(rulesets_dir: Path, rid: str) -> Path:
    if not ID_RE.match(rid or ""):
        raise StoreError("Ruleset ids use lowercase letters, digits, - and _ (e.g. my-game).")
    return rulesets_dir / rid


def read_pack(rulesets_dir: Path, rid: str) -> dict:
    if rid == FREEFORM_ID:                 # built in: no folder, read-only in the editor
        data = freeform_pack()
        return {"id": rid, "data": data, "raw": json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                "rules_md": FREEFORM_RULES + "\n", "problems": [], "builtin": True}
    folder = _folder(rulesets_dir, rid)
    path = folder / "ruleset.json"
    if not path.exists():
        raise StoreError(f"No ruleset called {rid!r}.")
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        # Let the editor open broken files in raw mode so they can be fixed.
        return {"id": rid, "data": None, "raw": text, "rules_md": _read_rules(folder, {}),
                "problems": [f"ruleset.json is not valid JSON: {e}"]}
    return {"id": rid, "data": data, "raw": text, "rules_md": _read_rules(folder, data),
            "problems": check(data, folder)}


def _read_rules(folder: Path, data: dict) -> str:
    p = folder / (data.get("rules_file") or "rules.md")
    return p.read_text(encoding="utf-8") if p.exists() else ""


def check(data, folder: Path | None = None) -> list[str]:
    if not isinstance(data, dict):
        return ["The pack must be a JSON object."]
    try:
        return Ruleset(data, folder).validate()
    except Exception as e:  # malformed beyond what validate() expects
        return [f"Could not read the pack: {type(e).__name__}: {e}"]


def save_pack(rulesets_dir: Path, rid: str, data: dict, rules_md: str | None,
              force: bool = False) -> dict:
    if rid == FREEFORM_ID:
        raise StoreError(BUILTIN_MSG)
    folder = _folder(rulesets_dir, rid)
    if not isinstance(data, dict):
        raise StoreError("The pack must be a JSON object.")
    data = dict(data)
    data["id"] = rid                       # the folder name is the id
    data.setdefault("format", PACK_FORMAT)
    data.setdefault("version", 1)
    if rules_md is not None:
        data.setdefault("rules_file", "rules.md")

    problems = check(data, folder)
    if problems and not force:
        return {"saved": False, "problems": problems}

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "ruleset.json"
    if path.exists():
        hist = folder / "history"
        hist.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        n = 1
        while (hist / f"ruleset-{stamp}.json").exists():   # several saves in one second
            n += 1
            stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{n}"
        shutil.copy2(path, hist / f"ruleset-{stamp}.json")
        rules_path = folder / (data.get("rules_file") or "rules.md")
        if rules_path.exists():
            shutil.copy2(rules_path, hist / f"rules-{stamp}.md")
        olds = sorted(hist.glob("ruleset-*.json"))
        for old in olds[:-HISTORY_KEEP]:
            old.unlink(missing_ok=True)
            (hist / old.name.replace("ruleset-", "rules-").replace(".json", ".md")).unlink(missing_ok=True)

    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if rules_md is not None:
        (folder / data["rules_file"]).write_text(rules_md.rstrip() + "\n", encoding="utf-8")
    return {"saved": True, "problems": problems}


def create_pack(rulesets_dir: Path, rid: str, name: str, copy_from: str | None = None) -> dict:
    if rid == FREEFORM_ID:
        raise StoreError("\"freeform\" is the built-in way to play without a ruleset: pick another id.")
    folder = _folder(rulesets_dir, rid)
    if folder.exists():
        raise StoreError(f"A ruleset called {rid!r} already exists.")
    if copy_from:
        src = read_pack(rulesets_dir, copy_from)
        if src["data"] is None:
            raise StoreError(f"Can't copy {copy_from!r}: its JSON is broken.")
        data = json.loads(json.dumps(src["data"]))
        rules_md = src["rules_md"]
    else:
        data = {"sheet": {"fields": {}}, "actions": {}}
        rules_md = "Describe your game's rules here, in plain words. LLM players read this.\n"
    data.update({"format": PACK_FORMAT, "version": 1, "id": rid, "name": name or rid,
                 "rules_file": "rules.md"})
    folder.mkdir(parents=True)
    (folder / "ruleset.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    (folder / "rules.md").write_text(rules_md, encoding="utf-8")
    return read_pack(rulesets_dir, rid)


def delete_pack(rulesets_dir: Path, rid: str) -> None:
    """Delete a ruleset for good: its folder is erased."""
    if rid == FREEFORM_ID:
        raise StoreError(BUILTIN_MSG)
    folder = _folder(rulesets_dir, rid)
    if not (folder / "ruleset.json").exists():
        raise StoreError(f"There's no ruleset called {rid!r}.")
    shutil.rmtree(folder)
