# ai_packages.py — behaviour packages for characters that roll on their action table.
#
# A package is a note in "AI packages/" (shared by every game):
#
#   ---
#   tags:              # how much more (or less) likely actions with these tags are
#     aggressive: 3
#     melee: 2
#     defensive: 0.5
#   talk: 0.3          # just talking
#   targets: strongest # strongest | weakest | any  (Strength: the ruleset's "strength" formula)
#   focus: 3           # the preferred target is this many times likelier than the least preferred
#   opponents: 1       # targets in another group
#   allies: 0          # targets in the same group (0 = never)
#   roll_kind_first: true   # optional: roll a kind of action first, then an action of that kind
#   kinds:                  #   kinds are action tags; "other" = actions with none of these tags,
#     aggressive: 5         #   "talk" = just talking. A kind with no action available right now
#     spell: 3              #   is left out of the roll.
#     other: 1
#     talk: 1
#   ---
#   Charges in and hits whatever it can, the strongest first.
#
# Each ruleset tags its actions ("tags": ["aggressive", "melee"]) and says what Strength is
# ("strength": a value over target, e.g. target.hp * target.level).
#
# A character gets its package from its sheet (`ai: Brute`), else its group in the ruleset
# ("ai": "Brute"), else its folder (Characters/folders.json), else none.

import re
from pathlib import Path

import yaml

from sheets import split_frontmatter

BAD_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
TARGET_MODES = ("any", "strongest", "weakest")


class PackageError(Exception):
    pass


def packages_dir() -> Path:
    from config import vault_root
    return vault_root / "AI packages"


def _path(name: str, root: Path | None = None) -> Path:
    name = " ".join(str(name or "").split())
    if not name or BAD_NAME.search(name) or name.startswith("."):
        raise PackageError('A package name can\'t be empty or contain \\ / : * ? " < > |')
    return (root or packages_dir()) / f"{name}.md"


def _num(v, default):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else default


def normalize(fm: dict) -> dict:
    """The package's settings, cleaned up (unknown keys dropped, defaults filled)."""
    fm = fm if isinstance(fm, dict) else {}
    tags = fm.get("tags") if isinstance(fm.get("tags"), dict) else {}
    targets = str(fm.get("targets") or "any").lower()
    return {
        "tags": {str(k).strip().lower(): float(v) for k, v in tags.items()
                 if str(k).strip() and _num(v, None) is not None and v >= 0},
        "talk": max(0.0, float(_num(fm.get("talk"), 1))),
        "targets": targets if targets in TARGET_MODES else "any",
        "focus": max(1.0, float(_num(fm.get("focus"), 3))),
        "opponents": max(0.0, float(_num(fm.get("opponents"), 1))),
        "allies": max(0.0, float(_num(fm.get("allies"), 1))),
        "roll_kind_first": bool(fm.get("roll_kind_first")),
        "kinds": {str(k).strip().lower(): float(v) for k, v in
                  (fm.get("kinds") if isinstance(fm.get("kinds"), dict) else {}).items()
                  if str(k).strip() and _num(v, None) is not None and v >= 0},
    }


def list_packages(root: Path | None = None) -> list[dict]:
    d = root or packages_dir()
    out = []
    if d.exists():
        for p in sorted(d.glob("*.md"), key=lambda p: p.stem.lower()):
            try:
                fm, body = split_frontmatter(p.read_text(encoding="utf-8"))
            except OSError:
                continue
            out.append({"name": p.stem, **normalize(fm), "description": body.strip()})
    return out


def load(name: str, root: Path | None = None) -> dict | None:
    """The package called `name` (any case), or None."""
    low = str(name or "").strip().lower()
    return next((p for p in list_packages(root) if p["name"].lower() == low), None)


def save(name: str, data: dict, description: str = "", old_name: str | None = None,
         root: Path | None = None) -> str:
    path = _path(name, root)
    if old_name and old_name != name:
        old = _path(old_name, root)
        if path.exists() and path.resolve() != old.resolve():
            raise PackageError(f"There's already a package called {path.stem}.")
    pkg = normalize(data)
    fm = {"tags": pkg["tags"], "talk": pkg["talk"], "targets": pkg["targets"], "focus": pkg["focus"],
          "opponents": pkg["opponents"], "allies": pkg["allies"]}
    fm = {k: (int(v) if isinstance(v, float) and v.is_integer() else v) for k, v in fm.items()}
    fm["tags"] = {k: (int(v) if v.is_integer() else v) for k, v in pkg["tags"].items()}
    if pkg["roll_kind_first"] or pkg["kinds"]:
        fm["roll_kind_first"] = pkg["roll_kind_first"]
        fm["kinds"] = {k: (int(v) if v.is_integer() else v) for k, v in pkg["kinds"].items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    head = yaml.safe_dump(fm, sort_keys=False, default_flow_style=False, allow_unicode=True).strip()
    path.write_text(f"---\n{head}\n---\n{(description or '').strip()}\n", encoding="utf-8")
    if old_name and old_name != name:
        old = _path(old_name, root)
        if old.exists() and old.resolve() != path.resolve():
            old.unlink()
    return path.stem


def delete(name: str, root: Path | None = None):
    p = _path(name, root)
    if not p.exists():
        raise PackageError(f"There's no package called {name}.")
    p.unlink()


# ----------------------------------------------------------------------
# Who has which package
# ----------------------------------------------------------------------
def package_of(gm, name) -> tuple[dict | None, str]:
    """(package or None, where it comes from) for a character at the table."""
    sheet = gm.sheet_for(name)
    if sheet is None:
        return None, ""
    return assigned(gm.ruleset, gm.agent.characters_dir.parent, sheet.path, sheet.frontmatter,
                    gm.state_for(name))


def assigned_name(ruleset, characters_root, path, fm, state, own=True) -> tuple[str | None, str]:
    """(package name or None, where from): the sheet's own `ai:`, its group, its folder."""
    from action_table import folder_settings
    from character_store import folder_of
    if own and isinstance(fm.get("ai"), str) and fm["ai"].strip():
        return fm["ai"].strip(), "this character"
    folder = folder_of(characters_root, path, fm)
    if ruleset.categories:
        kind = ruleset.category_of(state) if isinstance(state, dict) and state.get("category") \
            else ruleset.starting_kind(folder)
        entry = ruleset.categories.get(kind) or {}
        if isinstance(entry.get("ai"), str) and entry["ai"].strip():
            return entry["ai"].strip(), f"group {ruleset.category_name(kind)}"
    f = folder_settings(characters_root).get(folder) or {}
    if isinstance(f.get("ai"), str) and f["ai"].strip():
        return f["ai"].strip(), f"folder {folder}"
    return None, ""


def assigned(ruleset, characters_root, path, fm, state) -> tuple[dict | None, str]:
    name, where = assigned_name(ruleset, characters_root, path, fm, state)
    if not name:
        return None, ""
    pkg = load(name)
    if pkg is None:
        return {"name": name, "missing": True, **normalize({})}, where
    return pkg, where


# ----------------------------------------------------------------------
# Applying a package to the action table
# ----------------------------------------------------------------------
def strength_of(gm, speaker, who):
    """The ruleset's Strength of `who` (None: no formula, or it can't be worked out)."""
    from rules_engine import value_of
    spec = gm.ruleset.data.get("strength")
    if spec is None:
        return None
    action = next(iter(gm.ruleset.actions.values()), None)
    if action is None:
        return None
    st = gm.state_for(who) if who in gm.agent.character_names else None
    v = value_of(gm.ruleset, action, spec, speaker, gm.state_for(speaker), who, st)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def relation(gm, speaker, who) -> str | None:
    """'ally' (same group, or oneself), 'opponent' (another group), or None (no groups / not a character)."""
    from action_table import relation as rel
    return {"friend": "ally", "foe": "opponent"}.get(rel(gm, speaker, who))


def apply(gm, speaker, pkg, rows) -> list[str]:
    """Multiply the tables by the package (in place): tags and talking on the action rows,
    opponents / allies and strongest / weakest on each action's targets. Rows and targets
    get a "why" list. Returns notes (no Strength formula…)."""
    notes = []
    rs = gm.ruleset
    if pkg.get("missing"):
        return [f"package {pkg['name']} not found in AI packages/ (used as no package)"]
    if pkg["targets"] != "any" and rs.data.get("strength") is None:
        notes.append(f"{pkg['name']} prefers the {pkg['targets']} target, but {rs.name} has no "
                     "Strength formula (Edit rules → an action → Weight)")
    strengths = {}
    for r in rows:
        if r["action"] == "none":
            if pkg["talk"] != 1:
                r["weight"] *= pkg["talk"]
                r["why"].append(f"×{pkg['talk']:g} talk")
            continue
        a = rs.actions.get(r["action"])
        tags = r.get("tags") or ([str(t).lower() for t in (a.raw.get("tags") or [])] if a else [])
        for tag in tags:
            m = pkg["tags"].get(tag)
            if m is not None and m != 1:
                r["weight"] *= m
                r["why"].append(f"×{m:g} {tag}")
        # the target table
        for t in r["targets"]:
            if not t["target"]:
                continue
            rel = relation(gm, speaker, t["target"])
            m = pkg["opponents"] if rel == "opponent" else pkg["allies"] if rel == "ally" else 1
            if m != 1:
                t["weight"] *= m
                t["why"].append(f"×{m:g} {'opponent' if rel == 'opponent' else 'ally'}")
        if pkg["targets"] != "any" and pkg["focus"] != 1 and rs.data.get("strength") is not None:
            live = [t for t in r["targets"] if t["target"] and t["weight"] > 0]
            for t in live:
                if t["target"] not in strengths:
                    strengths[t["target"]] = strength_of(gm, speaker, t["target"])
            known = [t for t in live if strengths.get(t["target"]) is not None]
            vals = [strengths[t["target"]] for t in known]
            if len(set(vals)) > 1:
                lo, hi = min(vals), max(vals)
                for t in known:            # the preferred target ×focus, the other end ×1
                    x = (strengths[t["target"]] - lo) / (hi - lo)
                    if pkg["targets"] == "weakest":
                        x = 1 - x
                    m = round(1 + (pkg["focus"] - 1) * x, 2)
                    if m != 1:
                        t["weight"] *= m
                        t["why"].append(f"×{m:g} {pkg['targets']}")
    return notes


def ruleset_tags(ruleset) -> list[str]:
    tags = set()
    for a in ruleset.actions.values():
        for t in a.raw.get("tags") or []:
            tags.add(str(t).lower())
    return sorted(tags)


def users(gm, name) -> list[str]:
    """Characters at the table using the package `name`."""
    out = []
    for n in gm.agent.character_names:
        pkg, _ = package_of(gm, n)
        if pkg and pkg["name"].lower() == str(name).lower():
            out.append(n)
    return out
