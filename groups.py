# groups.py — groups of characters at the table (Party, Mobs, …).
#
# A group IS one of the active ruleset's kinds ("categories" in ruleset.json):
#   "categories": {"party": {"name": "Party"}, "mobs": {"name": "Mobs", "memory": false}}
# so everything kinds already do keeps working: a stat or action can be limited to
# some groups (Edit rules → Sheet → "Used by"), LLM players are only offered their
# group's actions, new sheets get their group's fields.
#
# Group options (on the kind):
#   memory: false   members keep no memories (memory.py skips them)
#
# The group command "/g <group>" makes one call play the present members of that group.

import re

from rich.console import Console
from rich.markup import escape

console = Console()

PARTY_ID, PARTY_NAME = "party", "Party"


class GroupError(ValueError):
    pass


# ----------------------------------------------------------------------
# Pure helpers on ruleset pack data (the dict saved as ruleset.json)
# ----------------------------------------------------------------------
def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    return s[:30] or "group"


def categories(data: dict) -> dict:
    cats = data.get("categories")
    return cats if isinstance(cats, dict) else {}


def find_group(cats: dict, text: str):
    """A group id from an id or a shown name (case-insensitive; a unique prefix works)."""
    low = (text or "").strip().lower()
    if not low:
        return None
    for gid, g in cats.items():
        if low in (gid.lower(), str((g or {}).get("name") or "").lower()):
            return gid
    hits = [gid for gid, g in cats.items()
            if gid.lower().startswith(low) or str((g or {}).get("name") or "").lower().startswith(low)]
    return hits[0] if len(hits) == 1 else None


def references(data: dict, gid: str) -> list[str]:
    """Where a group is used in the ruleset (stats, actions, start-of-turn rolls)."""
    out = []
    stats = dict((data.get("sheet") or {}).get("fields") or {})
    for e in (data.get("entities") or {}).values() if isinstance(data.get("entities"), dict) else []:
        stats.update((e or {}).get("stats") or {}) if isinstance(e, dict) and isinstance(e.get("stats"), dict) else None
    for fid, f in stats.items():
        if isinstance(f, dict) and gid in (f.get("categories") or []):
            out.append(f"stat {fid}")
    for aid, a in (data.get("actions") or {}).items():
        if isinstance(a, dict) and gid in (a.get("categories") or []):
            out.append(f"action {aid}")
    for hook in data.get("turn_start") or []:
        if isinstance(hook, dict) and (gid in (hook.get("kinds") or []) or hook.get("against") == gid):
            out.append("a start-of-turn roll")
    return out


def add_group(data: dict, name: str) -> str:
    """Add a group. The first group ever added to a ruleset comes with 'Party' in front of it,
    so the characters already at the table (who have no group yet) stay in the Party."""
    name = " ".join((name or "").split())
    if not name:
        raise GroupError("Name the group.")
    cats = dict(categories(data))
    if any(str((g or {}).get("name") or gid).lower() == name.lower() for gid, g in cats.items()):
        raise GroupError(f"There is already a group called {name}.")
    if not cats and name.lower() != PARTY_NAME.lower():
        cats[PARTY_ID] = {"name": PARTY_NAME}
    gid = _slug(name)
    n = 2
    while gid in cats:
        gid = f"{_slug(name)}_{n}"
        n += 1
    cats[gid] = {"name": name}
    data["categories"] = cats
    return gid


def rename_group(data: dict, gid: str, name: str):
    name = " ".join((name or "").split())
    cats = categories(data)
    if gid not in cats:
        raise GroupError("That group doesn't exist any more.")
    if not name:
        raise GroupError("Name the group.")
    cats[gid] = {**(cats[gid] or {}), "name": name}


def set_option(data: dict, gid: str, key: str, value):
    cats = categories(data)
    if gid not in cats:
        raise GroupError("That group doesn't exist any more.")
    if key == "folder":
        # which character folder this group is in this ruleset ("in Risus, Mobs are Goons"):
        # sheets from that folder start in it. One folder per group, one group per folder.
        folder = " ".join(str(value or "").split())
        for other, e in cats.items():
            if other != gid and isinstance(e, dict) and str(e.get("folder") or "").lower() == folder.lower() and folder:
                cats[other] = {k: v for k, v in e.items() if k != "folder"}
        entry = dict(cats[gid] or {})
        if folder:
            entry["folder"] = folder
        else:
            entry.pop("folder", None)
        cats[gid] = entry
        return
    if key == "ai":                        # an AI package name, or None = as the folder says
        entry = dict(cats[gid] or {})
        if value:
            entry["ai"] = str(value)
        else:
            entry.pop("ai", None)
        cats[gid] = entry
        return
    if key == "player":                    # who makes its choices: "you", "ai", None = whoever plays the turn
        entry = dict(cats[gid] or {})
        if value in ("you", "ai"):
            entry["player"] = value
        else:
            entry.pop("player", None)
        cats[gid] = entry
        return
    if key == "reasoning":                 # True / False, or None = as the folder says
        entry = dict(cats[gid] or {})
        if value is None:
            entry.pop("reasoning", None)
        else:
            entry["reasoning"] = bool(value)
        cats[gid] = entry
        return
    if key != "memory":
        raise GroupError(f"Unknown group option {key!r}.")
    entry = dict(cats[gid] or {})
    if value:
        entry.pop("memory", None)          # keeping memories is the default
    else:
        entry["memory"] = False
    cats[gid] = entry


def remove_group(data: dict, gid: str, members: list[str]):
    cats = categories(data)
    if gid not in cats:
        raise GroupError("That group doesn't exist any more.")
    if list(cats)[0] == gid and len(cats) > 1:
        raise GroupError("The first group is where new characters go: remove the others first, "
                         "or reorder the kinds in Edit rules → Sheet.")
    if members:
        raise GroupError(f"Move {', '.join(members)} to another group first.")
    used = references(data, gid)
    if used:
        raise GroupError(f"Still used by {', '.join(used)} (Edit rules → Sheet / actions).")
    del cats[gid]
    if not cats:
        data.pop("categories", None)


def keeps_memories(ruleset, state) -> bool:
    """False when the character's group says members keep no memories."""
    if not ruleset.categories:
        return True
    entry = ruleset.categories.get(ruleset.category_of(state)) or {}
    return entry.get("memory", True) is not False


# ----------------------------------------------------------------------
# Mixin for GMInterface
# ----------------------------------------------------------------------
class GroupsMixin:
    group_targets = ()           # group ids the group call includes; empty = everyone present

    def group_of(self, name):
        sheet = self.sheet_for(name)
        state = sheet.state(self.ruleset.id) if sheet else None
        return self.ruleset.category_of(state)

    def group_name(self, gid) -> str:
        return self.ruleset.category_name(gid) if gid else ""

    def group_members(self, gid, present_only=True) -> list[str]:
        names = self.present_names() if present_only else list(self.agent.character_names)
        return [n for n in names if n in self.agent.character_names and self.group_of(n) == gid]

    def group_speakers(self) -> list[str]:
        """Who the group call plays: present members of the chosen groups (none chosen: everyone present)."""
        here = [n for n in self.present_names() if n in self.agent.character_names]
        targets = [g for g in self.group_targets if g in self.ruleset.categories]
        if targets:
            return [n for n in here if self.group_of(n) in targets]
        return here

    def cmd_group_target(self, arg: str):
        """/g: group mode with everyone present. /g mobs  or  /g party, mobs: only those groups."""
        arg = (arg or "").strip()
        if not arg:
            self.group_targets = ()
            self.set_submode("group")
            return
        wanted, unknown = [], []
        for part in re.split(r"[,+]", arg):
            if not part.strip():
                continue
            gid = find_group(self.ruleset.categories, part)
            (wanted if gid else unknown).append(gid or part.strip())
        if unknown or not wanted:
            names = ", ".join(self.group_name(g) for g in self.ruleset.categories) or "none yet"
            console.print(f"[red]No group called {escape(', '.join(unknown) or arg)} in {escape(self.ruleset.name)} "
                          f"(groups: {escape(names)}).[/red]")
            return
        wanted = list(dict.fromkeys(wanted))
        if set(wanted) == set(self.ruleset.categories):
            wanted = []                      # every group = everyone
        self.group_targets = tuple(wanted)
        self.set_submode("group")
        here = self.group_speakers()
        label = " + ".join(self.group_name(g) for g in wanted) or "everyone"
        console.print(f"[cyan]Group mode: {escape(label)} "
                      f"({escape(', '.join(here)) if here else 'nobody of those groups is here'})[/cyan]")
