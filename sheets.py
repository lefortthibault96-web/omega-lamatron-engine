# sheets.py — character state stored in the sheet's YAML frontmatter.
#
# The ruleset's state lives under a key named after the ruleset id, so one
# sheet can carry stats for several systems:
#
#   ---
#   risus:
#     cliches:
#       Barbarian: {level: 4, max: 4}
#     conditions: []
#   ---
#   ## Description
#   ...
#
# The Markdown body is never modified by LAMATRON.

import copy
import functools
import re
from pathlib import Path

import yaml
from rich.console import Console

console = Console()

FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)


@functools.lru_cache(maxsize=512)
def _load_yaml(raw: str):
    """Parsing is slow and the same sheets are read over and over: keyed by their text."""
    return yaml.safe_load(raw)


def split_frontmatter(text: str):
    """Return (frontmatter_dict, body_text). Invalid YAML → ({}, text)."""
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    try:
        data = copy.deepcopy(_load_yaml(m.group(1))) or {}
        if not isinstance(data, dict):
            return {}, text
    except yaml.YAMLError as e:
        console.print(f"[yellow][sheets] Invalid frontmatter ignored: {e}[/yellow]")
        return {}, text
    return data, text[m.end():]


class _FrontmatterDumper(yaml.SafeDumper):
    """Multi-line text (spawn rolls…) as a readable "|" block instead of a quoted string."""


def _str_block(dumper, value):
    if "\n" in value.strip("\n"):
        return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", value)


_FrontmatterDumper.add_representer(str, _str_block)


def join_frontmatter(data: dict, body: str) -> str:
    if not data:
        return body
    fm = yaml.dump(data, Dumper=_FrontmatterDumper, sort_keys=False, allow_unicode=True,
                   default_flow_style=None, width=100).strip()
    return f"---\n{fm}\n---\n{body.lstrip(chr(10))}"


class Sheet:
    def __init__(self, path: Path):
        self.path = path
        self.name = path.stem
        self.reload()

    def reload(self):
        self.text = self.path.read_text(encoding="utf-8")
        self.frontmatter, self.body = split_frontmatter(self.text)

    def state(self, ruleset_id: str) -> dict | None:
        st = self.frontmatter.get(ruleset_id)
        return st if isinstance(st, dict) else None

    def set_state(self, ruleset_id: str, state: dict):
        self.frontmatter[ruleset_id] = state
        new_text = join_frontmatter(self.frontmatter, self.body)
        self.path.write_text(new_text, encoding="utf-8")
        self.text = new_text


# ----------------------------------------------------------------------
# Import from existing sheet text (rules declared in the pack)
# ----------------------------------------------------------------------
def _num_or_str(v):
    if v is None:
        return None
    s = str(v).strip()
    try:
        f = float(s)
        return int(f) if f.is_integer() else f
    except ValueError:
        return s


def import_state_from_body(body: str, ruleset) -> dict:
    """
    Apply the pack's sheet.import rules (regexes) to the Markdown body.

    Rule shapes:
      scalar: {"field": "str", "pattern": "STRENGTH:\\**\\s*(?P<value>\\d+)"}
      map:    {"field": "cliches", "pattern": "...(?P<key>...)...(?P<level>\\d+)...",
               "key": "key", "values": {"level": "level", "max": "max"}}
    """
    state = {}
    for rule in ruleset.sheet_import:
        flags = re.M | re.I
        try:
            rx = re.compile(rule["pattern"], flags)
        except re.error as e:
            console.print(f"[yellow][sheets] bad import pattern for {rule.get('field')}: {e}[/yellow]")
            continue
        field = rule["field"]
        if "key" in rule:
            out = {}
            for m in rx.finditer(body):
                key = m.group(rule["key"]).strip()
                vals = {k: _num_or_str(m.group(g)) for k, g in rule.get("values", {}).items()}
                out[key] = vals
            if out:
                state[field] = out
        else:
            m = rx.search(body)
            if m:
                group = rule.get("value", "value")
                state[field] = _num_or_str(m.group(group))
    return state


def validate_state(state: dict, ruleset) -> list[str]:
    """Light type checks against the pack's sheet.fields."""
    problems = []
    for field, fdef in ruleset.sheet_fields.items():
        if field not in state:
            continue
        v = state[field]
        t = fdef.get("type")
        if t == "number" and not isinstance(v, (int, float)):
            problems.append(f"{field} should be a number (got {v!r})")
        elif t == "map" and not isinstance(v, dict):
            problems.append(f"{field} should be a map")
        elif t == "list" and not isinstance(v, list):
            problems.append(f"{field} should be a list")
        elif t in ("text", "link") and not isinstance(v, str):
            problems.append(f"{field} should be text")
    return problems


def sheet_folder(sheet: Sheet) -> str:
    """The sheet's character folder: `type:` in its frontmatter, else the folder it's in."""
    t = sheet.frontmatter.get("type")
    if isinstance(t, str) and t.strip():
        return t.strip()
    parent = sheet.path.parent
    return parent.name if parent.name.lower() != "active" and parent.parent.name == "Characters" else "Characters"


def ensure_state(sheet: Sheet, ruleset) -> dict:
    """
    Make sure the sheet has a state block for this ruleset.
    - Already present → fill missing defaults only.
    - Missing → import from the sheet text (pack rules) + defaults, and write it.
    Returns the state dict.
    """
    if not ruleset.sheet_fields:
        return sheet.state(ruleset.id) or {"conditions": []}

    existing = sheet.state(ruleset.id)
    folder = sheet_folder(sheet)
    if existing is not None:
        state = copy.deepcopy(existing)
        changed = False
        if ruleset.categories and "category" not in state:
            state["category"] = ruleset.starting_kind(folder)    # the group of its folder
            # (an unknown group is kept: it may come back, e.g. after switching rulesets)
            changed = True
        fill = bool(sheet.frontmatter.get("fill_on_ask"))
        for k, v in ruleset.default_state(ruleset.category_of(state)).items():
            if fill and isinstance(v, (int, float, str, bool)) and k != "category":
                continue        # filled in when the game first needs it (asked once)
            if k not in state:
                state[k] = v
                changed = True
        if changed:
            sheet.set_state(ruleset.id, state)
        for p in validate_state(state, ruleset):
            console.print(f"[yellow][sheets] {sheet.name}: {p}[/yellow]")
        return state

    state = ruleset.default_state(ruleset.starting_kind(folder) if ruleset.categories else None)
    allowed = ruleset.fields_for(ruleset.category_of(state))
    imported = {k: v for k, v in import_state_from_body(sheet.body, ruleset).items() if k in allowed}
    state.update(imported)
    sheet.set_state(ruleset.id, state)
    how = f"imported {', '.join(imported)}" if imported else "defaults only — edit the frontmatter"
    console.print(f"[green][sheets] {sheet.name}: added {ruleset.name} stats ({how}).[/green]")
    return state


def format_state(state: dict | None) -> str:
    """Compact YAML-ish rendering for prompts and /sheet."""
    if not state:
        return "(no stats)"
    return yaml.safe_dump(state, sort_keys=False, allow_unicode=True,
                          default_flow_style=None, width=100).strip()


# ----------------------------------------------------------------------
# Path editing for GM commands (/set /mod)
# ----------------------------------------------------------------------
def get_path(state: dict, path: str):
    obj = state
    for part in path.split("."):
        if isinstance(obj, dict):
            match = next((k for k in obj if str(k).lower() == part.lower()), None)
            if match is None:
                raise KeyError(path)
            obj = obj[match]
        elif isinstance(obj, list):
            obj = obj[int(part)]
        else:
            raise KeyError(path)
    return obj


def set_path(state: dict, path: str, value, create=True):
    parts = path.split(".")
    obj = state
    for part in parts[:-1]:
        match = next((k for k in obj if str(k).lower() == part.lower()), None)
        if match is None:
            if not create:
                raise KeyError(path)
            obj[part] = {}
            match = part
        obj = obj[match]
        if not isinstance(obj, dict):
            raise KeyError(path)
    last = parts[-1]
    match = next((k for k in obj if str(k).lower() == last.lower()), last)
    obj[match] = value
