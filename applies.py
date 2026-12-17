# applies.py — which actions a goal or a warning is about.
#
#   "applies_to": {
#       "tags":    [["ranged", "attack"], ["melee", "attack"]],   # an action with ALL the tags of one set
#       "when":    spec,      # and/or a yes/no condition: tagged("ranged") and not tagged("heal");
#                             # actor = whoever would use the action (when that's known)
#       "actions": ["bombard"],   # these too, whatever their tags
#       "except":  ["grape_shot"] # never these
#   }
# An action matches when it fits the tags (if given) and the condition (if given); "actions" and
# "except" are applied last. Used by battlemap goals (which move actions offer them) and warnings
# (which actions of a foe make it a threat).


def _tags(action) -> set:
    return {str(t).lower() for t in (action.raw.get("tags") or []) if isinstance(t, str)}


def _sets(sel) -> list:
    sets = sel.get("tags") if isinstance(sel, dict) else None
    return [[str(t).lower() for t in s] for s in sets if isinstance(s, list) and s] if isinstance(sets, list) else []


def matches(rs, action, sel, actor=None, state=None, unknown=False) -> bool:
    """Does `action` fit `sel`? `actor`/`state`: who'd use it (for a "when" that reads actor.*).
    unknown: what a "when" that can't be told without an actor counts as (True for listing)."""
    if not isinstance(sel, dict):
        return False
    aid = action.id
    if aid in (sel.get("except") or []):
        return False
    if aid in (sel.get("actions") or []):
        return True
    sets, when = _sets(sel), sel.get("when")
    if not sets and when is None:
        return False
    if sets:
        have = _tags(action)
        if not any(all(t in have for t in s) for s in sets):
            return False
    if when is not None:
        from rules_engine import value_of
        v = value_of(rs, action, when, actor or "", state or {})
        return unknown if v is None else bool(v)
    return True


def listed(rs, sel) -> list[str]:
    """The ids of the actions that may match (a condition about the actor counts as yes)."""
    return [aid for aid, a in rs.actions.items() if matches(rs, a, sel, unknown=True)]


def validate(rs, where, sel, problems):
    if not isinstance(sel, dict):
        problems.append(f"{where}: applies_to must be {{tags, when, actions, except}}")
        return
    bad = [k for k in sel if k not in ("tags", "when", "actions", "except")]
    problems += [f"{where}: applies_to has an unknown entry {k!r}" for k in bad]
    t = sel.get("tags")
    if t is not None and (not isinstance(t, list) or not all(
            isinstance(s, list) and s and all(isinstance(x, str) and x.strip() for x in s) for s in t)):
        problems.append(f'{where}: applies_to tags must be a list of tag sets, like [["ranged", "attack"]]')
    for k in ("actions", "except"):
        v = sel.get(k)
        if v is not None and (not isinstance(v, list) or not all(isinstance(x, str) for x in v)):
            problems.append(f"{where}: applies_to {k} must be a list of action ids")
        else:
            problems += [f"{where}: applies_to {k}: no action {x!r}" for x in v or [] if x not in rs.actions]
    if sel.get("when") is not None:
        rs._validate_spec(sel["when"], f"{where}, applies_to when", problems)
    if not _sets(sel) and sel.get("when") is None and not sel.get("actions"):
        problems.append(f"{where}: applies_to needs tags, a condition or some actions")
