# threats.py — warnings about who could go for someone, where they stand or after a move:
# "You are the closest target of Durg", "would make you the closest target of Durg",
# "this move would put you in safety".
#
# Everything is the ruleset's. Several warnings can be set, each on its own:
#   "battlemap": {"warnings": {
#     "closest_target": {
#       "name":   "Snob in the line of fire",        # for the editor
#       "warned": spec,     # who is warned (yes/no, about the actor); nothing: everyone
#       "applies_to": {"tags": [["ranged", "attack"], ["melee", "attack"]]},   # see applies.py
#                           # a foe is a threat when it could use one of those actions on them: the
#                           # action's "requires" (actor: the foe, target: the one warned), its "aim",
#                           # and its "range" (no range: any distance)
#       "reach":  spec,     # instead of applies_to: how far a foe can go for someone (the foe is the actor)
#       "any":    spec,     # yes/no: that foe picks anyone in reach, not only the closest (the foe is the actor)
#       "now": "…", "now_any": "…",       # told before they choose ({foes}); on their go
#       "new": "…", "new_any": "…",       # in what a move would come to: foes they'd add
#       "still": "…", "still_any": "…",   # … foes that could already
#       "safe": "…"}}}                    # … some could now, nobody could afterwards
# A text left out (or "") isn't said. A foe needs to see them. Without "any", a foe goes for the
# closest one it sees (several when equally close).
# The older single "battlemap": {"threats": {who, reach, any, texts}} still works: it's one warning.
#
# A warning built from steps (the fields above are the older way, still read):
#   "closest_target": {"name": "…", "warned": spec,
#       "before": [steps],   # before they choose, on their go: their "say" lines are told
#       "after":  [steps]}   # in what a move would come to: run where they stand, with "there"
#                            # (the board after the move); their "say" lines are added
# The one warned is the actor. Useful pieces: a list of foes with {sees_you}, {you_are_closest} and
# {distance}; "threat_reach" (how far a foe can go for them, with the actions that fit); the
# comparison "contains" (was that foe already a threat?).
# In formulas: @board(ask: "threats") gives the names, {"ask": "threats", "any": true} those who pick.

import math

import applies

TEXTS = ("now", "now_any", "new", "new_any", "still", "still_any", "safe")
KEYS = ("name", "warned", "applies_to", "reach", "any", *TEXTS)


def confs(rs) -> list[dict]:
    """The warnings in force, in order: [{id, warned, applies_to, reach, any, texts…}]."""
    bm = rs.data.get("battlemap") if isinstance(rs.data.get("battlemap"), dict) else {}
    out = []
    w = bm.get("warnings")
    for wid, c in (w.items() if isinstance(w, dict) else ()):
        if isinstance(c, dict) and (c.get("reach") is not None or isinstance(c.get("applies_to"), dict) or is_steps(c)):
            out.append({"id": wid, **c})
    t = bm.get("threats")
    if isinstance(t, dict) and t.get("reach") is not None:          # the older form: one warning
        out.append({"id": "threats", **{k: v for k, v in t.items() if k != "who"}, "warned": t.get("who")})
    return out


def is_steps(c) -> bool:
    return isinstance(c, dict) and any(isinstance(c.get(k), (list, dict)) for k in ("before", "after"))


def _seq(st):
    return {"type": "sequence", "steps": st} if isinstance(st, list) else st


def conf(rs) -> dict | None:
    """(Kept for older callers) the first warning, or None."""
    c = confs(rs)
    return c[0] if c else None


def validate(rs) -> list[str]:
    bm = rs.data.get("battlemap")
    out = []
    t = bm.get("threats") if isinstance(bm, dict) else None
    if t is not None:
        if not isinstance(t, dict) or t.get("reach") is None:
            out.append('battlemap: threats must be {"reach": formula, "who": formula, "any": formula, and texts}')
        else:
            out += [f"battlemap: threats: unknown entry {k!r}" for k in t if k not in ("who", "reach", "any", *TEXTS)]
            out += [f"battlemap: threats: {k} must be a text" for k in TEXTS if t.get(k) is not None and not isinstance(t[k], str)]
            for k in ("who", "reach", "any"):
                if t.get(k) is not None:
                    rs._validate_spec(t[k], f"battlemap threats, {k}", out)
    w = bm.get("warnings") if isinstance(bm, dict) else None
    if w is None:
        return out
    if not isinstance(w, dict):
        return out + ["battlemap: warnings must be an object: id → {warned, applies_to, texts}"]
    for wid, c in w.items():
        where = f"warning {wid}"
        if not isinstance(c, dict):
            out.append(f"{where} must be an object")
            continue
        if is_steps(c):
            out += [f"{where}: unknown entry {k!r}" for k in c if k not in ("name", "warned", "before", "after")]
            for k in ("warned", "before", "after"):
                if c.get(k) is not None:
                    rs._validate_spec(_seq(c[k]) if k != "warned" else c[k], f"{where}, {k}", out)
            continue
        out += [f"{where}: unknown entry {k!r}" for k in c if k not in KEYS]
        out += [f"{where}: {k} must be a text" for k in (*TEXTS, "name") if c.get(k) is not None and not isinstance(c[k], str)]
        if c.get("applies_to") is None and c.get("reach") is None:
            out.append(f"{where}: needs applies_to (the actions that make a foe a threat), or a reach")
        if c.get("applies_to") is not None:
            applies.validate(rs, where, c["applies_to"], out)
        for k in ("warned", "reach", "any"):
            if c.get(k) is not None:
                rs._validate_spec(c[k], f"{where}, {k}", out)
        if not any(isinstance(c.get(k), str) and c[k].strip() for k in TEXTS):
            out.append(f"{where}: says nothing yet (give it a text: now, new, still or safe)")
    return out


def _and(names) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else "".join(names)


class Threats:
    """Asked several times about the same character (each move they consider): what the foes can do
    is worked out once."""

    def __init__(self, rs, name, state_of, warnings=True):
        self.rs, self.name, self.state_of = rs, name, state_of
        self.ws = [c for c in confs(rs) if c.get("warned") is None or bool(self._val(c["warned"], name))] if warnings else []
        self.c = self.ws[0] if self.ws else None
        self.on = bool(self.ws)
        self.seen = {}

    def _val(self, spec, who, action=None, target=None):
        from rules_engine import value_of
        from ruleset import Action
        return value_of(self.rs, action or Action("threats", {}), spec, who, self.state_of(who) or {},
                        target, (self.state_of(target) or {}) if target else None)

    def _reach(self, w, n):
        """How far foe `n` can go for them, by this warning: its reach, or the longest range of the
        foe's actions that fit applies_to and that it could use on them."""
        if w.get("reach") is not None:
            far = self._val(w["reach"], n)
            return far if isinstance(far, (int, float)) and not isinstance(far, bool) else 0
        import action_table
        rs, st, me = self.rs, self.state_of(n) or {}, self.state_of(self.name) or {}
        mine = rs.category_of(me) if rs.categories else None
        best = 0
        for a in rs.actions_for(rs.category_of(st)).values():
            if a.target == "none" or not applies.matches(rs, a, w["applies_to"], n, st):
                continue
            aim = action_table.aim_of(a) if rs.categories else "any"
            if aim == "friends" or isinstance(aim, list) and mine not in aim:
                continue
            if a.requires is not None and not self._val(a.requires, n, a, self.name):
                continue
            rng = a.raw.get("range")
            if rng is None:
                return math.inf
            v = self._val(rng, n, a) if isinstance(rng, dict) else rng
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                best = max(best, v)
        return best

    def foe(self, n, w=None) -> tuple:
        """(how far, picks anyone?) for foe `n`, by warning `w` (default: the first)."""
        w = w or self.c
        key = (w["id"], n)
        if key not in self.seen:
            self.seen[key] = (self._reach(w, n), w.get("any") is not None and bool(self._val(w["any"], n)))
        return self.seen[key]

    def _of(self, w, board) -> tuple[list, list]:
        closest, pick = [], []
        if not board.has(self.name):
            return closest, pick
        for f in board.foes(self.name):
            far, anyone = self.foe(f, w)
            d = board.distance(f, self.name)
            if d is None or far <= 0 or d > far or not board.sees(f, self.name):
                continue
            if not any(board.distance(f, o) < d and board.sees(f, o) for o in board.foes(f) if o != self.name):
                closest.append(f)
            elif anyone:
                pick.append(f)
        return closest, pick

    def state(self, board) -> dict:
        """{warning id: (foes whose closest target they are, foes who can pick them anyway)}."""
        return {w["id"]: self._of(w, board) for w in self.ws if not is_steps(w)}

    def _steps(self, w, key, board, there=None) -> list[str]:
        """A warning built from steps: what its `key` steps say (the one warned is the actor)."""
        if w.get(key) is None or not board.has(self.name):
            return []
        import copy
        from rules_engine import ActionContext, RuleError, _Missing, evaluate
        from ruleset import Action
        ctx = ActionContext(self.rs, Action("threats", {}), self.name, copy.deepcopy(self.state_of(self.name)))
        ctx._board, ctx.there, ctx.preview = board, there, True
        ctx.goal_look = getattr(self, "look", None)
        try:
            evaluate(_seq(w[key]), ctx)
        except (RuleError, _Missing, TypeError, KeyError, ZeroDivisionError):
            return []
        return [x for x in ctx.said if x]

    def of(self, board) -> tuple[list, list]:
        """(foes whose closest target they are, foes who can pick them anyway), all warnings together."""
        closest, pick = [], []
        for c, p in self.state(board).values():
            closest += [f for f in c if f not in closest]
            pick += [f for f in p if f not in pick and f not in closest]
        return closest, pick

    @staticmethod
    def _say(w, key, foes) -> list[str]:
        t = str(w.get(key) or "").strip()
        return [t.replace("{foes}", _and(foes))] if t and foes else []

    def now(self, board) -> str:
        out = []
        for w in self.ws:
            if is_steps(w):
                out += self._steps(w, "before", board)
                continue
            closest, pick = self._of(w, board)
            out += self._say(w, "now", closest) + self._say(w, "now_any", pick)
        return " ".join(out)

    def after(self, before, board, board_before=None) -> list[str]:
        """What a move changes: `before` is state() where they stand (board_before: that board)."""
        out = []
        for w in self.ws:
            if is_steps(w):
                out += self._steps(w, "after", board_before or board, board) if board_before is not None else []
                continue
            b = before.get(w["id"], ([], [])) if isinstance(before, dict) else before
            closest, pick = self._of(w, board)
            if not closest and not pick:
                out += [w["safe"]] if (b[0] or b[1]) and w.get("safe") else []
                continue
            out += (self._say(w, "new", [f for f in closest if f not in b[0]]) + self._say(w, "still", [f for f in closest if f in b[0]])
                    + self._say(w, "new_any", [f for f in pick if f not in b[0] + b[1]])
                    + self._say(w, "still_any", [f for f in pick if f in b[0] + b[1]]))
        return out
