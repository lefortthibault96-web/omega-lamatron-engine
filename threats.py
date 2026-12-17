# threats.py — who could go for someone, where they stand or after a move: "You are the closest
# target of Durg", "would make you the closest target of Durg", "this move would put you in safety".
#
# Everything is the ruleset's:
#   "battlemap": {"threats": {
#       "who":   spec,     # who is warned (yes/no, about the actor); nothing: everyone
#       "reach": spec,     # how far a foe can go for someone (that foe is the actor); required
#       "any":   spec,     # yes/no: that foe picks anyone in reach, not only the closest
#       "now": "…", "now_any": "…",       # told before they choose ({foes}); on their go
#       "new": "…", "new_any": "…",       # in what a move would come to: foes they'd add
#       "still": "…", "still_any": "…",   # … foes that could already
#       "safe": "…"}}                     # … some could now, nobody could afterwards
# A text left out (or "") isn't said. A foe needs to see them. Without "any", a foe goes for the
# closest one it sees (several when equally close).
# In formulas: @board(ask: "threats") gives the names, {"ask": "threats", "any": true} those who pick.

TEXTS = ("now", "now_any", "new", "new_any", "still", "still_any", "safe")


def conf(rs) -> dict | None:
    bm = rs.data.get("battlemap")
    t = bm.get("threats") if isinstance(bm, dict) else None
    return t if isinstance(t, dict) and t.get("reach") is not None else None


def validate(rs) -> list[str]:
    bm = rs.data.get("battlemap")
    t = bm.get("threats") if isinstance(bm, dict) else None
    if t is None:
        return []
    if not isinstance(t, dict) or t.get("reach") is None:
        return ['battlemap: threats must be {"reach": formula, "who": formula, "any": formula, and texts}']
    out = [f"battlemap: threats: unknown entry {k!r}" for k in t if k not in ("who", "reach", "any", *TEXTS)]
    out += [f"battlemap: threats: {k} must be a text" for k in TEXTS if t.get(k) is not None and not isinstance(t[k], str)]
    for k in ("who", "reach", "any"):
        if t.get(k) is not None:
            rs._validate_spec(t[k], f"battlemap threats, {k}", out)
    return out


def _and(names) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else "".join(names)


class Threats:
    """Asked several times about the same character (each move they consider): what the foes can do
    is worked out once."""

    def __init__(self, rs, name, state_of):
        self.rs, self.name, self.state_of, self.c, self.seen = rs, name, state_of, conf(rs), {}
        self.on = bool(self.c) and (self.c.get("who") is None or bool(self._val(self.c["who"], name)))

    def _val(self, spec, who):
        from rules_engine import value_of
        from ruleset import Action
        return value_of(self.rs, Action("threats", {}), spec, who, self.state_of(who) or {})

    def foe(self, n) -> tuple:
        """(how far, picks anyone?)"""
        if n not in self.seen:
            far = self._val(self.c["reach"], n)
            self.seen[n] = (far if isinstance(far, (int, float)) else 0,
                            self.c.get("any") is not None and bool(self._val(self.c["any"], n)))
        return self.seen[n]

    def of(self, board) -> tuple[list, list]:
        """(foes whose closest target they are, foes who can pick them anyway), on this board."""
        closest, pick = [], []
        if not self.c or not board.has(self.name):
            return closest, pick
        for f in board.foes(self.name):
            far, anyone = self.foe(f)
            d = board.distance(f, self.name)
            if d is None or far <= 0 or d > far or not board.sees(f, self.name):
                continue
            if not any(board.distance(f, o) < d and board.sees(f, o) for o in board.foes(f) if o != self.name):
                closest.append(f)
            elif anyone:
                pick.append(f)
        return closest, pick

    def _say(self, key, foes) -> list[str]:
        t = str(self.c.get(key) or "").strip()
        return [t.replace("{foes}", _and(foes))] if t and foes else []

    def now(self, board) -> str:
        if not self.on:
            return ""
        closest, pick = self.of(board)
        return " ".join(self._say("now", closest) + self._say("now_any", pick))

    def after(self, before, board) -> list[str]:
        """What a move changes: `before` is of() where they stand."""
        if not self.on:
            return []
        closest, pick = self.of(board)
        if not closest and not pick:
            return [self.c["safe"]] if (before[0] or before[1]) and self.c.get("safe") else []
        return (self._say("new", [f for f in closest if f not in before[0]]) + self._say("still", [f for f in closest if f in before[0]])
                + self._say("new_any", [f for f in pick if f not in before[0] + before[1]])
                + self._say("still_any", [f for f in pick if f in before[0] + before[1]]))
