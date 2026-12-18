# goals.py — moving for a reason. What a character can try to do with a move ("take Objective 5",
# "get Blue Fodder in range", "get behind North wall"), what would come of it, and the move that does it.
#
#   "battlemap": {"goals": {
#      "take":  {"text": "take {goal}", "to": "objective", "how": "reach", "within": 1,
#                "held": false, "far": true, "max": 3, "if": spec},
#      "shoot": {"text": "get {goal} in range", "to": "foes", "how": "aim", "within": spec}, …}}
#   to      foes | friends | self | #trait (objects with it) | a kind of object
#   how     reach  end within `within` of it                inside  end inside it
#           aim    it's the closest foe in sight, within `within`
#           cover  it stands between you and the closest foe   away  as far as possible   stay
#   if      only when true (actor; target when the goal is a character)
#   far     also when it can't be reached this time (then it's a step that way)
#   once    nothing to do when it's already so for one of them (in command range of any officer)
#   held    false: not the ones your side already holds        max  at most so many, nearest first
#   story   how the move is told: {"met": "moves{through} and takes {goal}", "short": "heads for {goal}"}
#           ("short": not there yet; one text: both). After a move, `walk` sets `doing` to it, and
#           `through` to " through South bog" (the bad ground crossed, or "").
#
# Going round: when a move would cross bad ground, the same goal is offered once more, going round
# it ("take Objective 5, avoiding dangerous terrain"), and the first one says how much longer that
# is. "battlemap": {"avoid": {"trait": "dangerous", "text": "{move}, avoiding dangerous terrain"}}
# is what's used when nothing is said; "avoid": false turns it off.
# When the action has a parameter with "choices": {"avoid": "to"}, it's asked there instead ("Go
# around it" / "Go straight through"): the goals are listed once, with what both ways come to.
#
# An action's param: "choices": {"goals": ["take", "shoot"], "distance": spec, "sure": spec,
# "most": spec, "range": spec}: the distance to count on (and at least / at best, when it's rolled),
# and how far they shoot afterwards ("foe_info": spec, a text: what's said of the foe they'd shoot from there, e.g. whether it shoots back;
# "any_target": a yes/no, they may pick a foe that isn't the closest;
# "only_if": {goal id: spec}: for this action only, that goal is offered when it's true (actor; target:
# the one it's about); "needs_target": true: only moves that leave someone to shoot;
# none, and the action isn't offered). ask_character takes the same, with "also". The answer goes to
# "walk" as its `how`, with the real distance: the squares are worked out then, not before.

import copy
import math

import applies
import grid as G
import threats as _threats
import units as U
import wording
from threats import Threats

STILL = {"moved": 0, "contact": False, "crossed": [], "enter": [], "leave": []}

# A goal built from steps (the other fields above are the older way, still read):
#   "take": {"text": "take {goal}",
#            "candidates": {"type": "list", "of": "objects", "kind": "objective", "sort": "distance", "max": 3, …},
#            "offer_if": spec (once, for the one moving: the goal is offered at all),
#            "steps": [ {"type": "plan_move", "how": "reach", "to": "{goal}", "distance": "{distance}"},
#                       {"type": "if", …, "then": {"type": "skip"}},          (don't offer this one)
#                       {"type": "set_var", "name": "story", "value": "moves{through} and takes {goal}"},
#                       {"type": "formula", "name": "move_facts"} ],           (its "say" lines: the option's text)
#            "applies_to": …}
# The steps run for each candidate, looking ahead (nobody moves): {goal} is the candidate, and
# {distance}, {sure}, {most}, {range} ("" : none) and {any_target} come from the move's parameter.
# When the move is made they run again in the action itself (so they can change sheets), and the
# planned move is made.
HOWS = ("reach", "inside", "aim", "cover", "away", "stay")


class Goals(list):
    """The options' labels; facts: {label: what would come of it}; round: {label: the same one
    going round bad ground}, when that's asked on its own (else both are in the list)."""
    facts: dict = {}
    round: dict = {}
    base: dict = {}          # {label: its facts before what's said about going round}
    fold: dict = {}          # {label: what's said about going round, when it's asked on its own}
    round_facts: dict = {}   # {label: the facts of the same move going round}

    def folded(self, pairs):
        """The list with each goal once: going round is asked on its own."""
        out = Goals(t for t in self if t not in pairs.values())
        out.round = dict(pairs)
        out.facts = {t: self.facts.get(t, "") for t in out}
        out.round_facts = {t: self.facts.get(r, "") for t, r in pairs.items()}
        for t, r in pairs.items():
            base = self.base.get(t, out.facts[t].rsplit(", ", 1)[0])
            out.facts[t] = base + ", " + (self.fold.get(t) or f"avoiding it: {self.facts[r]}")
        return out


ROUTE_WORDS = {"standing": "you're standing in it", "no_way": "no way to avoid it",
               "no_way_this_time": "no way to avoid it this time", "folded": "avoiding it: {facts}"}


def route_words(look, case, **vals) -> str:
    """What's said about going round bad ground. A ruleset says it with its formula "route_words"
    ({case}: standing, no_way, no_way_this_time, longer, can, folded; {squares}; {facts}: the
    facts of the move going round); without one, the usual words."""
    rs = look.rs
    if "route_words" in (rs.data.get("formulas") or {}):
        from rules_engine import ActionContext, evaluate
        ctx = ActionContext(rs, look.action, look.name, copy.deepcopy(look.state_of(look.name)), None, None)
        ctx._board, ctx.preview, ctx.goal_look = look.board, True, look
        ctx.vars.update({"case": case, "squares": "", "facts": "", **vals})
        try:
            return str(evaluate({"type": "formula", "name": "route_words"}, ctx) or "")
        except Exception:                                     # noqa: BLE001 (a broken formula: the usual words)
            pass
    if case == "longer":
        return wording.say(rs, "avoid_longer", squares=vals.get("squares", ""))
    if case == "can":
        return wording.say(rs, "avoid_can")
    return ROUTE_WORDS.get(case, "").replace("{facts}", str(vals.get("facts", "")))


def avoid_param(action, linked=None):
    """(param, the param it's about): the one asking whether to go round bad ground, or None."""
    return next(((p, d["choices"]["avoid"]) for p, d in action.params.items() if isinstance(d.get("choices"), dict)
                 and d["choices"].get("avoid") and linked in (None, d["choices"]["avoid"])), None)


def fold(rs, action, args, pairs) -> dict:
    """The answer about going round becomes part of the goal (or order) itself."""
    hit = avoid_param(action)
    if not hit:
        return args
    args = dict(args)
    said, a = args.pop(hit[0], None), avoiding(rs)
    if a and str(said or "").strip().lower() == a["yes"].strip().lower():
        args[hit[1]] = pairs.get(args.get(hit[1]), args.get(hit[1]))
    return args


def defs(rs) -> dict:
    bm = rs.data.get("battlemap") if isinstance(rs.data.get("battlemap"), dict) else {}
    d = bm.get("goals")
    return {k: g for k, g in d.items() if isinstance(g, dict)} if isinstance(d, dict) else {}


AVOID = {"trait": "dangerous", "text": "{move}, avoiding dangerous terrain", "yes": "Go around it", "no": "Go straight through"}


def avoiding(rs) -> dict | None:
    """{trait, text} of the ground that can be avoided, or None (turned off)."""
    bm = rs.data.get("battlemap") if isinstance(rs.data.get("battlemap"), dict) else {}
    a = bm.get("avoid", True)
    return None if a is False else {**AVOID, **{k: v for k, v in a.items() if v}} if isinstance(a, dict) else dict(AVOID)


def goal_ids(rs, action, ch) -> list[str]:
    """The goals a move parameter offers: its own list, or with "goals": true, every goal whose
    "applies_to" fits the action (in the order of the goals), less the action's "goals_except"."""
    names = ch.get("goals") if isinstance(ch, dict) else None
    if isinstance(names, list):
        return [str(n) for n in names]
    if names is not True or action is None:
        return []
    skip = set(ch.get("goals_except") or [])
    return [gid for gid, g in defs(rs).items()
            if gid not in skip and isinstance(g.get("applies_to"), dict) and applies.matches(rs, action, g["applies_to"], unknown=True)]


def is_steps(g) -> bool:
    return isinstance(g, dict) and isinstance(g.get("steps"), (list, dict))


def _steps(g):
    st = g.get("steps")
    return {"type": "sequence", "steps": st} if isinstance(st, list) else st


def _things_new(look, g):
    """The candidates' names (on the map), and how many to keep."""
    if not isinstance(g.get("candidates"), dict):
        return [look.name], 1                     # no candidates: about the one moving
    cand = dict(g["candidates"])
    most = cand.pop("max", None)
    cand["as"] = "names"
    names = look.val(cand, None, []) or []
    names = [n for n in dict.fromkeys(names) if look.board.area(n)]
    return names, int(look.val(most, None, 3)) if most is not None else 3


def _run(look, g, thing, gv, avoid):
    """The goal's steps for one candidate, looking ahead: (said, (bm, r, met), vars) or None (skipped)."""
    from rules_engine import ActionContext, RuleError, _Missing, _Skip, evaluate
    b = look.board
    tgt = thing if b.has(thing) else None
    st = look.state_of(tgt) if tgt else None
    ctx = ActionContext(look.rs, look.action, look.name, copy.deepcopy(look.state_of(look.name)), tgt, copy.deepcopy(st))
    ctx._board, ctx.preview, ctx.goal_look = b, True, look
    ctx.vars.update(gv, goal=thing, avoiding=bool(avoid))
    try:
        evaluate(_steps(g), ctx)
    except _Skip:
        return None
    except (RuleError, _Missing, TypeError, KeyError, ZeroDivisionError):
        return None
    plan = ctx.last_plan[:3] if ctx.last_plan else (b.bm, dict(STILL), True)
    return ctx.said, plan, ctx.vars


def _goal_vars(look, dist, sure, most, rng):
    return {"distance": dist, "sure": sure, "most": most, "range": "" if rng is None else rng, "any_target": look.any_target}


def label(g, thing) -> str:
    return str(g.get("text") or "{goal}").replace("{goal}", thing)


def story(g, thing, met) -> str:
    """How the move is told ("moves{through} and takes Objective 4"), or "" when the goal says nothing."""
    s = g.get("story")
    if isinstance(s, dict):
        s = s.get("met" if met else "short") or s.get("met") or s.get("short")
    return str(s).replace("{goal}", thing) if isinstance(s, str) and s.strip() else ""


def validate(rs) -> list[str]:
    return _threats.validate(rs) + _validate(rs) + wording.validate(rs)


def _validate(rs) -> list[str]:
    bm = rs.data.get("battlemap")
    a = bm.get("avoid") if isinstance(bm, dict) else None
    if a is not None and not isinstance(a, bool) and not (
            isinstance(a, dict) and all(isinstance(v, str) for v in a.values()) and set(a) <= set(AVOID)
            and "{move}" in (a.get("text") or "{move}") and (a.get("text") or "").strip() != "{move}"):
        return ['battlemap: avoid must be false, or {"trait": "…", "text": "{move}, avoiding …", "yes": "…", "no": "…"}']
    raw = bm.get("goals") if isinstance(bm, dict) else None
    if raw is None:
        return []
    if not isinstance(raw, dict):
        return ["battlemap: goals must be an object: id → {text, to, how}"]
    out, seen = [], {}
    for k, g in raw.items():
        w = f"goal {k}"
        if not isinstance(g, dict):
            out.append(f"{w} must be an object")
            continue
        if is_steps(g):
            if not isinstance(g.get("text"), str) or not g["text"].strip():
                out.append(f"{w} needs a text, like \"take {{goal}}\"")
            elif g["text"] in seen:
                out.append(f"{w} has the same text as {seen[g['text']]}")
            else:
                seen[g["text"]] = k
            for key in ("candidates", "offer_if"):
                if g.get(key) is not None:
                    rs._validate_spec(g[key], f"{w}, {key}", out)
            rs._validate_spec(_steps(g), f"{w}, steps", out)
            if g.get("applies_to") is not None:
                applies.validate(rs, w, g["applies_to"], out)
            continue
        if not isinstance(g.get("text"), str) or not g["text"].strip():
            out.append(f"{w} needs a text, like \"take {{goal}}\"")
        elif g["text"] in seen:
            out.append(f"{w} has the same text as {seen[g['text']]}")
        else:
            seen[g["text"]] = k
        if g.get("how", "reach") not in HOWS:
            out.append(f"{w}: how must be one of {', '.join(HOWS)}")
        if g.get("how") == "aim" and g.get("to") != "foes":
            out.append(f"{w}: only foes can be aimed at")
        if g.get("contested") is not None and not isinstance(g["contested"], bool):
            out.append(f"{w}: contested must be true or false")
        for key in ("within", "if"):
            if g.get(key) is not None:
                rs._validate_spec(g[key], f"{w}, {key}", out)
        if g.get("applies_to") is not None:
            applies.validate(rs, w, g["applies_to"], out)
        st = g.get("story")
        if st is not None and not isinstance(st, str) and not (isinstance(st, dict) and set(st) <= {"met", "short"}
                                                               and all(isinstance(v, str) for v in st.values())):
            out.append(f"{w}: story must be a text, or {{\"met\": text, \"short\": text}}")
    return out


def validate_choices(rs, where, ch, problems, action=None):
    names = ch.get("goals")
    if names is True:                      # every goal that applies to the action
        names = goal_ids(rs, action, ch) if action is not None else list(defs(rs))
        ex = ch.get("goals_except")
        if ex is not None and (not isinstance(ex, list) or not all(isinstance(x, str) for x in ex)):
            problems.append(f"{where}: goals_except must be a list of goal ids")
        else:
            problems += [f"{where}: goals_except: no goal {n!r}" for n in ex or [] if n not in defs(rs)]
    elif not isinstance(names, list) or not names:
        problems.append(f"{where}: goals must be a list of goal ids, or true (every goal that applies to the action)")
        return
    problems += [f"{where}: no goal {n!r} (battlemap goals)" for n in names if n not in defs(rs)]
    if ch.get("needs_target") and ch.get("range") is None:
        problems.append(f"{where}: needs_target needs the range they shoot at")
    only = ch.get("only_if")
    if only is not None and not isinstance(only, dict):
        problems.append(f"{where}: only_if must be {{goal id: formula}}")
    for k, spec in (only.items() if isinstance(only, dict) else ()):
        if k not in names:
            problems.append(f"{where}: only_if is about {k!r}, which isn't one of its goals")
        rs._validate_spec(spec, f"{where}, only_if {k}", problems)
    for k in ("distance", "sure", "most", "range", "any_target", "foe_info"):
        if ch.get(k) is not None:
            rs._validate_spec(ch[k], f"{where}, {k}", problems)


class _Look:
    """One character looking at the board (a copy is moved about, never the board itself)."""

    def __init__(self, rs, action, board, name, state_of):
        self.rs, self.action, self.board, self.name, self.state_of = rs, action, board, name, state_of
        self.g = G.grid_of(board.bm)
        self.cells = board.area(name)
        self.side = (board.infos.get(name) or {}).get("side")
        self.reaches, self.memo = {}, ({}, {}, {})
        self.threats = Threats(rs, name, state_of)
        self.threats.look = self
        self.before = self.threats.state(board) if self.threats.on else {}
        ch = next((d["choices"] for d in action.params.values() if isinstance(d.get("choices"), dict) and d["choices"].get("goals")), {})
        self.any_target = bool(ch.get("any_target") is not None and self.val(ch["any_target"], None, False))
        self.foe_info = ch.get("foe_info")
        self.range = None if ch.get("range") is None else self.val(ch["range"])
        self.avoid = avoiding(rs)
        self.trait = (self.avoid or AVOID)["trait"]
        here = {tuple(c) for c in self.cells}        # (what they already stand in can't be avoided)
        self.rings = {id(o) for o in board.bm["objects"] if self.trait in o["traits"] and not here & set(U._cells(o))} if self.avoid else set()
        self.round = self.after({**board.bm, "objects": self.closed(board.bm["objects"])})     # with that ground shut off

    def closed(self, objects) -> list:
        return [{**o, "traits": [*o["traits"], "impassable"]} if id(o) in self.rings else o for o in objects]

    def bad(self, r) -> list:
        """The bad ground a move goes through."""
        return [o["name"] for o in r["crossed"] if self.trait in o["traits"]]

    def about(self, foe, b) -> str:
        """": they will shoot back", about a foe they'd shoot standing like on board `b`."""
        said = str(self.val(self.foe_info, foe, "", b) or "").strip() if self.foe_info is not None else ""
        return f" ({said})" if said else ""

    def val(self, spec, thing=None, default=0, board=None):
        if spec is None:
            return default
        if isinstance(spec, (int, float, bool)):
            return spec
        from rules_engine import ActionContext, RuleError, _Missing, evaluate
        foe = self.state_of(thing) if thing and self.board.has(thing) else None
        ctx = ActionContext(self.rs, self.action, self.name, copy.deepcopy(self.state_of(self.name)), thing, copy.deepcopy(foe))
        ctx._board = board or self.board
        try:
            v = evaluate(spec, ctx)
        except (RuleError, _Missing, TypeError, KeyError, ZeroDivisionError):
            return default
        return default if v is None else v

    def after(self, bm):
        b = object.__new__(U.Board)
        b.bm, b.orig, b.infos, b.reader, b.choose, b.moves = bm, bm, self.board.infos, None, None, []
        return b

    def try_move(self, mode, ref, steps, careful=False, avoid=False):
        src = self.board.bm
        bm = {**src, "tokens": copy.deepcopy(src["tokens"]), "bodies": copy.deepcopy(src.get("bodies") or {})}
        if avoid:
            bm["objects"] = self.closed(src["objects"])
        elif careful:               # bad ground counts double, so a short way round is taken
            bm["objects"] = [{**o, "traits": [*o["traits"], "difficult"]} if self.trait in o["traits"] else o for o in src["objects"]]
        bm["_memo"] = self.memo[2 if avoid else careful]            # nobody has moved between one try and the next
        r = U.move(bm, self.name, self.board.infos, mode, ref, steps)
        del bm["_memo"]
        bm["objects"] = src["objects"]
        own = {(o["name"], o["x"], o["y"]): o for o in src["objects"]}
        for k in ("crossed", "enter", "leave"):
            r[k] = [own.get((o["name"], o["x"], o["y"]), o) for o in r[k]]
        return bm, r

    def reach(self, steps, avoid=False):
        """Where the middle body can get to: {cell: cost}, and the middle body."""
        if (steps, avoid) not in self.reaches:
            bm = (self.round if avoid else self.board).bm
            mid = U._mid(self.g, self.cells)
            lead = min(self.cells, key=lambda c: U._far(self.g, c, mid))
            no_pass, no_end = U._zones(bm, self.name, self.board.infos)
            cost, _ = U._reach(bm, lead, no_pass, U.trait_cells(bm, "difficult"), U.trait_cells(bm, self.trait), steps)
            self.reaches[steps, avoid] = ({q: c for q, c in cost.items() if q not in no_end or q == tuple(lead)}, lead)
        return self.reaches[steps, avoid]

    def inside(self) -> list:
        """The bad ground they stand in."""
        here = {tuple(c) for c in self.cells}
        return [o for o in self.board.bm["objects"] if self.trait in o["traits"] and here & set(U._cells(o))]

    def closest_foe(self, board=None, seen=False, like=None):
        b = board or self.board
        hit = b.nearest(self.name, seen=seen)
        if like and like not in hit and self.any_target and self.can_pick(b, like):
            return like                    # (they may shoot anyone in sight and range, not only the closest)
        return like if like in hit else hit[0] if hit else None

    def targets(self, b) -> list:
        """Those they may shoot from there, when they pick freely: [(distance, name)], closest first."""
        return sorted((b.distance(self.name, f), f) for f in b.foes(self.name) if self.can_pick(b, f))

    def can_pick(self, b, foe) -> bool:
        return foe in b.foes(self.name) and b.sees(self.name, foe) and b.distance(self.name, foe) <= (self.range or 0)

    def shoots(self, bm, rng) -> bool:
        """Standing like this, is the closest foe in sight within `rng`?"""
        b = self.after(bm)
        foe = self.closest_foe(b, seen=True)
        return foe is not None and b.distance(self.name, foe) <= rng

    def done(self, g, thing, within, bm) -> bool:
        """Has the goal been met, with the board like this?"""
        b, how = self.after(bm), g.get("how", "reach")
        if how == "reach":
            d = b.distance(self.name, thing)
            return d is not None and d <= within
        if how == "inside":
            area = {tuple(c) for c in b.area(thing)}
            return all(tuple(c) in area for c in b.area(self.name))
        if how == "aim":
            return (thing in b.nearest(self.name) or (self.any_target and b.sees(self.name, thing))) and b.distance(self.name, thing) <= within
        if how == "cover":
            return self.hidden(b, thing)
        return True

    def hidden(self, b, thing) -> bool:
        foe = self.closest_foe(b)
        if not foe:
            return False
        area, foes, me = {tuple(c) for c in b.area(thing)}, b.area(foe), b.area(self.name)
        n = 0
        for c in me:
            src = min(foes, key=lambda o: (G.distance(self.g, c, o), o))
            n += tuple(c) not in area and any(tuple(q) in area and G.distance(self.g, c, q) <= 3 for q in G.line(self.g, c, src)[1:-1])
        return n >= len(me) / 2

    def need(self, thing, within, avoid=False) -> int | None:
        """Steps until the nearest body is within `within` of it (None: no way there)."""
        area = self.board.area(thing)
        near = lambda q: min(G.distance(self.g, q, a) for a in area)                       # noqa: E731
        way = (self.round if avoid else self.board)._way(self.name, min(self.cells, key=near), lambda q: near(q) <= within, None)
        return way[0] if way else None

    def free_detour(self, g, thing, within) -> bool:
        """Going round the bad ground is no longer than going through it."""
        w = within if g.get("how", "reach") == "reach" else 0
        n = self.need(thing, w) if self.rings else None
        return n is not None and n == self.need(thing, w, True)

    def plan(self, g, thing, steps, within, avoid=False):
        """(board after, report, met): the best move of up to `steps` for this goal. avoid: never
        through bad ground (but out of what they stand in)."""
        how, area = g.get("how", "reach"), self.board.area(thing)
        bad = lambda r: len(self.bad(r))                                                   # noqa: E731
        if how == "stay":
            return self.board.bm, dict(STILL), True
        if how == "away":
            bm, r = self.try_move("away", area, steps, avoid=avoid)
            return bm, r, r["moved"] > 0 and self.after(bm).distance(self.name, thing) > self.board.distance(self.name, thing)
        if self.done(g, thing, within, self.board.bm):
            return self.board.bm, dict(STILL), True
        if not avoid and how in ("reach", "inside") and self.free_detour(g, thing, within):
            bm, r, met = self.plan(g, thing, steps, within, True)
            if r["moved"]:
                return bm, r, met
        tries = []
        if how in ("aim", "cover", "inside") and area:
            cost, lead = self.reach(steps, avoid)
            picks = []
            if how == "aim":
                foes = {f: self.board.area(f) for f in self.board.foes(self.name)}
                wide = max(G.distance(self.g, lead, b) for b in self.cells) + 1
                for q, c in cost.items():
                    if min((G.distance(self.g, q, x) for x in foes.get(thing, ())), default=math.inf) > within + wide:
                        continue
                    at = [U._shift(self.g, b, lead, q) for b in self.cells]
                    mine = U.gap_between(self.g, at, foes[thing])
                    if mine <= within:
                        first = 0 if self.any_target else max(0, mine - min(U.gap_between(self.g, at, a) for a in foes.values()))
                        out_of = sum(U.gap_between(self.g, [b], foes[thing]) > within for b in at) if g.get("whole") else 0
                        picks.append((first, out_of, int(c), q))
            elif how == "cover":
                foe = self.closest_foe()
                them, walls = self.board.area(foe) if foe else [], {tuple(c) for c in area}
                for q, c in cost.items():
                    d = min(G.distance(self.g, q, a) for a in area)
                    if not them or not 0 < d <= 3:
                        continue
                    src = min(them, key=lambda o: (G.distance(self.g, q, o), o))
                    if any(tuple(x) in walls for x in G.line(self.g, q, src)[1:-1]):
                        mid = U._mid(self.g, area)
                        picks.append((round(U._far(self.g, q, mid)), 0, int(c), q))
            else:
                mid = U._mid(self.g, area)
                inside = {tuple(c) for c in area}
                picks = [(round(U._far(self.g, q, mid)), 0, int(c), q) for q, c in cost.items() if q in inside]
            whole = how == "aim" and g.get("whole")
            for *_, q in sorted(picks)[:12 if whole else 6]:
                bm, r = self.try_move("cell", [list(q)], steps, careful=True, avoid=avoid)
                if self.done(g, thing, within, bm):
                    # whole: every body in range when the move allows it, else as many as it can; then the
                    # shortest way there, which leaves them as far back as possible
                    late = sum(U.gap_between(self.g, [b], area) > within for b in self.after(bm).area(self.name)) if whole else 0
                    tries.append((bad(r), late, r["moved"], len(tries), bm, r))
                    if not bad(r) and not late:
                        break
            if tries:
                *_, bm, r = min(tries, key=lambda t: t[:4])
                return bm, r, True
        # on the way: straight there, or round the bad ground when that costs little
        go = steps
        if how == "reach" and within > 1:
            n = self.need(thing, within, avoid)
            go = min(steps, n) if n else steps
        for careful in (True,) if avoid else (True, False):
            bm, r = self.try_move("toward", area, go, careful, avoid)
            met = self.done(g, thing, within, bm)
            left = self.after(bm).distance(self.name, thing) or 0
            tries.append((not met, left + 4 * bad(r), not careful, bm, r, met))
            if not bad(r) and met:
                break
        _, _, _, bm, r, met = min(tries, key=lambda t: t[:3])
        return bm, r, met


def _things(look, g):
    """What the goal can be about, nearest first."""
    b, to = look.board, str(g.get("to") or "self")
    if to == "self":
        out = [look.name]
    elif to == "foes":
        out = b.foes(look.name)
    elif to == "friends":
        out = [n for n in b.bm["tokens"] if n != look.name and look.side is not None and (b.infos.get(n) or {}).get("side") == look.side]
    else:
        out = [o["name"] for o in b.bm["objects"]
               if (to[1:] in o["traits"] if to.startswith("#") else o["kind"] == to)
               and (g.get("held", True) or o.get("owner") is None or o.get("owner") != look.side)]
        if isinstance(g.get("contested"), bool):              # only where foes stand too, or only where none do
            at = b.foes_at(look.name, (look.rs.data.get("battlemap") or {}).get("capture"))
            out = [n for n in out if bool(at.get(n)) == g["contested"]]
    out = [n for n in dict.fromkeys(out) if b.area(n) and (g.get("if") is None or look.val(g["if"], n, False))]
    return sorted(out, key=lambda n: (b.distance(look.name, n) or 0, n))


def options(rs, action, ch, board, name, state_of, orders="", pname=None) -> Goals:
    """What `name` could be up to with a move, and what would come of each. Whatever their orders
    name is offered too, however far down the list. pname: the action's parameter this is for."""
    out = Goals()
    out.facts, out.base, out.fold, pairs = {}, {}, {}, {}
    if board is None or not board.has(name):
        return out
    look = _Look(rs, action, board, name, state_of)
    dist = int(look.val(ch.get("distance"), None, 6))
    sure, most = int(look.val(ch.get("sure"), None, dist)), int(look.val(ch.get("most"), None, dist))
    rng = look.val(ch["range"], None, 0) if ch.get("range") is not None else None
    only = ch.get("only_if") or {}
    for gid in goal_ids(rs, action, ch):
        g, kept = defs(rs).get(gid), 0
        if not g:
            continue
        if is_steps(g):
            _options_new(look, g, gid, out, pairs, orders, only, ch, dist, sure, most, rng)
            continue
        how = g.get("how", "reach")
        things = _things(look, g)
        if g.get("once") and any(look.done(g, t, look.val(g.get("within"), t, 1), board.bm) for t in things):
            continue
        for thing in things:
            if kept >= int(g.get("max", 3)) and thing.lower() not in orders.lower():
                continue
            if only.get(gid) is not None and not look.val(only[gid], thing, True):
                continue
            within = look.val(g.get("within"), thing, 1)
            if how in ("reach", "inside"):
                n = look.need(thing, within if how == "reach" else 0)
                if n is None or (n > most and not g.get("far")):
                    continue
            bm, r, met = look.plan(g, thing, dist, within)
            if how in ("aim", "cover"):
                if not met or (how == "aim" and r["moved"] == 0):
                    continue                   # (in range without moving: that isn't a reason to move)
                n = r["moved"]
            if how == "away" and not met:
                continue
            if ch.get("needs_target") and rng is not None and not look.shoots(bm, rng):
                continue                       # nobody to shoot from there
            n = n if how not in ("away", "stay") else 0
            out.append(label(g, thing))
            out.facts[out[-1]] = _fact(look, g, thing, n, dist, sure, most, rng, bm, r, met)
            kept += 1
            bad = look.bad(r) if look.avoid else []
            if not bad:
                continue
            stuck = {o["name"] for o in look.inside()}
            if set(bad) <= stuck:
                out.facts[out[-1]] += ", you're standing in it"
                continue
            # the same, going round
            n2 = look.need(thing, within if how == "reach" else 0, True) if how in ("reach", "inside") else 0
            bm, r, met = look.plan(g, thing, dist, within, True) if n2 is not None else (None, dict(STILL), False)
            ok = r["moved"] and (how in ("reach", "inside") or met) and not set(look.bad(r)) - stuck
            if not ok or (n2 > most and not g.get("far")):
                out.facts[out[-1]] += ", no way to avoid it" + ("" if how in ("reach", "inside") and n2 is None else " this time")
                continue
            n2 = n2 if how in ("reach", "inside") else r["moved"]
            out.facts[out[-1]] += ", " + (wording.say(rs, "avoid_longer", squares=f"{n2} {G.unit(look.g, n2)}") if n2 > n and how != "away" else wording.say(rs, "avoid_can"))
            pairs[label(g, thing)] = look.avoid["text"].replace("{move}", label(g, thing))
            out.append(look.avoid["text"].replace("{move}", label(g, thing)))
            out.facts[out[-1]] = _fact(look, g, thing, n2, dist, sure, most, rng, bm, r, met)
    return out.folded(pairs) if pname and avoid_param(action, pname) else out


def _options_new(look, g, gid, out, pairs, orders, only, ch, dist, sure, most, rng):
    if g.get("offer_if") is not None and not look.val(g["offer_if"], None, False):
        return
    things, kept_max = _things_new(look, g)
    gv, kept, rs = _goal_vars(look, dist, sure, most, rng), 0, look.rs
    for thing in things:
        if kept >= kept_max and thing.lower() not in orders.lower():
            continue
        if only.get(gid) is not None and not look.val(only[gid], thing, True):
            continue
        res = _run(look, g, thing, gv, False)
        if res is None:
            continue
        said, (bm, r, met), v = res
        if ch.get("needs_target") and rng is not None and not look.shoots(bm, rng):
            continue
        how = v.get("how", "reach")
        out.append(label(g, thing))
        out.facts[out[-1]] = "; ".join(x for x in said if x)
        kept += 1
        bad = look.bad(r) if look.avoid else []
        if not bad:
            continue
        stuck = {o["name"] for o in look.inside()}
        if set(bad) <= stuck:
            said_r = route_words(look, "standing")
            out.facts[out[-1]] += ", " + said_r if said_r else ""
            continue
        within = v.get("within", 1)
        n2 = look.need(thing, within if how == "reach" else 0, True) if how in ("reach", "inside") else 0
        res2 = _run(look, g, thing, gv, True) if n2 is not None else None
        ok = False
        if res2 is not None:
            said2, (bm2, r2, met2), v2 = res2
            ok = r2["moved"] and (how in ("reach", "inside") or met2) and not set(look.bad(r2)) - stuck
        if not ok:
            said_r = route_words(look, "no_way" if how in ("reach", "inside") and n2 is None else "no_way_this_time")
            out.facts[out[-1]] += ", " + said_r if said_r else ""
            continue
        n = 0 if how in ("away", "stay") else (v.get("need") or 0)
        n2 = n2 if how in ("reach", "inside") else r2["moved"]
        me = out[-1]
        out.base[me] = out.facts[me]
        said_r = route_words(look, "longer", squares=f"{n2} {G.unit(look.g, n2)}") if n2 > n and how != "away" else route_words(look, "can")
        out.facts[me] += ", " + said_r if said_r else ""
        pairs[label(g, thing)] = look.avoid["text"].replace("{move}", label(g, thing))
        out.append(look.avoid["text"].replace("{move}", label(g, thing)))
        out.facts[out[-1]] = "; ".join(x for x in said2 if x)
        out.fold[me] = route_words(look, "folded", facts=out.facts[out[-1]])


def _fact(look, g, thing, n, dist, sure, most, rng, bm, r, met) -> str:
    how, bits, rs = g.get("how", "reach"), [], look.rs
    sq = lambda k: f"{k} {G.unit(look.g, k)}"                                          # noqa: E731
    say = lambda key, **v: wording.say(rs, key, **v)                                   # noqa: E731
    if how in ("reach", "inside", "aim", "cover"):
        bits.append(say("there_already") if not r["moved"] and met else
                    say("get_there", squares=sq(n)) if n <= sure and met else
                    say("probably", squares=sq(n)) if n <= dist and met else
                    say("lucky", squares=sq(n)) if n <= most and most > dist else
                    say("goes", squares=sq(n), goes=max(2, math.ceil(n / max(1, dist)))))
    elif how == "away":
        bits.append(say("away", squares=sq(r['moved'])))
    o = next((o for o in bm["objects"] if o["name"] == thing), None)
    if o and o.get("owner") is not None:
        bits.append(say("yours") if o["owner"] == look.side else say("held_by_enemy"))
    b = look.after(bm)
    bits += _stakes(look, b, thing)
    foe = look.closest_foe(b, seen=rng is not None, like=thing)
    free = look.targets(b) if rng is not None and look.any_target else []
    if free:                               # they pick: all of them, the one they went for first
        near = [f"{f} at {d}" for d, f in free if f != thing]
        mine = next((d for d, f in free if f == thing), None)
        bits.append("then you can shoot " + (f"them at {mine}{look.about(thing, b)}" + (f", or {' or '.join(near)}" if near else "") if mine is not None else
                                             (" or ".join([", ".join(near[:-1]), near[-1]]) if len(near) > 1 else near[0])
                                             + (f", not {thing}" if thing in b.foes(look.name) and how in ("aim", "reach") else "")))
    elif foe:
        d = b.distance(look.name, foe)
        it = "them" if foe == thing else foe
        wanted = thing in b.bm["tokens"] and thing in b.foes(look.name) and how in ("aim", "reach")      # (they went for that one)
        bits.append(say("then_far", distance=d) if rng is None else
                    say("then_shoot_closest", foe=foe, distance=d, about=look.about(foe, b), thing=thing) if d <= rng and wanted and foe != thing else
                    say("then_shoot", it=it, distance=d, about=look.about(foe, b)) if d <= rng else say("nobody_in_range", distance=d))
    elif rng is not None:
        bits.append(say("nobody_in_sight"))
    if how != "cover" and any(look.hidden(b, c["name"]) for c in U.with_trait(bm, "cover")):
        bits.append(say("in_cover"))
    bits += look.threats.after(look.before, b)
    bad = look.bad(r)
    if bad:
        bits.append(say("crosses", objects=" and ".join(bad), trait=look.trait.replace("_", " ")))
    return "; ".join(bits)


def _stakes(look, b, thing) -> list[str]:
    """What standing there means for the objectives ("capture": {"says": {"take", "contest"}})."""
    cap = (look.rs.data.get("battlemap") or {}).get("capture")
    says = cap.get("says") if isinstance(cap, dict) else None
    if not isinstance(says, dict):
        return []
    take, contest = b.stakes(look.name, cap.get("range", 1), cap.get("trait"))
    out = [says["take"].replace("{objects}", _threats._and(objs))
           for objs in [[o for o in take if o != thing]] if objs and says.get("take")]          # (going for it says it already)
    return out + [says["contest"].replace("{objects}", o).replace("{foes}", _threats._and(who))
                  for o, who in contest.items() if says.get("contest")]


def _walk_types(spec, t):
    """Every step of type t inside a spec."""
    out = []
    if isinstance(spec, dict):
        if spec.get("type") == t:
            out.append(spec)
        for v in spec.values():
            out += _walk_types(v, t)
    elif isinstance(spec, list):
        for v in spec:
            out += _walk_types(v, t)
    return out


def find(rs, board, text):
    """(goal, thing, going round?) for an option's label, or None when it isn't one."""
    t, a = " ".join(str(text or "").lower().split()), avoiding(rs)
    names = [*board.bm["tokens"], *(o["name"] for o in board.bm["objects"])]
    for g in defs(rs).values():
        for n in names:
            if label(g, n).lower() == t:
                return g, n, False
            if a and " ".join(a["text"].replace("{move}", label(g, n)).lower().split()) == t:
                return g, n, True
    return None


def _carry_new(look, g, thing, steps, avoid, ctx):
    """A goal built from steps, for real: its steps run in the action (they may change sheets); the
    move they plan is made by carry_out. (bm, r, met, story)."""
    from rules_engine import ActionContext, RuleError, _Skip, evaluate
    if ctx is None:
        tgt = thing if look.board.has(thing) else None
        ctx = ActionContext(look.rs, look.action, look.name, copy.deepcopy(look.state_of(look.name)), tgt,
                            copy.deepcopy(look.state_of(tgt)) if tgt else None)
        ctx._board = look.board
    keep = (dict(ctx.vars), ctx.preview, ctx.goal_look, ctx.there, ctx.last_plan, len(ctx.said))
    ctx.vars.update(_goal_vars(look, int(steps), int(steps), int(steps), look.range), goal=thing, avoiding=bool(avoid))
    ctx.preview, ctx.goal_look, ctx.last_plan = True, look, None
    try:
        try:
            evaluate(_steps(g), ctx)
        except _Skip:
            pass
        plan = ctx.last_plan[:3] if ctx.last_plan else (look.board.bm, dict(STILL), True)
        told, how = str(ctx.vars.get("story") or ""), str(ctx.vars.get("how") or "reach")
    finally:
        ctx.vars.clear()
        ctx.vars.update(keep[0])
        ctx.preview, ctx.goal_look, ctx.there, ctx.last_plan = keep[1:5]
        del ctx.said[keep[5]:]
    return (*plan, told, how)


def carry_out(rs, action, board, name, text, steps, state_of, ctx=None):
    """Make the move for this goal on the board itself. The report (as Board.go), or None when
    `text` isn't a goal. ctx: the action, for a goal built from steps."""
    hit = find(rs, board, text) if board.has(name) else None
    if not hit:
        return None
    g, thing, avoid = hit
    look = _Look(rs, action, board, name, state_of)
    if is_steps(g):
        bm, r, met, told, how = _carry_new(look, g, thing, steps, avoid, ctx)
        g = {"text": g.get("text"), "how": how, "story": told}
    else:
        bm, r, met = look.plan(g, thing, max(0, int(steps)), look.val(g.get("within"), thing, 1), avoid)
    board.bm["tokens"], board.bm["bodies"] = bm["tokens"], bm.get("bodies") or {}
    r = dict(r, met=met, toward=thing if g.get("how", "reach") in ("aim", "reach") and thing in board.foes(name) else "",
             story=story(g, thing, met))
    what = look.avoid["text"].replace("{move}", label(g, thing)) if avoid else label(g, thing)
    r["text"] = (f"{name} moves {r['moved']} {G.unit(look.g, r['moved'])}: {what}" + ("" if met else " (not there yet)") if r["moved"]
                 else f"{name} stays put: {what}" if met else f"{name} can't move: {what}")
    if r["moved"]:
        board.landed(name, r)
    return r
