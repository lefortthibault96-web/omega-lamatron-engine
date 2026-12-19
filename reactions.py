# reactions.py — a condition, trait or item that steps in while an action (or a formula) resolves.
#
# A card's "reactions": [
#   {"to": "charge",                         # an action id or a formula name
#    "at": {"roll": "charge"},               # "start" | "end" | {"roll": label} | {"value": name} | {"outcome": label or "*"}
#    "whose": "actor",                       # "actor" (default) | "target" | "nearby" | "{input}": in a formula, the
#                                            #   one its input names (shoot's "{who}": the shooter, whoever that is)
#    "within": 3, "who": "ally_of_target",   # nearby only: range (squares, required) and who may react:
#                                            #   ally_of_actor | ally_of_target | foe_of_actor | anyone
#    "if": spec,                             # only when (reads the action's values; "reactor" is the one reacting)
#    "answers": "reasoning",                 # who answers its "Ask a character": full | reasoning | gm | table
#    "answer_table": "Take cover",           # answers "table": the roll table (Tables/<name>.md) that picks
#    "steps": [steps]}                       # run right there, inside the action: they read and change its values
# ]
# The moments are the ones the engine already knows: nothing is placed by hand in the action. At a roll the
# value "roll" is that roll's total; "Roll again" (reroll) replaces it. "Cancel the action" stops it there.
# Order: the action's "reaction_order": {"roll:charge": [card ids]}, then sheet order.
# A moment reached again while its reactions run (a rerolled roll) doesn't call them again.

import copy

KINDS = (("conditions", "condition"), ("traits", "trait"), ("items", "item"), ("entities", "trait"))   # a kind reacts like a trait
WHOSE = ("actor", "target", "nearby")
NEARBY_WHO = ("ally_of_actor", "ally_of_target", "foe_of_actor", "anyone")
ANSWERS = ("full", "reasoning", "gm", "table")


def moment_key(at) -> str:
    """"start", "end", "roll:charge", "value:needed", "outcome:Falls short" (outcome:* any)."""
    if at in ("start", "end"):
        return at
    if isinstance(at, dict) and len(at) == 1:
        k, v = next(iter(at.items()))
        if k in ("roll", "value", "outcome"):
            return f"{k}:{v}"
    return ""


def moment_words(key) -> str:
    if key == "start":
        return "before it"
    if key == "end":
        return "after it"
    k, _, v = key.partition(":")
    return {"roll": f"when its “{v}” roll is known", "value": f"when “{v}” is known",
            "outcome": "whatever its outcome" if v == "*" else f"when it ends “{v}”"}.get(k, key)


def index(ruleset) -> dict:
    """{to: {moment key: [(kind, card id, reaction, sheet order)]}}, built once per ruleset."""
    data = ruleset.data
    cached = getattr(ruleset, "_reaction_index", None)
    if cached is not None and cached[0] is data:
        return cached[1]
    out, n = {}, 0
    for cat, kind in KINDS:
        for cid, card in (data.get(cat) or {}).items() if isinstance(data.get(cat), dict) else []:
            for r in (card or {}).get("reactions") or [] if isinstance(card, dict) else []:
                key = moment_key(r.get("at")) if isinstance(r, dict) else ""
                if key and r.get("to"):
                    out.setdefault(str(r["to"]), {}).setdefault(key, []).append((kind, cid, r, n))
                    n += 1
    ruleset._reaction_index = (data, out)
    return out


def has_card(ruleset, state, kind, cid) -> bool:
    if not isinstance(state, dict):
        return False
    if kind == "item":
        import items as itm
        for ikey, ientry in itm.equipped_all(ruleset, state):
            iid = ientry.get("item") if isinstance(ientry, dict) else None
            if str(ikey).lower() == cid.lower() or str(iid or "").lower() == cid.lower():
                return True
        return False
    held = ruleset.traits_of(state) if kind == "trait" and hasattr(ruleset, "traits_of") else state.get(kind + "s") or []
    for x in held:
        tid = x.get("name") if isinstance(x, dict) else x
        if str(tid or "").lower() == cid.lower():
            return True
    return False


def _bearers(ctx, kind, cid, r):
    """[(name, state, role)] who hold the card and may react here."""
    from rules_engine import _state_by_name, _num, evaluate
    whose = r.get("whose", "actor")
    if isinstance(whose, str) and "{" in whose:       # a formula's input that names who: "{who}" → actor / target
        whose = ctx.render(whose)
    if whose in ("actor", "target"):
        st = ctx.states.get(whose)
        return [(ctx.names.get(whose), st, whose)] if ctx.names.get(whose) and has_card(ctx.ruleset, st, kind, cid) else []
    board = ctx.board
    if board is None:
        return []
    try:
        within = _num(evaluate(r.get("within"), ctx))
    except Exception:
        return []
    actor, target = ctx.names.get("actor"), ctx.names.get("target")
    side = lambda n: (board.infos.get(n) or {}).get("side")        # noqa: E731
    centre = target if r.get("who") == "ally_of_target" and target and board.has(target) else actor
    out = []
    for n in board.names():
        if n in (actor,) and r.get("who") != "anyone":
            continue
        who = r.get("who", "anyone")
        if who == "ally_of_actor" and side(n) != side(actor):
            continue
        if who == "ally_of_target" and (not target or side(n) != side(target)):
            continue
        if who == "foe_of_actor" and side(n) == side(actor):
            continue
        d = board.distance(centre, n) if centre and board.has(centre) else None
        if d is None or d > within:
            continue
        role = "actor" if n == actor else "target" if n == target else None
        st = ctx.states.get(role) if role else ctx.others.get(n)
        if st is None and not role:
            st = copy.deepcopy(_state_by_name(ctx, n))
            if isinstance(st, dict):
                ctx.others[n] = st
        if has_card(ctx.ruleset, st, kind, cid):
            out.append((n, st, role))
    return out


def fire(ctx, key, depth=0):
    """The reactions to this moment of the action or formula being worked out (the innermost one)."""
    if not getattr(ctx, "reacting_on", True) or not ctx.frames:
        return
    to = ctx.frames[-1]
    recs = (index(ctx.ruleset).get(to) or {}).get(key)
    if not key.startswith("outcome:*"):
        if key.startswith("outcome:"):
            recs = (recs or []) + ((index(ctx.ruleset).get(to) or {}).get("outcome:*") or [])
    if not recs:
        return
    raw = (ctx.action.raw if ctx.action is not None else {}) or {}
    order = ((raw.get("reaction_order") or {}).get(key) or []) if to == ctx.action.id else \
        (((getattr(ctx.ruleset, "formulas", {}) or {}).get(to) or {}).get("reaction_order") or {}).get(key) or []
    rank = {c: i for i, c in enumerate(order)}
    for kind, cid, r, n in sorted(recs, key=lambda x: (rank.get(x[1], len(rank)), x[3])):
        mark = (to, key, kind, cid, id(r))
        if mark in ctx.reacting:
            continue
        for name, st, role in _bearers(ctx, kind, cid, r):
            _run(ctx, kind, cid, r, name, st, role, mark, depth)


def _run(ctx, kind, cid, r, name, st, role, mark, depth):
    from rules_engine import evaluate
    saved = (ctx.names.get("reactor"), ctx.states.get("reactor"), ctx.answer_mode, ctx.reaction_card)
    ctx.names["reactor"], ctx.states["reactor"] = name, st
    ctx.answer_mode = r.get("answers") or (ctx.ruleset.data.get("reaction_answers") or "reasoning")
    ctx.answer_table = r.get("answer_table")
    ctx.reaction_card = (kind, cid)
    ctx.reacting.add(mark)
    try:
        if r.get("if") is not None and not evaluate(r["if"], ctx, depth + 1):
            return
        evaluate({"type": "sequence", "steps": r.get("steps") or []}, ctx, depth + 1)
    finally:
        ctx.reacting.discard(mark)
        ctx.names["reactor"], ctx.states["reactor"], ctx.answer_mode, ctx.reaction_card = saved


def card_label(ruleset, kind, cid) -> str:
    cat = {"condition": "conditions", "trait": "traits", "item": "items"}[kind]
    c = (ruleset.data.get(cat) or {}).get(cid) or ((ruleset.data.get("entities") or {}).get(cid) if kind == "trait" else None) or {}
    return str(c.get("name") or cid) if isinstance(c, dict) else cid


# -- what an action or formula has: the moments a reaction can name -------------------------
def moments_of(spec) -> dict:
    """{"roll": [labels], "value": [names], "outcome": [labels]} found in an action's or formula's steps."""
    out = {"roll": [], "value": [], "outcome": []}

    def walk(n):
        if isinstance(n, list):
            for x in n:
                walk(x)
        elif isinstance(n, dict):
            t = n.get("type")
            if t == "dice_roll":
                lab = str(n.get("label", "roll"))
                if lab not in out["roll"]:
                    out["roll"].append(lab)
            elif t == "set_var" and isinstance(n.get("name"), str) and n["name"] not in out["value"]:
                out["value"].append(n["name"])
            elif t == "dice_pool" and isinstance(n.get("ones"), str) and n["ones"] not in out["value"]:
                out["value"].append(n["ones"])
            elif t == "outcome" and isinstance(n.get("label"), str) and n["label"] not in out["outcome"]:
                out["outcome"].append(n["label"])
            for v in n.values():
                walk(v)
    walk(spec)
    return out


def validate(data, validate_spec) -> list[str]:
    problems = []
    acts, fmls = data.get("actions") or {}, data.get("formulas") or {}
    for cat, kind in KINDS:
        for cid, card in (data.get(cat) or {}).items() if isinstance(data.get(cat), dict) else []:
            rs = (card or {}).get("reactions") if isinstance(card, dict) else None
            if rs is None:
                continue
            if not isinstance(rs, list):
                problems.append(f"{kind} {cid}: reactions must be a list")
                continue
            for i, r in enumerate(rs, 1):
                w = f"{kind} {cid}, reaction {i}"
                if not isinstance(r, dict):
                    problems.append(f"{w}: must be an object")
                    continue
                to = r.get("to")
                body = (acts.get(to) or {}).get("resolve") if to in acts else (fmls.get(to) or {}).get("body") if to in fmls else None
                if to not in acts and to not in fmls:
                    problems.append(f"{w}: no action or formula {to!r}")
                key = moment_key(r.get("at"))
                if not key:
                    problems.append(f"{w}: at must be \"start\", \"end\", {{roll}}, {{value}} or {{outcome}}")
                elif body is not None and ":" in key:
                    k, _, v = key.partition(":")
                    if not (k == "outcome" and v == "*") and v not in moments_of(body)[k]:
                        problems.append(f"{w}: {to} has no {k} {v!r} (it has: {', '.join(moments_of(body)[k]) or 'none'})")
                ws = r.get("whose", "actor")
                if ws not in WHOSE and not (isinstance(ws, str) and ws.startswith("{") and ws.endswith("}")
                                            and ws[1:-1] in ((fmls.get(to) or {}).get("inputs") or [])):
                    problems.append(f"{w}: whose must be one of {', '.join(WHOSE)}, or one of the formula's inputs written {{input}}")
                if r.get("whose") == "nearby":
                    if r.get("within") is None:
                        problems.append(f"{w}: someone nearby needs a range (within)")
                    if r.get("who", "anyone") not in NEARBY_WHO:
                        problems.append(f"{w}: who must be one of {', '.join(NEARBY_WHO)}")
                if r.get("answers") is not None and r["answers"] not in ANSWERS:
                    problems.append(f"{w}: answers must be one of {', '.join(ANSWERS)}")
                if r.get("answers") == "table" and not r.get("answer_table"):
                    problems.append(f"{w}: answers by a roll table, but names none (answer_table)")
                if not isinstance(r.get("steps"), list):
                    problems.append(f"{w}: steps must be a list")
                for k in ("if", "within"):
                    if isinstance(r.get(k), (dict, list)):
                        validate_spec(r[k], f"{w} ({k})", problems)
                if isinstance(r.get("steps"), list):
                    validate_spec(r["steps"], w, problems)
    ra = data.get("reaction_answers")
    if ra is not None and ra not in ANSWERS:
        problems.append(f"reaction_answers must be one of {', '.join(ANSWERS)}")
    return problems
