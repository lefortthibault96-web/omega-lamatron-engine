# orders.py — orders: an action that has someone else carry out one of *their* actions.
#
#   "give_order": {"target": "required", "aim": "friends", "must": true,
#      "prompts": {"target": "which_unit", "order": "which_order"},       (custom_prompts.py; optional)
#      "params": {"order":  {"source": "llm", "choices": {"orders_for": "target"}},
#                 "follow": {"source": "llm", "choices": ["Go along", "Stay here"]}},
#      "resolve": … {"type": "activate", "target": "target", "order": {"type": "param", "name": "order"}}}
#
# The one giving the order picks who, then what: every action the target could do right now, with
# each aim and each goal it offers ("March: take Objective 5"), told with what would come of it.
# The other choices of the action (follow) are asked in the same answer. "activate" with that order
# gives the target the next go, and they do exactly that: nothing is asked of them.

import itertools
import random

from rich.console import Console
from rich.markup import escape

console = Console()
MOST = 60                             # at most this many ways to do one action
OPEN = "you choose when they go"       # an order without its details (only offered to you)


def order_param(action):
    """The parameter holding the order, or None."""
    return next((p for p, d in action.params.items()
                 if isinstance(d.get("choices"), dict) and d["choices"].get("orders_for")), None)


class OrdersMixin:
    _orders_seen: dict = {}              # {name: {label: the order}}: the last of each that was offered

    def order_options(self, name) -> list[dict]:
        """What `name` could be told to do now: [{label, action, target, args, fact}]."""
        import action_table
        stamp = self._battle_stamp()
        if getattr(self, "_order_cache", (None,))[0] != stamp:
            self._order_cache = (stamp, {})
        import goals
        got = self._order_cache[1]
        if name in got:
            return got[name]
        out = []
        for e in action_table.available(self, name):
            a = self.ruleset.actions[e["id"]]
            if order_param(a):
                continue                       # no orders to give orders
            base = a.info(name, self.state_for(name))
            aims = e["targets"] if e["target"] == "required" else [""]
            hit = goals.avoid_param(a)           # (going round: "round", the same order once more)
            picks = [(p, ch) for p, ch in e["params"].items() if ch and not (hit and p == hit[0])]
            for t in aims:
                where = self.battle_where(name, t) if t and t != name else None
                about = [b for b in (where[1] if where else "", action_table.target_info(self, name, a, t) if t else "") if b]
                head = a.name + (f" at {t}" if t else "")
                for cs in itertools.islice(itertools.product(*(ch for _, ch in picks)), MOST):
                    fact = [*about, *((getattr(ch, "facts", None) or {}).get(c, "") for (_, ch), c in zip(picks, cs)), base]
                    out.append({"label": head + (f": {', '.join(map(str, cs))}" if cs else ""), "action": a.id, "target": t,
                                "args": {p: c for (p, _), c in zip(picks, cs)}, "fact": "; ".join(f for f in fact if f), "round": None})
                    args = out[-1]["args"]
                    way = next(ch for p, ch in picks if p == hit[1]).round.get(args[hit[1]]) if hit and hit[1] in args else None
                    if way:
                        args = {**args, hit[1]: way}
                        rf = [*about, *(((getattr(ch, "round_facts", None) or {}).get(c) if p == hit[1] else None)
                                        or (getattr(ch, "facts", None) or {}).get(c, "") for (p, ch), c in zip(picks, cs)), base]
                        out[-1]["round"] = {**out[-1], "label": f"{head}: {', '.join(map(str, args.values()))}", "args": args,
                                            "fact": "; ".join(f for f in rf if f)}
        got[name] = out
        return out

    def order_list(self, name, split=True) -> list[dict]:
        """The same; split: an order that can go round bad ground is there twice (else it's asked on its own)."""
        out = []
        for o in self.order_options(name):
            out.append(o)
            if split and o["round"]:
                out.append(o["round"])
        self._orders_seen.setdefault(name, {}).update({o["label"].lower(): o for o in out})
        return out

    def order_choices(self, name, yours=False, split=True):
        """The labels, as an action's choices (with what would come of each). yours: also the bare
        actions, whose details you pick when the unit goes."""
        from goals import Goals
        opts = self.order_list(name, split)
        out = Goals(o["label"] for o in opts)
        out.facts = {o["label"]: o["fact"] for o in opts}
        out.round = {} if split else {o["label"]: o["round"]["label"] for o in opts if o["round"]}
        if yours:
            for o in opts:
                label = f"{self.ruleset.actions[o['action']].name} ({OPEN})"
                if o["args"] and label not in out:
                    out.append(label)
        return out

    def order_from(self, name, label) -> dict | None:
        """The decision behind a label, for `name`."""
        t = str(label or "").strip().lower()
        # (an order stays what it was when it was picked: giving it can change what's offered, e.g.
        # the objective to take is captured as the officer's go ends)
        now = self.order_list(name)
        for o in now + list(self._orders_seen.get(name, {}).values()):
            if o["label"].lower() == t:
                return {"label": o["label"], "action": o["action"], "target": o["target"], "args": o["args"]}
            bare = f"{self.ruleset.actions[o['action']].name} ({OPEN})"
            if bare.lower() == t:
                return {"label": self.ruleset.actions[o["action"]].name, "action": o["action"], "target": "", "args": {}, "open": True}
        return None

    # -- the character deciding ---------------------------------------------------
    def order_action(self, speaker, avail=None):
        """The order they have to give now (nothing else is offered), as an entry of available(), or None."""
        import action_table
        avail = action_table.available(self, speaker) if avail is None else avail
        if len(avail) == 1 and order_param(self.ruleset.actions[avail[0]["id"]]):
            return avail[0]
        return None

    def order_asks(self, action, target=None) -> list[tuple]:
        """The action's other fixed choices: [(param, label, description, choices)], and whether to
        go round bad ground when one of the target's moves crosses some."""
        import goals
        hit, words, way = goals.avoid_param(action), goals.avoiding(self.ruleset), []
        if hit and words and target and any(o["round"] for o in self.order_options(target)):
            d = action.params[hit[0]]
            way = [(hit[0], d.get("label") or hit[0].replace("_", " "), d.get("description") or "", [words["yes"], words["no"]])]
        return way + [(p, d.get("label") or p.replace("_", " "), d.get("description") or "", list(d["choices"]))
                for p, d in action.llm_params().items() if isinstance(d.get("choices"), list) and d["choices"]]

    def order_target_options(self, speaker, action, targets) -> tuple:
        """(prompt, [(label, lines)]) for "which unit?"."""
        p = self.custom_prompt((action.raw.get("prompts") or {}).get("target"))
        where = {t: self.battle_where(speaker, t) for t in targets}
        return p, [(t, self.option_lines(p, t, speaker) or ([where[t][1]] if where[t] else [])) for t in targets]

    def order_what_options(self, speaker, action, target) -> tuple:
        """(prompt, [(label, lines)]) for "which order?"."""
        import goals
        p = self.custom_prompt((action.raw.get("prompts") or {}).get("order"))
        return p, [(o["label"], [o["fact"]] if o["fact"] else []) for o in self.order_list(target, not goals.avoid_param(action))]

    def fill_order(self, speaker, decision, gm_input="", targets=None) -> dict:
        """Complete an order: who gets it (when several could), what they do, the other choices."""
        import action_table
        action = self.ruleset.actions[decision["action"]]
        p = order_param(action)
        thinks = action_table.reasoning_of(self, speaker)[0]
        if targets is None:
            entry = next((e for e in action_table.available(self, speaker) if e["id"] == action.id), None)
            targets = entry["targets"] if entry else []
        target = decision.get("target") or ""
        if target not in targets:
            if len(targets) > 1 and thinks:
                pr, opts = self.order_target_options(speaker, action, targets)
                target = self.ask_prompt(pr["id"], speaker, opts, question=f"{action.name}: to whom?", gm_input=gm_input)[0]
            else:
                target = random.choice(targets) if targets else ""
        if not target:
            return decision
        args = {}
        opts = self.order_options(target)
        asks = self.order_asks(action, target)
        if not opts:
            return {**decision, "target": target, "args": args}
        if thinks:
            pr, lines = self.order_what_options(speaker, action, target)
            args[p], _, more = self.ask_prompt_more(pr["id"], speaker, lines, question=f"{action.name}: what does {target} do?",
                                                    gm_input=gm_input, asks=asks, about=target)
            args.update(more)
        else:
            r = action_table.roll(self, target)
            same = [o for o in opts if o["action"] == r["action"] and (not o["target"] or o["target"] == r["target"])
                    and all(r["args"].get(k) == v for k, v in o["args"].items())]
            args[p] = (same or [random.choice(opts)])[0]["label"]
            args.update({k: random.choice(ch) for k, _, _, ch in asks})
        args = self.fold_avoid(action, args, {}, target)
        console.print(f"[dim cyan][order] {escape(speaker)} → {escape(target)}: {escape(args[p])}"
                      + "".join(f" · {k}: {escape(str(v))}" for k, v in args.items() if k != p) + "[/dim cyan]")
        return {**decision, "target": target, "args": args}

    # -- the one carrying it out ----------------------------------------------------
    def phase_decided(self, name=None) -> dict | None:
        """The order `name` is about to carry out: {label, action, target, args, by, open}, or None."""
        d, st = self.phase_now()
        o = st.get("decided") if d and not st.get("choosing") else None
        return o if o and (name is None or name == self._phase_current_name(st)) else None

    def carried_out(self, speaker) -> dict | None:
        """The decision that order makes, nothing asked. None: there's no such order (or it's open)."""
        o = self.phase_decided(speaker)
        if not o or o.get("open"):
            return None
        return {"intent": "", "action": o["action"], "target": o.get("target") or "", "args": dict(o.get("args") or {}),
                "question": "", "destination": "", "move": ""}
