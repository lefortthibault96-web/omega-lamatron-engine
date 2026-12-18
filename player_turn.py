# player_turn.py — the "decide" half of an LLM player's turn.
#
# A turn is two LLM calls:
#   1. decide (this file): low temperature, JSON-schema-constrained.
#      The player picks one of the ruleset's actions (or "none"), a target,
#      and the action's arguments.
#   2. speak (existing prompt): high temperature, in character, told what
#      they decided so voice and mechanics agree.
# Nothing here knows about a specific ruleset.

import json

import wording
from rich.console import Console

console = Console()

NO_ACTION = "none"
ASK_GM = "ask_gm"          # built in: the character asks the GM; the answer becomes a known fact
GO = "go"                  # built in when there is a map: move along a path (the GM confirms)
MOVE = "move"              # built in when there is a battle map: move on it (toward / away / a direction)
COMMENT = "comment"        # built in when the phase has "comment": a line about what just happened, then the choice again
COMMENT_TEXT = ("only if you have something really interesting or funny to say about what just happened. "
                "It doesn't end your turn: you pick an action right after. Say in 'intent' what it's about.")
ASK_GM_TEXT = (f"- {ASK_GM}: ask the GM about something your character doesn't know yet "
               "(is there a window? who is that man?). Write the question in 'question'.")


def build_intent_schema(ruleset, choices_by_action: dict, targets: list[str] | None = None,
                        destinations: list[str] | None = None, moves: list[str] | None = None,
                        ask: bool = True, talk: bool = True, comment: str = "") -> dict:
    """`targets`: when given, the only names the target may be (who and what is
    in the scene state), so a small model can't aim at something that isn't there."""
    # Only the actions this character may use (choices_by_action is built per category).
    allowed = [a for a in ruleset.actions.values() if a.id in choices_by_action]
    action_ids = [a.id for a in allowed] + ([NO_ACTION] if talk or not allowed else [])
    if comment and allowed:
        action_ids.append(COMMENT)
    if ASK_GM not in ruleset.actions and ask:
        action_ids.append(ASK_GM)
    if destinations and GO not in ruleset.actions:
        action_ids.append(GO)
    if moves and MOVE not in ruleset.actions:
        action_ids.append(MOVE)

    # Union of every llm-chosen parameter across actions.
    arg_props = {}
    for a in allowed:
        for pname, pdef in a.llm_params().items():
            if pname not in (choices_by_action.get(a.id) or {}):
                continue                       # asked on its own (an order), or nothing to ask
            prop = arg_props.setdefault(pname, {"type": "string",
                                                "description": pdef.get("description", "")})
            choices = choices_by_action.get(a.id, {}).get(pname)
            if choices:
                enum = [x for x in prop.get("enum", []) if x] + [str(c) for c in choices]
                prop["enum"] = list(dict.fromkeys(enum)) + [""]

    schema = {
        "type": "object",
        "properties": {
            "intent": {"type": "string",
                       "description": "One short sentence: what your character attempts."},
            "action": {"type": "string", "enum": action_ids},
            "target": {"type": "string",
                       "description": "Who/what the action is aimed at, or empty."},
            "question": {"type": "string",
                         "description": f"Only for {ASK_GM}: your question to the GM. Otherwise empty."},
        },
        "required": ["intent", "action", "target", "question"],
    }
    if targets:
        schema["properties"]["target"]["enum"] = list(dict.fromkeys(targets)) + [""]
    if destinations:
        schema["properties"]["destination"] = {
            "type": "string", "enum": list(dict.fromkeys(destinations)) + [""],
            "description": f"Only for {GO}: the place you head to. Otherwise empty."}
        schema["required"].append("destination")
    if moves:
        schema["properties"]["move"] = {
            "type": "string", "enum": list(dict.fromkeys(moves)) + [""],
            "description": f"Only for {MOVE}: toward / away from someone or something, or a direction. Otherwise empty."}
        schema["required"].append("move")
    if arg_props:
        schema["properties"]["args"] = {"type": "object", "properties": arg_props, "required": list(arg_props)}
        schema["required"].append("args")
    return schema


def build_intent_messages(*, speaker, system_text, user_head, actions_text, gm_input,
                          forced_action=None, targets=None, ways="", around=None, speed=0,
                          ask=True, can_move=True, talk=True, comment="", rules=None, show_around=True) -> list[dict]:
    """Messages for the decide call.

    `system_text` and `user_head` are the shared prompt head (instructions, rules,
    mode / scene, character sheet with current stats), built exactly like the
    speak call's, so Ollama re-reads only the decision part below."""
    if forced_action:
        choose = (f"The GM asks you to use the action '{forced_action}'. "
                  f"Pick its arguments and target.")
    elif not talk:
        choose = ("It's your go: pick ONE of the actions above. What you only talk about "
                  "doesn't happen. You'll speak afterwards.")
    else:
        choose = ("Pick ONE action. Use an action that needs a roll only when the outcome is "
                  f"uncertain and matters; otherwise use '{NO_ACTION}'.")

    user = (
        user_head
        + "### Your decision\n"
        f"You are deciding the next move of {speaker}. The GM (a human) runs the world; "
        "you only decide what your character attempts. Do not write dialogue here.\n\n"
        f"### Actions available right now\n{actions_text}\n"
        + (f"- {NO_ACTION}: just talk or do something that needs no roll.\n" if talk else "")
        + (f"- {COMMENT}: {comment}\n" if comment else "")
        + (f"{ASK_GM_TEXT}\n" if ask else "")
        + (f"- {GO}: leave for a connected place (ways from here: {ways}). "
           "Write the place in 'destination'.\n" if ways else "")
        + (f"- {MOVE}: move up to {speed} squares on the battle map, toward or away from someone or "
           "something, or in a direction (north, north-east…). Write it in 'move'.\n"
           if around is not None and can_move else "")
        + "\n"
        + (f"### {wording.say(rules, 'around_heading')}\n"
           + ("\n".join(f"- {a}" for a in around) or f"- {wording.say(rules, 'around_empty')}") + "\n\n"
           if around is not None and show_around else "")
        + (_target_rule(rules, targets) if targets else "")
        + f"The GM says:\n{gm_input or '(nothing — it is your move)'}\n\n"
        f"You are {speaker}. {choose}\n"
        + ("Answer with JSON only: intent, action, target, question, "
           + ("destination, " if ways else "") + ("move, " if around is not None and can_move else "") + "args.")
    )
    return [{"role": "system", "content": system_text}, {"role": "user", "content": user}]


def _target_rule(rules, targets) -> str:
    """"Your target must be one of: …", or the ruleset's own line (its formula "target_rule")."""
    from rules_engine import text_formula
    line = text_formula(rules, "target_rule", f"Your target must be one of: {', '.join(targets)} (or empty).",
                        {"targets": ", ".join(targets)})
    return f"{line}\n\n" if line else ""


def parse_intent(raw: str, ruleset) -> dict:
    """Parse and sanity-check the model's JSON. Never raises."""
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("not an object")
    except (json.JSONDecodeError, ValueError) as e:
        console.print(f"[yellow][intent] Unreadable decision ({e}) — treating as no action.[/yellow]")
        return {"intent": "", "action": NO_ACTION, "target": "", "args": {}, "question": ""}

    action = str(data.get("action") or NO_ACTION).strip()
    if action not in ruleset.actions and action not in (ASK_GM, GO, MOVE, COMMENT):
        action = NO_ACTION
    args = data.get("args") if isinstance(data.get("args"), dict) else {}
    args = {k: v for k, v in args.items() if v not in (None, "")}
    target = str(data.get("target") or "").strip()
    if target.lower() in ("none", "nobody", "no one", "n/a", "-", "self"):
        target = "" if target.lower() != "self" else target
    return {
        "intent": str(data.get("intent") or "").strip(),
        "action": action,
        "target": target,
        "args": args,
        "question": str(data.get("question") or "").strip(),
        "destination": str(data.get("destination") or "").strip(),
        "move": str(data.get("move") or "").strip(),
    }


def describe_decision(decision: dict, ruleset) -> str:
    """Text given to the 'speak' call so the voice matches the mechanics."""
    if decision["action"] in (NO_ACTION, COMMENT) and decision["action"] not in ruleset.actions:
        return decision["intent"] or ""
    if decision["action"] == MOVE and MOVE not in ruleset.actions:
        return f"{decision['intent']} [moves: {decision.get('move') or decision.get('target') or '?'}]".strip()
    if decision["action"] == GO and GO not in ruleset.actions:
        return f"{decision['intent']} [leaves for: {decision.get('destination') or '?'}]".strip()
    if decision["action"] == ASK_GM and decision["action"] not in ruleset.actions:
        question = decision.get("question") or decision["intent"]
        return f"{decision['intent']} [asks the GM: {question}]".strip()
    a = ruleset.actions[decision["action"]]
    bits = [f"{a.name}"]
    if decision["args"]:
        bits.append(", ".join(f"{k}: {v}" for k, v in decision["args"].items()))
    if decision["target"]:
        bits.append(f"target: {decision['target']}")
    return f"{decision['intent']} [{' · '.join(bits)}]".strip()
