# prompt_preview.py — show exactly what a character's next turn would send to the LLM,
# split into labelled sections (instructions, rules, sheet, stats, scene, GM input…).
#
# Nothing is written and no LLM is called: the messages are built with the same
# functions the turn uses, then cut at known headings so the sections add up to
# the real text, character for character.

import json

from config import CONTEXT_THRESHOLD, DEFAULT_TEMPERATURE, INTENT_TEMPERATURE, SCENE_CONTEXT_THRESHOLD
from utils import DEFAULT_MODEL_TOKEN_LIMIT
from player_turn import NO_ACTION
from utils import strip_mechanics


def _split(text, markers, first_label, first_source=""):
    """Cut `text` at each marker (in order) → [(label, source, piece)]. Missing markers are skipped."""
    cuts = []
    pos = 0
    for marker, label, source in markers:
        i = text.find(marker, pos)
        if i < 0:
            continue
        cuts.append((i, label, source))
        pos = i + len(marker)
    out = []
    start, label, source = 0, first_label, first_source
    for i, lab, src in cuts:
        if i > start or out == []:
            out.append((label, source, text[start:i]))
        start, label, source = i, lab, src
    out.append((label, source, text[start:]))
    return [(l, s, t) for l, s, t in out if t.strip()]


def _sections(agent, role, parts):
    # The real call trims each message (LLM.chat strips the joined text): do the same.
    parts = list(parts)
    if parts:
        parts[0] = (parts[0][0], parts[0][1], parts[0][2].lstrip())
        parts[-1] = (parts[-1][0], parts[-1][1], parts[-1][2].rstrip())
    return [{"role": role, "label": label, "source": source, "text": text,
             "tokens": agent.count_tokens_string(text)} for label, source, text in parts]


def _one(viewer):
    return viewer[0] if isinstance(viewer, (list, tuple)) and len(viewer) == 1 else None


def _scene_for_preview(gm, budget_prompts, gm_input="", viewer=None):
    """The scene as the next turn would send it, seen by `viewer` — without summarizing anything.
    Returns (text, note)."""
    agent = gm.agent
    scene = agent.read_active_scene()
    if gm_input.strip():                 # a real turn first adds your message to the scene
        scene += "\n\nGM : " + gm_input.strip() + "\n"
    try:
        from turns import _list, parse_collapsed_checkpoints, scene_rooms, trim_current
        tokens = sum(agent.count_tokens_string(m["content"]) for m in budget_prompts)
        room, most = scene_rooms(tokens)
        plan = gm.batcher.plan(strip_mechanics(scene, viewer, story_cut=_one(viewer)), room, most, parse_collapsed_checkpoints(scene))
        text = trim_current(plan.text, most, agent.count_tokens_string) if plan.critical else plan.text
    except Exception as e:                              # never let the preview break the page
        return strip_mechanics(scene, viewer, story_cut=_one(viewer)), f"Couldn't work out the trimmed scene ({e}); showing the whole file."
    if not plan.critical and (plan.collapse or plan.summarize):
        return text, (f"Checkpoint(s) {_list(plan.collapse + plan.summarize)} will be summarised before this turn (if the settings "
                      "allow it): the real prompt will be shorter.")
    if plan.critical:
        return text, ("The scene passes the critical threshold: before this turn, " + (
                      "its older parts will be summarised (unless the settings don't allow it). Shown here with the oldest lines left out."))
    if plan.summaries:
        return text, f"Checkpoint(s) {_list(n for n, _ in plan.summaries)}: sent as summaries."
    return text, ""


def custom(gm, p, who, options, waiting=(), question="", gm_input="", asks=(), extra=None):
    """A prompt of the ruleset, as it would be sent (also for the editor's preview of a draft)."""
    agent, gm.scene_note = gm.agent, ""
    secs = [{"role": r, "label": l, "source": s, "text": t, "tokens": agent.count_tokens_string(t)}
            for r, l, s, t in gm.prompt_sections(p, who, options, waiting, question, gm_input, asks=asks, extra=extra, look=True)]
    call = {"title": p["name"], "purpose": (f"{who} picks one of the options, with a short reason." if options is not None and p.get("why", True) else f"{who} picks one of the options." if options is not None else f"{who} comments on the last action.") + " Parts and text: Edit rules → Prompts.",
            "temperature": INTENT_TEMPERATURE if options is not None else DEFAULT_TEMPERATURE,
            "model": gm.decision_model() if options is not None else agent.model, "sections": secs, "tokens": sum(s["tokens"] for s in secs)}
    return {"name": who, "model": agent.model, "token_limit": DEFAULT_MODEL_TOKEN_LIMIT,
            "budget": int(DEFAULT_MODEL_TOKEN_LIMIT * CONTEXT_THRESHOLD), "critical": int(DEFAULT_MODEL_TOKEN_LIMIT * SCENE_CONTEXT_THRESHOLD), "mode": gm.current_submode, "gm_input": gm_input,
            "scene_note": gm.scene_note, "calls": [call], "no_action": NO_ACTION}


def _first_order(gm, name, gm_input):
    """What is asked of someone who has to give an order now: the prompts, as calls."""
    from orders import order_param
    from types import SimpleNamespace
    o = gm.order_action(name)
    action = gm.ruleset.actions[o["id"]]
    calls, target = [], (o["targets"] or [""])[0]
    if len(o["targets"]) > 1:
        p, opts = gm.order_target_options(name, action, o["targets"])
        c = custom(gm, p, name, opts, question=f"{action.name}: to whom?", gm_input=gm_input)["calls"][0]
        calls.append({**c, "purpose": f"{name} has to give an order: who gets it. Parts and text: Edit rules → Prompts."})
    p, opts = gm.order_what_options(name, action, target)
    c = custom(gm, p, name, opts, question=f"{action.name}: what does {target} do?", gm_input=gm_input, extra={"about": target},
               asks=gm.order_asks(action, target))["calls"][0]
    calls.append({**c, "purpose": f"{name} chooses the order" + (f" (shown for {target}; it's the one picked just before)" if calls else "")
                  + ". Parts and text: Edit rules → Prompts."})
    result = SimpleNamespace(tells=[(name, "<what the rules tell them, once the dice are thrown>")], action=action, target=target,
                             params={order_param(action): "<the order>"})
    return calls, result


def preview(gm, name, gm_input=""):
    agent = gm.agent
    if name not in agent.character_names:
        return {"error": f"{name} isn't at the table."}
    group = gm.current_submode == "group"
    rs = gm.ruleset
    if not group and gm.phase_choosing()[0]:         # the next thing is a decision: who goes next
        c = gm.phase_choice()
        return custom(gm, c["prompt"], c["who"], [(o["label"], o["lines"]) for o in c["options"]],
                      [(o["name"], o["lines"]) for o in c["waiting"]], "Who goes next?", gm_input)
    said = gm_input
    gm_input = gm_input if group else gm.with_orders(name, gm_input)
    use_mech = gm.mechanics and not group and rs.has_mechanics
    speaks_after = use_mech and gm.option("speak_after")
    told = None                                      # what they'd have "just done", for the words after the dice
    sheet_text = "" if group else gm.character_prompt_text(name)

    budget = gm._build_messages(scene_text="", user_input=gm_input, speaker_name=name,
                                character_sheet=sheet_text)
    import action_table
    reasons, reason_from = action_table.reasoning_of(gm, name) if use_mech else (True, "")
    if use_mech and reasons:
        ib, _ = gm.intent_messages(name, "", gm_input)
        count = lambda ms: sum(agent.count_tokens_string(m["content"]) for m in ms)  # noqa: E731
        if count(ib) > count(budget):
            budget = ib
    scene, scene_note = _scene_for_preview(gm, budget, gm_input, gm.scene_viewer(name, group))

    calls = []
    mode = gm.current_submode

    # Both calls share the same head (system prompt, then scene + character in the
    # user message), so their first sections are cut at the same headings.
    def shared_system_parts(text):
        return _split(text, [
            ("### Character Instructions\n", "Character instructions", "Prompts/character_instructions.md"),
            ("### Game rules\n", "Game rules", f"Rulesets/{rs.id}/rules.md"),
            ("### Submode Instructions\n", "Mode instructions", f"Prompts/submode/{mode}.md"),
        ], "System prompt", "Prompts/system.md")

    head_markers = [
        ("Here is the scene so far:\n", "Scene", "Scenes/Active (trimmed / summarized, rolls and pictures left out)"),
        ("### Scene state\n", "Scene state", "Scenes/Active/state.json (scene panel or /loc /here /fact …)"),
        (f"### Your character: {name}\n", "Character sheet", f"Characters/…/{name}.md (text)"),
        ("\n\n### Current stats (", "Current stats", "the sheet's frontmatter"),
        ("\n\n### What you remember\n", "Memories", "the sheet's frontmatter memory: (updated at each checkpoint)"),
    ]

    # ---- call 1: decide (structured), or the action table ----
    order = gm.carried_out(name) if use_mech else None
    if order:
        o = gm.phase_decided(name)
        calls.append({"title": "1 · Carry out the order (no LLM call)", "purpose":
                      f"{o['by']} ordered {name}: they do exactly that, nothing is asked.", "temperature": None, "sections": [{
                          "role": "table", "label": "The order", "source": "the action that gave it", "text": o["label"], "tokens": 0}]})
    elif use_mech and reasons and gm.order_action(name):
        calls, told = _first_order(gm, name, gm_input)
        for i, c in enumerate(calls, 1):
            c["title"] = f"{i} · {c['title']}"
    elif use_mech and not reasons:
        rows, notes = action_table.table(gm, name)
        text = action_table.table_text(rows, notes)
        calls.append({"title": "1 · Roll on the action table (no LLM call)", "purpose":
                      f"Reasoning is off for {name} ({reason_from}). "
                      + (lambda pk: f"AI package: {pk[0]['name']} ({pk[1]}). " if pk[0] else "No AI package. ")(
                          __import__("ai_packages").package_of(gm, name))
                      + "The game rolls one row, weighted; "
                      "call 2 acts it out. Only actions whose conditions hold right now are in it.",
                      "temperature": None, "sections": [{
                          "role": "table", "label": "Available now, with weights", "source":
                          "each action's weight (Edit rules → action → Weight), the ruleset's default and talk weights",
                          "text": text, "tokens": 0}]})
    elif use_mech:
        msgs, schema = gm.intent_messages(name, scene, gm_input)
        sys_parts = shared_system_parts(msgs[0]["content"])
        user_parts = _split(msgs[1]["content"], head_markers + [
            ("### Your decision\n", "Decision instructions", "player_turn.py (built in)"),
            ("### Actions available right now\n", "Actions offered", "the ruleset's actions whose conditions hold now (and that have something to aim at)"),
            ("\nThe GM says:\n", "GM input", "what you type"),
            (f"\n\nYou are {name}. ", "Turn instructions", "player_turn.py (built in)"),
        ], "Scene", "")
        sections = _sections(agent, "system", sys_parts) + _sections(agent, "user", user_parts)
        sections.append({"role": "format", "label": "Answer format (JSON schema)", "source": "built from the actions",
                         "text": json.dumps(schema, indent=2, ensure_ascii=False),
                         "tokens": agent.count_tokens_string(json.dumps(schema))})
        start = [h.get("action") for h in rs.turn_start
                 if not h.get("kinds") or rs.category_of(gm.state_for(name)) in h.get("kinds")]
        calls.append({"title": "1 · Decide what to do", "purpose":
                      "Picks one action and its target as JSON. Low temperature." +
                      (f" Before it, the game rolls: {', '.join(rs.actions[a].name for a in start if a in rs.actions)}." if start else ""),
                      "temperature": INTENT_TEMPERATURE, "model": gm.decision_model(), "sections": sections})

    # ---- call 2: speak ----
    if speaks_after:
        from types import SimpleNamespace
        told = told or SimpleNamespace(tells=[(name, "<what the rules tell them, once the dice are thrown>")], target="", params={},
                                       action=SimpleNamespace(name="<the decision from call 1>", params={}, raw={}, llm_params=dict))
        c = custom(gm, gm.custom_prompt("after_roll"), name, None, gm_input=said, extra=gm.after_words(name, told))["calls"][0]
        calls.append({**c, "title": f"{len(calls) + 1} · {c['title']}", "purpose":
                      "The dice are thrown first; then they tell what happened. Edit rules → Prompts (After the dice); "
                      "Options → Dice before words turns it off."})
        for c in calls:
            c["tokens"] = sum(s["tokens"] for s in c["sections"])
        return {"name": name, "model": agent.model, "token_limit": DEFAULT_MODEL_TOKEN_LIMIT,
                "budget": int(DEFAULT_MODEL_TOKEN_LIMIT * CONTEXT_THRESHOLD), "critical": int(DEFAULT_MODEL_TOKEN_LIMIT * SCENE_CONTEXT_THRESHOLD),
                "mode": mode, "gm_input": gm_input, "scene_note": scene_note, "calls": calls, "no_action": NO_ACTION}
    voice_input = gm_input
    if use_mech:
        voice_input = (f"{gm_input}\n\n(What you decided to do: <the {'decision' if reasons else 'row rolled'} from call 1>. Act it out in "
                       "character — words and attempted action only. Do not describe the result or any dice.)").strip()
    msgs = gm._build_messages(scene_text=scene, user_input=voice_input, speaker_name=name,
                              character_sheet=sheet_text)
    if group:
        sys_parts = [("Group prompt", f"Prompts/system.md + Prompts/submode/group.md", msgs[0]["content"])]
        speak_markers = [
            ("Here is the scene so far:\n", "Scene", "Scenes/Active (trimmed / summarized, rolls and pictures left out)"),
            ("### Scene state\n", "Scene state", "Scenes/Active/state.json (scene panel or /loc /here /fact …)"),
            ("The GM asks the group:\n", "GM input", "what you type"),
        ]
    else:
        sys_parts = shared_system_parts(msgs[0]["content"])
        speak_markers = head_markers + [
            (f"You are {name}. Respond only", "Turn instructions", "Prompt_Manager2000.py (built in)"),
            ("\nThe GM says:\n", "GM input", "what you type (+ the decision, when players roll)"),
            ("\nKeep your answer short", "Turn instructions", "Prompt_Manager2000.py (built in)"),
        ]
    user_parts = _split(msgs[-1]["content"], speak_markers, "Scene", "")
    calls.append({"title": ("2 · " if use_mech else "") + "Speak in character",
                  "purpose": "Writes what the character says and does. The decision from call 1 is "
                             "added to the GM input." if use_mech else "Writes what the character says and does.",
                  "temperature": DEFAULT_TEMPERATURE,
                  "sections": _sections(agent, "system", sys_parts) + _sections(agent, "user", user_parts)})

    for c in calls:
        c["tokens"] = sum(s["tokens"] for s in c["sections"])
    return {"name": name, "model": agent.model, "token_limit": DEFAULT_MODEL_TOKEN_LIMIT,
            "budget": int(DEFAULT_MODEL_TOKEN_LIMIT * CONTEXT_THRESHOLD), "critical": int(DEFAULT_MODEL_TOKEN_LIMIT * SCENE_CONTEXT_THRESHOLD),
            "mode": mode, "gm_input": gm_input, "scene_note": scene_note, "calls": calls,
            "no_action": NO_ACTION}
