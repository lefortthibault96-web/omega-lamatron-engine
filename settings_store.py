"""The Settings page: the values in config.py that have no other place in the web UI.

Saving rewrites just the value of each changed line in config.py (comments and layout stay),
keeps the previous file as config.py.bak, and applies the new values to the running game
where it can: most are read when they're used, a few only at start (restart=True).
Left out on purpose: ACTIVE_RULESET (the ruleset picker, remembered in session.json),
MECHANICS_ENABLED ("Players roll" in the header), HELP_LINES and the vault folders.
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent / "config.py"


class SettingsError(ValueError):
    pass


# name, section, label, help, kind, extra
#   kind: text | model | int | float | bool | choice | sizes
#   extra: {min, max, choices, restart, default, empty (label for ""), add_after + comment (a line
#           config.py may not have yet: written after that setting on the first save)}
SETTINGS = [
    # --- the model
    ("DEFAULT_MODEL", "Model", "Roleplay model",
     "The Ollama model that plays the characters: what they say and do, summaries, memories, map drafts, picture prompts.",
     "model", {"restart": True}),
    ("DECISION_MODEL", "Model", "Decision model",
     "For the reasoning call that picks an action and its target (JSON, low temperature): a smaller instruction model works well.",
     "model", {"default": "", "empty": "same as the roleplay model",
               "add_after": "DEFAULT_MODEL",
               "comment": "model for the decision call (picks the action); \"\" = same as DEFAULT_MODEL"}),
    ("FALLBACK_CONTEXT_LENGTH", "Model", "Context length if unknown",
     "Tokens, used when Ollama can't say how long the model's context is.", "int", {"min": 512, "restart": True}),
    ("DEFAULT_TEMPERATURE", "Model", "Character temperature", "How creative characters may be when they speak.",
     "float", {"min": 0, "max": 2}),
    ("INTENT_TEMPERATURE", "Model", "Decision temperature",
     "For the reasoning call that picks an action. Keep it low: it has to follow the rules.", "float", {"min": 0, "max": 2}),
    ("DECISION_TRIES", "Model", "Tries per decision",
     "When a choice (action, order, who goes next) can't be used, it's written to Logs/unusable_answers.md and asked again, up to this many times in all. Then the turn stops and nothing is done.",
     "int", {"min": 1, "max": 20, "default": 3, "add_after": "INTENT_TEMPERATURE",
             "comment": "how many times a choice is asked before the turn stops (unusable answers: Logs/unusable_answers.md)"}),
    ("SUMMARY_TEMPERATURE", "Model", "Summary temperature",
     "For summaries, memories and map drafts. Lower than the character temperature works best.", "float", {"min": 0, "max": 2}),
    ("MAX_REPLY_SENTENCES", "Model", "Reply length cap",
     "Cut a character's reply after this many sentences (0 = no limit).", "int", {"min": 0}),
    # --- context and summaries
    ("CONTEXT_THRESHOLD", "Context and summaries", "Context threshold",
     "Share of the model's context (0–1) where a whole prompt stays if possible: past it, finished checkpoints are sent as summaries, and new summaries are written if needed, within the three numbers below. If that isn't enough it goes past it, and nothing is cut.", "float", {"min": 0.05, "max": 1}),
    ("SCENE_CONTEXT_THRESHOLD", "Context and summaries", "Critical threshold",
     "Share of the model's context (0–1) a prompt never passes: there, the checkpoints kept in full and the start of the current one are summarised too, and as a last resort the oldest lines are left out. Keep it above the context threshold and under 1 (the answer needs room).", "float", {"min": 0.05, "max": 1}),
    ("AUTO_SUMMARIZE", "Context and summaries", "Summarise automatically",
     "Past a threshold, write new summaries on its own. Off: only at a new checkpoint, or with Summarise.", "bool", {}),
    ("DYNAMIC_SUMMARY_ALLOW_MID_CHECKPOINT", "Context and summaries", "Summarise mid-checkpoint",
     "On: past a threshold, summaries are written right away, in the middle of a checkpoint. Off: only at the next checkpoint (past the critical one, the oldest lines are left out until then).", "bool", {}),
    ("FULL_CHECKPOINTS_TO_KEEP", "Context and summaries", "Full checkpoints kept",
     "The last finished checkpoints always sent in full. 0: every finished one is summarised, and sent in full only when there's room. The current one is always in full and isn't counted.", "int", {"min": 0}),
    ("MIN_SUMMARY_CHECKPOINTS_TO_KEEP", "Context and summaries", "Summarised checkpoints kept (at least)", "Older ones, each with its own summary, that stay out of the Scene Summary even when room is short.", "int", {"min": 0}),
    ("MAX_SUMMARY_CHECKPOINTS_TO_KEEP", "Context and summaries", "Summarised checkpoints kept (at most)", "Past this, the oldest go into the Scene Summary (as many as needed).", "int", {"min": 0}),
    # --- the game
    ("UNDO_DEPTH", "Game", "Undo steps", "How many turns or edits Undo can go back.", "int", {"min": 1, "restart": True}),
    ("MAX_FACTS", "Game", "Known facts kept",
     "Facts in the scene state; past this the oldest unpinned one is dropped.", "int", {"min": 1}),
    ("STRICT_TARGETS", "Game", "Characters may only target",
     "Who characters may aim actions at.", "choice",
     {"choices": [("auto", "what the scene lists, once you list extras or things"), (True, "only what the scene lists"),
                  (False, "anyone")]}),
    ("MEMORY_SLOTS", "Game", "Memories per character", "Kept during a scene (0 = memory off).", "int", {"min": 0}),
    ("MEMORY_NEW_PER_CHECKPOINT", "Game", "New memories per checkpoint", "At most this many new or changed memories per character.",
     "int", {"min": 1}),
    ("MEMORY_INCLUDE_COPIES", "Game", "Copies keep memories",
     "Spawned copies (Goblin 1, Goblin 2…) keep memories too: one more call each.", "bool", {}),
    # --- pictures
    ("IMAGE_API_URL", "Pictures (Forge)", "Forge address", "Stable Diffusion WebUI Forge, started with --api.", "text", {}),
    ("IMAGE_CHECKPOINT", "Pictures (Forge)", "Checkpoint", "Empty: whatever model Forge has selected.", "text", {}),
    ("IMAGE_PROMPT_PREFIX", "Pictures (Forge)", "Prompt prefix", "Always first in the picture prompt.", "text", {"wide": True}),
    ("IMAGE_STYLE", "Pictures (Forge)", "Style", "Right after the prefix (empty for none).", "text", {}),
    ("IMAGE_NEGATIVE_BASE", "Pictures (Forge)", "Negative prompt", "", "text", {"wide": True}),
    ("IMAGE_STEPS", "Pictures (Forge)", "Steps", "", "int", {"min": 1, "max": 150}),
    ("IMAGE_CFG", "Pictures (Forge)", "CFG", "Lightning models: between 1.5 and 3.", "float", {"min": 0, "max": 30}),
    ("IMAGE_SAMPLER", "Pictures (Forge)", "Sampler", "", "text", {}),
    ("IMAGE_SCHEDULER", "Pictures (Forge)", "Scheduler", "", "text", {}),
    ("IMAGE_SIZES", "Pictures (Forge)", "Sizes", "Width × height for each shape.", "sizes", {}),
    ("IMAGE_FREE_VRAM", "Pictures (Forge)", "Free video memory",
     "Unload the LLM before drawing and Forge's model after (needed on small GPUs).", "bool", {}),
    ("IMAGE_PROMPT_TEMPERATURE", "Pictures (Forge)", "Picture prompt temperature", "", "float", {"min": 0, "max": 2}),
    ("IMAGE_TIMEOUT", "Pictures (Forge)", "Timeout", "Seconds to wait for one picture.", "int", {"min": 10}),
]
BY_NAME = {s[0]: s for s in SETTINGS}
SHAPES = ("wide", "tall", "square")


def _config_module():
    import config
    return config


def current() -> dict:
    cfg = _config_module()
    return {name: _jsonable(getattr(cfg, name, BY_NAME[name][5].get("default"))) for name in BY_NAME}


def _jsonable(v):
    if isinstance(v, dict):
        return {k: list(x) if isinstance(x, tuple) else x for k, x in v.items()}
    return v


def short_name(name: str) -> str:
    """Ollama lists "model:latest"; "model" alone means the same model (that's how config.py writes it)."""
    name = str(name).strip()
    return name[:-len(":latest")] if name.endswith(":latest") else name


def ollama_models() -> list[str] | None:
    """Models installed in Ollama, sorted (":latest" left off); None when Ollama can't be asked."""
    try:
        import ollama
        res = ollama.Client(host="http://localhost:11434").list()
        items = res.get("models") if isinstance(res, dict) else getattr(res, "models", None)
        names = []
        for m in items or []:
            n = (m.get("model") or m.get("name")) if isinstance(m, dict) else (getattr(m, "model", None) or getattr(m, "name", None))
            if n:
                names.append(short_name(n))
        if names:
            return sorted(set(names), key=str.lower)
    except Exception:
        pass
    try:                                                  # the command line, if the client can't
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=4)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode:
        return None
    return sorted({short_name(line.split()[0]) for line in out.stdout.splitlines()[1:] if line.strip()}, key=str.lower)


def describe() -> dict:
    vals = current()
    items = []
    for name, section, label, help_text, kind, extra in SETTINGS:
        e = dict(extra)
        if "choices" in e:
            e["choices"] = [[json.dumps(v), text] for v, text in e["choices"]]
        items.append({"name": name, "section": section, "label": label, "help": help_text, "kind": kind,
                      "value": vals[name], **e})
    return {"settings": items, "models": ollama_models(), "file": str(CONFIG_PATH)}


# ----------------------------------------------------------------------
# Checking values
# ----------------------------------------------------------------------
def clean(name, value):
    """The Python value to store for `name`. Raises SettingsError."""
    if name not in BY_NAME:
        raise SettingsError(f"{name} can't be set here.")
    _, _, label, _, kind, extra = BY_NAME[name]
    if kind == "bool":
        if not isinstance(value, bool):
            raise SettingsError(f"{label}: on or off.")
        return value
    if kind in ("text", "model"):
        if not isinstance(value, str) or "\n" in value:
            raise SettingsError(f"{label}: one line of text.")
        value = value.strip()
        if name in ("DEFAULT_MODEL", "IMAGE_API_URL") and not value:
            raise SettingsError(f"{label} can't be empty.")
        return value
    if kind in ("int", "float"):
        if isinstance(value, bool):
            raise SettingsError(f"{label}: a number.")
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise SettingsError(f"{label}: a number.") from None
        if kind == "int":
            if num != int(num):
                raise SettingsError(f"{label}: a whole number.")
            num = int(num)
        if "min" in extra and num < extra["min"]:
            raise SettingsError(f"{label}: at least {extra['min']}.")
        if "max" in extra and num > extra["max"]:
            raise SettingsError(f"{label}: at most {extra['max']}.")
        return num
    if kind == "choice":
        if isinstance(value, str):                         # the page sends them as JSON: "\"auto\"", "true"
            try:
                value = json.loads(value)
            except ValueError:
                pass
        for allowed, _ in extra["choices"]:
            if type(allowed) is type(value) and allowed == value:
                return allowed
        raise SettingsError(f"{label}: one of the choices.")
    if kind == "sizes":
        if not isinstance(value, dict) or set(value) != set(SHAPES):
            raise SettingsError(f"{label}: wide, tall and square.")
        out = {}
        for shape in SHAPES:
            pair = value[shape]
            try:
                w, h = (int(pair[0]), int(pair[1]))
            except (TypeError, ValueError, IndexError):
                raise SettingsError(f"{label}: {shape} needs a width and a height.") from None
            if not (64 <= w <= 4096 and 64 <= h <= 4096) or w % 8 or h % 8:
                raise SettingsError(f"{label}: {shape} must be 64–4096 pixels, in steps of 8.")
            out[shape] = (w, h)
        return out
    raise SettingsError(f"{label}: unknown kind {kind}.")


def _literal(v) -> str:
    """Python source for a value, the way config.py writes them."""
    if isinstance(v, bool) or v is None:
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)          # double quotes, like the rest of config.py
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, dict):
        return "{" + ", ".join(f"{json.dumps(k)}: ({w}, {h})" for k, (w, h) in v.items()) + "}"
    raise SettingsError(f"Can't write {v!r}.")


# ----------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------
def save(values: dict) -> dict:
    """Write the changed values into config.py and apply them. Returns {changed, restart}."""
    if not isinstance(values, dict):
        raise SettingsError("Nothing to save.")
    cfg = _config_module()
    new = {}
    for name, value in values.items():
        v = clean(name, value)
        if v != getattr(cfg, name, BY_NAME[name][5].get("default")):
            new[name] = v
    if not new:
        return {"changed": [], "restart": []}
    src = CONFIG_PATH.read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    spots, inserted = {}, set()
    for node in ast.parse(src).body:          # where each value sits (top-level, one line)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if (name in new or name in {BY_NAME[n][5].get("add_after") for n in new}) \
                    and node.value.lineno == node.value.end_lineno:
                spots[name] = (node.value.lineno - 1, node.value.col_offset, node.value.end_col_offset)
    for name in [n for n in new if n not in spots and BY_NAME[n][5].get("add_after") in spots]:
        i = spots[BY_NAME[name][5]["add_after"]][0]           # a setting config.py doesn't have yet
        line = f"{name} = {_literal(new[name])}"
        comment = BY_NAME[name][5].get("comment")
        lines.insert(i + 1, f"{line.ljust(39)} # {comment}\n" if comment else line + "\n")
        spots = {n: ((j + 1 if j > i else j), a, b) for n, (j, a, b) in spots.items()}   # lines below moved down
        inserted.add(name)
    missing = [n for n in new if n not in spots and n not in inserted]
    if missing:
        raise SettingsError("Can't find these in config.py (or they span several lines): " + ", ".join(missing))
    for name, (i, a, b) in spots.items():
        if name not in new:
            continue                         # only found as an anchor for an added line
        raw = lines[i].encode("utf-8")       # ast offsets are in bytes
        lines[i] = (raw[:a] + _literal(new[name]).encode("utf-8") + raw[b:]).decode("utf-8")
    text = "".join(lines)
    ast.parse(text)                          # still valid Python
    CONFIG_PATH.with_name("config.py.bak").write_text(src, encoding="utf-8")
    tmp = CONFIG_PATH.with_name("config.py.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(CONFIG_PATH)
    apply(new)
    return {"changed": sorted(new), "restart": sorted(n for n in new if BY_NAME[n][5].get("restart"))}


def apply(new: dict):
    """The running game reads most values from its modules' copies (from config import X): update them all."""
    here = CONFIG_PATH.parent
    cfg = _config_module()
    for name, v in new.items():
        setattr(cfg, name, v)                # also the ones config.py just got
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        try:
            if Path(f).resolve().parent != here:
                continue
        except OSError:
            continue
        for name, v in new.items():
            if name in vars(mod):
                setattr(mod, name, v)
