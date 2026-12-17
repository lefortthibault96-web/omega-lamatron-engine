# turns.py — checkpoints: the scene is cut in parts, so older ones can be summarised (batch.py says which).
# A game turn (who acts, in a phase) is something else: phases.py.
import re
from pathlib import Path
from rich.console import Console
from config import (
    AUTO_SUMMARIZE,
    CONTEXT_THRESHOLD,
    FULL_CHECKPOINTS_TO_KEEP,
    SCENE_CONTEXT_THRESHOLD,
    SUMMARY_TEMPERATURE,
    DYNAMIC_SUMMARY_ALLOW_MID_CHECKPOINT,
    prompts_dir,
    DEFAULT_MODEL,
)
from utils import strip_mechanics

# Summary text when a checkpoint only holds private lines ("@Name" asides, or lines seen
# while part of the group was elsewhere): summaries are read by everyone.
NOTHING_SHARED = "(Nothing the whole group witnessed.)"


def _before_summarize(agent) -> bool:
    """Let each character remember a checkpoint before it gets summarized (memory.py).
    Returns True when the hook ran."""
    hook = getattr(agent, "before_summarize", None)
    if hook is None:
        return False
    hook()
    return True
from utils import (
    DEFAULT_MODEL_TOKEN_LIMIT,
    CHECKPOINT_HEADER_RE,
    SceneDocument,
    get_checkpoint_full_text,
    parse_collapsed_checkpoints,
    join_blocks,
)
from ollama import generate
from Prompt_Manager2000 import PromptManager


console = Console()
pm = PromptManager(prompts_dir)


# ---------------------------------------------------------
# LLM WRAPPER (unchanged)
# ---------------------------------------------------------
def llm_generate_for_summary(messages: list[dict]) -> str:
    """
    Calls the LLM for summarization using a fixed model and temperature.
    """
    model = DEFAULT_MODEL
    temperature = SUMMARY_TEMPERATURE

    system_prompt = "\n".join(
        msg["content"] for msg in messages if msg["role"] == "system"
    ).strip()
    user_prompt = "\n".join(
        msg["content"] for msg in messages if msg["role"] == "user"
    ).strip()

    resp = generate(
        model=model,
        prompt=user_prompt,
        system=system_prompt,
        options={"temperature": temperature, "num_ctx": DEFAULT_MODEL_TOKEN_LIMIT},
    )

    return resp["response"].strip()


# ---------------------------------------------------------
# CHECKPOINTS
# ---------------------------------------------------------
def scene_has_text(text: str) -> bool:
    """Anything in the scene besides empty headings?"""
    return any(l.strip() and not re.match(r"^#{1,3}\s*(Description|Checkpoint\b|Turn\b|Scene Summary)", l.strip()) for l in text.splitlines())


def ensure_current_checkpoint(scene_path: Path):
    """
    Ensures the scene has a "# Description" and at least one "# Checkpoint N".
    Returns the last checkpoint's number.
    """
    if not scene_path or not scene_path.exists():
        console.print("[red]No active scene file found.[/red]")
        return 0

    text = scene_path.read_text(encoding="utf-8")
    doc = SceneDocument(text, lambda x: 0)
    modified = False
    lines = text.splitlines()

    if not doc.description() and not re.search(r"(?mi)^#{1,3}\s*Description\b", text):     # (an empty one is fine)
        console.print("[cyan]No # Description found — creating one…[/cyan]")
        lines = ["# Description", "", ""] + lines
        modified = True
    if not doc.checkpoints:
        console.print("[cyan]No checkpoint found — creating # Checkpoint 1…[/cyan]")
        lines += ["", "# Checkpoint 1 (In Progress)", ""]
        modified = True
    if modified:
        scene_path.write_text("\n".join(lines), encoding="utf-8")
    return max((c["index"] for c in doc.checkpoints), default=1)


def next_checkpoint_header(text: str) -> str | None:
    """The heading that closes the checkpoint being played and opens the next one; None when
    nothing has happened in it yet."""
    doc = SceneDocument(text, lambda x: 0)
    now = doc.current_checkpoint()
    if now is None or not doc.full_checkpoint(now).strip():
        return None
    return f"# Checkpoint {max(c['index'] for c in doc.checkpoints) + 1} (In Progress)"


def close_older_checkpoints(scene_path, agent):
    """Only the last checkpoint is marked (In Progress)."""
    text = scene_path.read_text(encoding="utf-8")
    heads = list(re.finditer(r"(?mi)^(#{1,3}\s*(?:Checkpoint|Turn)\s+\d+)[ \t]*\(In Progress\)", text))
    for m in reversed(heads[:-1]):
        text = text[:m.start()] + m.group(1) + text[m.end():]
    if len(heads) > 1:
        write_scene(agent, scene_path, text)


# ---------------------------------------------------------
# WRITING THE SCENE FILE (not an append: summaries, numbering)
# ---------------------------------------------------------
def write_scene(agent, path, text):
    """Rewrite the scene file and tell the undo history, so earlier steps can still be undone."""
    before = path.read_bytes() if path.exists() else b""
    path.write_bytes(text.encode("utf-8"))      # (line ends as appended: the untouched lines stay the same bytes)
    journal = getattr(agent, "journal", None)
    if journal is not None:
        journal.rewrote(path, before, path.read_bytes())


# ---------------------------------------------------------
# THE SCENE FOR ONE PROMPT
# ---------------------------------------------------------
MAX_PASSES = 6             # at most this many rounds of summaries before a reply


def _one(viewer):
    """The one character a prompt is for (their latest rolls go in "The GM says", utils.what_happened)."""
    return viewer[0] if isinstance(viewer, (list, tuple)) and len(viewer) == 1 else None


def dynamic_summarize_scene(pm, batcher, agent, system_prompts=None, closing=False, viewer=None):
    """
    The scene as `viewer` (a name or a list of names, see utils.strip_mechanics; None = only what
    everyone saw) will read it. batch.py says what goes in, and when something has to be summarised
    first: that's done here, then it's looked at again, so the text returned always has the summaries
    just written. Returns (text, [(n, summary)], [(n, full)]).

    system_prompts: everything else the prompt holds (None: as long as the last one sent).
    closing: a checkpoint just closed: summaries may always be written. Else only when the settings allow
    it (AUTO_SUMMARIZE, DYNAMIC_SUMMARY_ALLOW_MID_CHECKPOINT).
    """
    if system_prompts is None:
        system_tokens = getattr(agent, "prompt_tokens", 0) or sum(agent.count_tokens_string(m["content"]) for m in pm.build_single_character_messages(
            system_prompt=pm.system_prompt(), character_instructions=pm.character_instructions(),
            submode_instructions=pm.submode("roleplay") or "", character_sheet="", speaker_name="unused", scene_text="", user_input=""))
    else:
        system_tokens = agent.prompt_tokens = sum(agent.count_tokens_string(m["content"]) for m in system_prompts)
    room, most = scene_rooms(system_tokens)
    may = closing or (AUTO_SUMMARIZE and DYNAMIC_SUMMARY_ALLOW_MID_CHECKPOINT)

    scene = agent.read_active_scene()
    for left in range(MAX_PASSES, -1, -1):
        plan = batcher.plan(strip_mechanics(scene, viewer, story_cut=_one(viewer)), room, most, parse_collapsed_checkpoints(scene))
        if not left or not may or not (plan.collapse or plan.summarize or plan.cut):
            break
        if plan.cost > room:
            console.print(f"[yellow]The prompt passes the {'critical' if plan.critical else 'context'} threshold "
                          f"({SCENE_CONTEXT_THRESHOLD if plan.critical else CONTEXT_THRESHOLD:g}): summarising.[/yellow]")
        if plan.cut:
            cut_checkpoint(agent, plan.cut)
        if plan.collapse:
            collapse_checkpoints(pm, batcher, agent, plan.collapse)
        for n in plan.summarize:
            summarize_checkpoint(agent, n)
        was, scene = scene, agent.read_active_scene()
        if scene == was:
            break                              # nothing could be shortened
    text = plan.text
    share = (system_tokens + plan.cost) / DEFAULT_MODEL_TOKEN_LIMIT
    print(f"[scene] summaries {[n for n, _ in plan.summaries]}, full {[n for n, _ in plan.fulls]}: {plan.cost} tokens "
          f"+ {system_tokens} for the rest of the prompt = {share:.0%} of the model's window (aim {CONTEXT_THRESHOLD:.0%}, critical {SCENE_CONTEXT_THRESHOLD:.0%})")
    if plan.critical:                          # summaries weren't enough (or aren't allowed): never past the window
        console.print("[yellow]The scene is too long for the model, summaries included: the oldest lines of the current "
                      "checkpoint are left out.[/yellow]")
        text = trim_current(text, most, agent.count_tokens_string)
    scrunch_check(agent)
    return text, plan.summaries, plan.fulls


def cut_checkpoint(agent, keep: int) -> bool:
    """The current checkpoint is too long: its start becomes a checkpoint of its own (to be summarised),
    and about the last `keep` tokens go on as the current one. Cut between paragraphs."""
    path = agent.get_active_scene_path()
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    heads = list(re.finditer(r"(?mi)^#{1,3}\s*(?:Checkpoint|Turn)[: ]+(\d+)[^\n]*\n", text))
    if not heads or SceneDocument(text, lambda t: 0).current_checkpoint() is None:
        return False
    start, end = heads[-1].end(), len(text)
    txn = getattr(getattr(agent, "journal", None), "current", None)
    if txn is not None and txn.scene_payloads:            # what is being played now stays together
        end = min(end, len(raw[:txn.scene_offset].decode("utf-8")))
    size, at = 0, None
    for m in reversed(list(re.finditer(r"\n[ \t\r]*\n\s*", text[start:]))):
        p = start + m.end()
        size = agent.count_tokens_string(strip_mechanics(text[p:]))
        if size > keep and at is not None:
            break
        if p <= end:
            at = p
    if at is None or agent.count_tokens_string(strip_mechanics(text[start:at])) < 400:
        return False                           # (too little to be worth a summary)
    head = re.sub(r"(?i)[ \t]*\(In Progress\)", "", text[heads[-1].start():start])
    console.print(f"[yellow]The start of Checkpoint {heads[-1].group(1)} becomes a checkpoint of its own.[/yellow]")
    write_scene(agent, path, text[:heads[-1].start()] + head + text[start:at] + f"# Checkpoint {int(heads[-1].group(1)) + 1} (In Progress)\n\n" + text[at:])
    return True


def _list(nums) -> str:
    return ", ".join(map(str, sorted(nums)))


REPLY_TOKENS = 800         # always kept free in the model's window for its answer
MIN_SCENE_TOKENS = 600     # the least scene a character can be given


def scene_rooms(system_tokens: int) -> tuple[int, int]:
    """(tokens the scene should stay within if possible, tokens it never gets more than), next to prompts of
    `system_tokens`: CONTEXT_THRESHOLD and SCENE_CONTEXT_THRESHOLD of the model's window."""
    window = DEFAULT_MODEL_TOKEN_LIMIT - REPLY_TOKENS
    if system_tokens + MIN_SCENE_TOKENS > window:
        raise ValueError(f"The prompts alone take {system_tokens} tokens; the model holds {DEFAULT_MODEL_TOKEN_LIMIT}, "
                         "answer included. Shorten the rules text or the character's sheet, or use a model with a longer context.")
    most = max(MIN_SCENE_TOKENS, min(window, int(DEFAULT_MODEL_TOKEN_LIMIT * SCENE_CONTEXT_THRESHOLD)) - system_tokens)
    return min(most, max(0, int(DEFAULT_MODEL_TOKEN_LIMIT * CONTEXT_THRESHOLD) - system_tokens)), most


def trim_current(text: str, budget: int, count) -> str:
    """Everything before the current checkpoint (the summaries) kept, and the newest lines of that one."""
    heads = list(re.finditer(r"(?m)^# Checkpoint \d+ \(In Progress\)\n", text))
    if not heads or budget - count(text[:heads[-1].end()]) < MIN_SCENE_TOKENS:
        return scene_tail(text, budget, count)
    head, lines = text[:heads[-1].end()], text[heads[-1].end():].splitlines()
    kept, room = [], budget - count(head) - 30
    for line in reversed(lines):
        room -= count(line) + 1
        if room < 0 and kept:
            break
        kept.append(line)
    return head + "(… the start of this checkpoint is left out …)\n" + "\n".join(reversed(kept)).strip()


def scene_tail(text: str, budget: int, count) -> str:
    """The newest lines of the scene that fit in `budget` tokens, with the description kept
    when it fits, and a note that the start was left out."""
    lines = text.splitlines()
    desc = ""
    m = re.search(r"(?ms)^# Description\s*\n(.*?)(?=^# |\Z)", text)
    if m and m.group(1).strip():
        desc = "# Description\n" + m.group(1).strip()
        if count(desc) > budget // 3:
            desc = ""
    room = budget - (count(desc) if desc else 0)
    kept = []
    for line in reversed(lines):
        if line.lstrip().startswith("# Description"):
            break
        cost = count(line) + 1
        if room - cost < 0 and kept:
            break
        kept.append(line)
        room -= cost
    kept.reverse()
    while kept and not kept[0].strip():
        kept.pop(0)
    body = "\n".join(kept).strip()
    return "\n\n".join(p for p in [desc, "(… the start of the scene is left out …)", body] if p)



# ---------------------------------------------------------
# ONE CHECKPOINT'S OWN SUMMARY
# ---------------------------------------------------------
def summarize_checkpoint(agent, num) -> bool:
    """Write "## Summary" for one checkpoint (its full text stays under "## Full Checkpoint")."""
    path = agent.get_active_scene_path()
    _before_summarize(agent)                  # (memories: they read the full text)
    text = path.read_text(encoding="utf-8")
    doc = SceneDocument(text, lambda t: 0)
    full = doc.full_checkpoint(num)
    if doc.summary(num) is not None or not full.strip():
        return False
    console.print(f"[cyan]→ Summarizing Checkpoint {num}…[/cyan]")
    # Shared lines only: a summary is read by every character, so nothing private may leak.
    shared = strip_mechanics(full)
    summary = llm_generate_for_summary(pm.build_checkpoint_summary_messages(shared, num)).strip() if shared.strip() else NOTHING_SHARED
    if not summary:
        console.print(f"[yellow]No summary came back for Checkpoint {num}: it stays in full.[/yellow]")
        return False
    out = []
    for line in text.splitlines():
        out.append(line)
        m = CHECKPOINT_HEADER_RE.match(line)
        if m and int(m.group(1)) == num:
            out += ["## Summary", summary, "", "## Full Checkpoint"]
    write_scene(agent, path, "\n".join(out) + "\n")
    console.print(f"[green]✓ Checkpoint {num} summarized.[/green]")
    return True


def summarize_finished_checkpoints(agent, keep: int = None):
    """A summary for every finished checkpoint that has none, except the last `keep` (default:
    FULL_CHECKPOINTS_TO_KEEP; 0 = all of them). The one being played isn't finished."""
    path = agent.get_active_scene_path()
    if not path or not path.exists():
        console.print("[red]Scene file not found.[/red]")
        return
    keep = max(0, int(FULL_CHECKPOINTS_TO_KEEP if keep is None else keep))
    doc = SceneDocument(path.read_text(encoding="utf-8"), lambda t: 0)
    done, gone = doc.finished_checkpoints(), doc.collapsed_checkpoints()
    for num in done[:len(done) - keep] if keep else done:
        if num not in gone:
            summarize_checkpoint(agent, num)


# ---------------------------------------------------------
# THE SCENE SUMMARY
# ---------------------------------------------------------
_STORY = r"(?ms)^#{1,3}\s*Scene Summary[^\n]*\n?(.*?)(?=^#{1,3}\s*(?:Checkpoint|Turn)[: ]+\d|\Z)"


def collapse_checkpoints(pm, batcher, agent, nums=None, threshold=None):
    """Move these checkpoints (None: every one that isn't yet) into the Scene Summary: what it already
    says stays, and they're added after it. Their text stays in the file; the characters no longer
    get it. Returns the scene's text."""
    _before_summarize(agent)          # memories only touch sheets, not the scene text
    path = agent.get_active_scene_path()
    scene = path.read_text(encoding="utf-8")
    doc = SceneDocument(scene, lambda t: 0)
    gone = doc.collapsed_checkpoints()
    todo = [g["index"] for g in doc.checkpoints if g["index"] not in gone and (nums is None or g["index"] in nums)
            and get_checkpoint_full_text(g).strip()]
    if not todo:
        console.print("[green]All checkpoints already collapsed.[/green]")
        return scene

    old = re.search(_STORY, scene)
    story, description = old.group(1).strip() if old else "", (doc.description() or "").strip()
    blocks = []
    for n in todo:
        shared = strip_mechanics(doc.full_checkpoint(n)).strip()      # shared lines only: no private leaks
        if shared:
            blocks.append(shared)
    if blocks and description and not story:
        blocks.insert(0, f"(Where it takes place: {description})")
    most = int(DEFAULT_MODEL_TOKEN_LIMIT * (SCENE_CONTEXT_THRESHOLD if threshold is None else threshold))
    most = max(400, most - agent.count_tokens_string(pm.summary_prompt()) - 200)
    pieces = batcher.pack(blocks, most)
    added = []
    for i, piece in enumerate(pieces, 1):
        console.print(f"[yellow]Requesting LLM summary… ({i}/{len(pieces)})[/yellow]")
        said = llm_generate_for_summary(pm.build_summary_messages(scene_text=piece)).strip()
        said = re.sub(r"(?im)^#.*summary.*$", "", said).strip()
        if not said:
            console.print("[yellow]No summary came back: the scene stays as it is.[/yellow]")
            return scene
        added.append(said)
    story = join_blocks(story, *added) or NOTHING_SHARED

    block = f"# Scene Summary (Collapsed: {','.join(map(str, sorted(gone | set(todo))))})\n{story}\n\n"
    rest = re.sub(_STORY, "", scene, count=1)
    first = re.search(r"(?mi)^#{1,3}\s*(?:Checkpoint|Turn)[: ]+\d", rest)
    at = first.start() if first else len(rest)
    write_scene(agent, path, rest[:at].rstrip() + ("\n\n" if rest[:at].strip() else "") + block + rest[at:])
    console.print(f"[bold green]Scene summary: checkpoints {_list(todo)} added.[/bold green]")
    return agent.read_active_scene()


def forget_summaries(agent):
    """Take every summary out of the scene file (the full texts stay), to write them again."""
    path = agent.get_active_scene_path()
    text = re.sub(_STORY, "", path.read_text(encoding="utf-8"), count=1)
    out, skip = [], False
    for line in text.splitlines():
        if re.match(r"^##\s*Summary\s*$", line, re.I):
            skip = True
        elif re.match(r"^##\s*Full (Checkpoint|Turn)\s*$", line, re.I):
            skip = False
        elif not skip or line.startswith("# "):
            skip = False
            out.append(line)
    write_scene(agent, path, "\n".join(out) + "\n")


# ---------------------------------------------------------
# NUMBERING
# ---------------------------------------------------------
def renumber_checkpoints(scene_path: Path, agent=None):
    """
    Number the checkpoints 1, 2, 3… (older scenes: "# Turn 3" becomes "# Checkpoint 3").
    - Keeps anything after the number on the header line (e.g. "(In Progress)").
    - Remaps the "Scene Summary (Collapsed: ...)" list to the new numbers, so
      removing an empty one doesn't make the wrong ones count as collapsed.
    """
    text = scene_path.read_text(encoding="utf-8")
    new_lines, new_num, mapping = [], 1, {}
    for line in text.splitlines():
        m = CHECKPOINT_HEADER_RE.match(line)
        if m:
            mapping.setdefault(int(m.group(1)), new_num)
            new_lines.append(f"# Checkpoint {new_num}{line[m.end():]}")
            new_num += 1
        else:
            new_lines.append("## Full Checkpoint" if re.match(r"^##\s*Full Turn\s*$", line, re.I) else line)
    new_text = "\n".join(new_lines) + ("\n" if text.endswith("\n") else "")

    old_collapsed = parse_collapsed_checkpoints(new_text)
    if old_collapsed:
        new_list = ",".join(str(n) for n in sorted(mapping[n] for n in old_collapsed if n in mapping))
        new_text = re.sub(
            r"(?m)^(#{1,3}\s*Scene Summary\s*\(Collapsed:)\s*[0-9,\s\-]*\)",
            lambda _m: f"{_m.group(1)} {new_list})",
            new_text,
            count=1,
        )
    if new_text != text:
        write_scene(agent, scene_path, new_text)
    return new_num - 1


# ---------------------------------------------------------
# MIGHTY SCRUNCH - SCRUNCH SMASH !
# ---------------------------------------------------------

def scrunch_check(agent):
    """
    Non-destructive: warn if the Scene Summary exceeds warn_percent of usable context.
    usable context = DEFAULT_MODEL_TOKEN_LIMIT * CONTEXT_THRESHOLD
    """
    warn_percent=0.2
    scene_path = agent.get_active_scene_path()
    if not scene_path or not scene_path.exists():
        return 0

    text = agent.read_active_scene()

    # Detect the Scene Summary block
    match = re.search(
        _STORY,
        text
    )

    if not match:
        return 0

    summary_block = match.group(0).strip()
    summary_tokens = agent.count_tokens_string(summary_block)

    # Compute usable token budget
    max_context = DEFAULT_MODEL_TOKEN_LIMIT
    usable_tokens = max_context * CONTEXT_THRESHOLD

    # Warn threshold based on a percentage of usable context
    warn_threshold = usable_tokens * warn_percent

    if summary_tokens > warn_threshold:
        console.print(
            f"[yellow]⚠ Scene Summary is {summary_tokens} tokens "
            f"({summary_tokens / usable_tokens:.1%} of usable context).[/yellow]"
        )
        console.print(
            "[yellow]Use /scrunch to compress it and free room for more of the scene.[/yellow]"
        )

    return summary_tokens

def scrunch(agent, pm):
    """
    Compress Scene Summary ONLY when explicitly requested.
    Replaces the Scene Summary block with a shorter version.
    """

    scene_path = agent.get_active_scene_path()
    if not scene_path or not scene_path.exists():
        console.print("[red]No active scene to scrunch.[/red]")
        return

    text = agent.read_active_scene()

    # Find scene summary block
    match = re.search(
        _STORY,
        text
    )

    if not match:
        console.print("[yellow]No Scene Summary block found.[/yellow]")
        return

    block = match.group(0).strip()
    tokens_before = agent.count_tokens_string(block)

    console.print(f"[cyan]Scrunching Scene Summary ({tokens_before} tokens)…[/cyan]")

    # Summarize the summary
    messages = pm.build_summary_messages(
        scene_text=strip_mechanics(block),
        prior_summary_text=""
    )
    new_summary_text = llm_generate_for_summary(messages).strip()

    # Preserve Scene Summary header
    first_line = block.splitlines()[0]
    header = first_line if "Scene Summary" in first_line else "# Scene Summary"

    # Rebuild the block
    new_block = f"{header}\n{new_summary_text}\n"

    updated = (
        text[:match.start()] +
        new_block +
        "\n" +
        text[match.end():]
    )

    write_scene(agent, scene_path, updated)

    tokens_after = agent.count_tokens_string(new_block)

    console.print(
        f"[green]✔ Scrunch complete — new summary is {tokens_after} tokens.[/green]"
    )

    return tokens_after