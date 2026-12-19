# utils.py — Consolidated utility module for Lamatron
# Contains filesystem, markdown parsing, checkpoint utilities,
# scene inspection helpers, token helpers, and shared regex patterns.

from pathlib import Path
import subprocess
import re
from rich.console import Console
from config import DEFAULT_MODEL, SCENE_CONTEXT_THRESHOLD, FALLBACK_CONTEXT_LENGTH

console = Console()

# ---------------------------------------------------------
# GLOBAL REGEX PATTERNS
# ---------------------------------------------------------
# "# Checkpoint 3 (In Progress)". Scenes from before they had that name say "# Turn 3": read the same,
# and renamed the next time the scene is renumbered.
CHECKPOINT_HEADER_RE = re.compile(r"^#{1,3}\s*(?:Checkpoint|Turn)[: ]+(\d+)", re.I)
FULL_HEADERS = ("full checkpoint", "full turn")
SCENE_SUMMARY_RE = re.compile(
    r"^#{1,3}\s*Scene Summary\s*\(Collapsed:\s*([0-9,\s\-]+)\)",
    re.M
)
CHECKPOINT_IN_PROGRESS_RE = re.compile(
    r"(?msi)^#{1,3}\s*(?:Checkpoint|Turn)\s+\d+\s*\(In Progress\)"
)


# ---------------------------------------------------------
# PATH HELPERS
# ---------------------------------------------------------
def safe_resolve(vault_root: Path, relative_path: str) -> Path:
    """
    Resolve a path inside the vault_root safely.
    Prevents directory traversal attacks.
    """
    candidate = (vault_root / relative_path).resolve()
    vault_root_res = vault_root.resolve()

    if not str(candidate).startswith(str(vault_root_res)):
        raise ValueError(f"Illegal path escape attempt: {relative_path}")

    return candidate


def read_vault_file(vault_root: Path, rel_path: str) -> str:
    """
    Reads text from a vault file using safe_resolve.
    Returns empty string if file does not exist.
    """
    p = safe_resolve(vault_root, rel_path)

    if not p.exists():
        return ""

    p.parent.mkdir(parents=True, exist_ok=True)
    return p.read_text(encoding="utf-8")


def write_vault_file(vault_root: Path, rel_path: str, text: str):
    """
    Safe write using the vault root.
    Creates parent directories automatically.
    """
    p = safe_resolve(vault_root, rel_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


# ---------------------------------------------------------
# MODEL TOKEN LIMIT HELPERS
# ---------------------------------------------------------
def get_model_token_limit(model_name: str) -> int:
    """
    Queries Ollama CLI `show` to get the model's context length (token limit).
    Returns FALLBACK_CONTEXT_LENGTH if CLI is missing or model info cannot be parsed.
    """
    # Only append ":latest" when the name has no tag (e.g. "dolphin3:8b" stays as-is)
    tagged_name = model_name if ":" in model_name.split("/")[-1] else f"{model_name}:latest"
    try:
        result = subprocess.run(
            ["ollama", "show", tagged_name],
            capture_output=True,
            text=True,
            check=True
        )

        match = re.search(r"context length\s+(\d+)", result.stdout)
        if match:
            return int(match.group(1))
        else:
            console.print(
                f"[yellow][warning] Could not parse context length for {tagged_name}, "
                f"using fallback {FALLBACK_CONTEXT_LENGTH}[/yellow]"
            )
            return FALLBACK_CONTEXT_LENGTH

    except Exception as e:
        console.print(
            f"[yellow][warning] Could not get token limit for {tagged_name}: {e} — "
            f"using fallback {FALLBACK_CONTEXT_LENGTH}[/yellow]"
        )
        return FALLBACK_CONTEXT_LENGTH


DEFAULT_MODEL_TOKEN_LIMIT = get_model_token_limit(DEFAULT_MODEL)
console.print(
    f"[bold cyan]Token limit for {DEFAULT_MODEL}: {DEFAULT_MODEL_TOKEN_LIMIT}[/bold cyan]"
)


def check_context_usage(tokens_used: int, max_tokens: int):
    """
    Prints a warning if tokens_used passes the critical SCENE_CONTEXT_THRESHOLD.
    """
    if max_tokens is None:
        return

    usage_ratio = tokens_used / max_tokens

    if usage_ratio >= SCENE_CONTEXT_THRESHOLD:
        percent = round(usage_ratio * 100, 1)
        console.print(
            f"[bold red]WARNING: {percent}% of context used[/bold red]"
        )


# ---------------------------------------------------------
# GENERAL TOKEN HELPERS
# ---------------------------------------------------------
def count_tokens_for_text_blocks(token_fn, *blocks):
    """
    Sum token counts for multiple text blocks using agent.count_tokens_string.
    """
    return sum(token_fn(b) for b in blocks if b)


def join_blocks(*blocks):
    """
    Join non-empty text blocks with double newlines.
    """
    return "\n\n".join(b for b in blocks if b).strip()


# ---------------------------------------------------------
# MARKDOWN PARSING
# ---------------------------------------------------------
def parse_sections(text, token_counter):
    """
    Parses text into sections of:
      - level (#=1, ##=2, etc.)
      - header
      - lines
      - text
      - tokens (via token_counter)
      - id (index number)
    """
    lines = text.splitlines()
    sections = []
    current = None
    header_re = re.compile(r"^(#+)\s+(.*)$")

    for line in lines:
        m = header_re.match(line.strip())
        if m:
            if current:
                current["text"] = "\n".join(current["lines"])
                current["tokens"] = token_counter(current["text"])
                sections.append(current)

            current = {
                "level": len(m.group(1)),
                "header": m.group(2).strip(),
                "lines": []
            }
        else:
            if current:
                # FIX: keep raw body lines!
                current["lines"].append(line.rstrip())
            else:
                # ignore text before first header
                continue

    if current:
        current["text"] = "\n".join(current["lines"])
        current["tokens"] = token_counter(current["text"])
        sections.append(current)

    for i, sec in enumerate(sections):
        sec["id"] = i

    return sections


def extract_groups(sections, header_regex=r"^(?:Checkpoint|Turn)[: ]+(\d+)", ignore_case=True):
    """
    Group sections by a header pattern (default: Checkpoint X).
    Returns a list of:
        { index: its number, sections: [section objects] }
    """
    flags = re.IGNORECASE if ignore_case else 0
    group_re = re.compile(header_regex, flags)

    groups = []
    current = None

    for sec in sections:
        header = sec.get("header")
        m = group_re.match(header) if header else None

        if m:
            if current:
                groups.append(current)
            current = {"index": int(m.group(1)), "sections": []}

        if current:
            current["sections"].append(sec)

    if current:
        groups.append(current)

    return groups


# ---------------------------------------------------------
# SCENE CONTENT HELPERS
# ---------------------------------------------------------
def extract_description(sections):
    """
    Returns the raw description text if a # Description block exists.
    """
    for sec in sections:
        if (sec["header"] or "").lower() == "description":
            return sec["text"]
    return ""


def get_checkpoint_full_text(group):
    """
    Returns the 'Full Checkpoint' text if present, else concatenation of all section texts.
    """
    for sec in group["sections"]:
        if (sec.get("header") or "").lower() in FULL_HEADERS:
            return sec["text"]
    return "\n".join(sec["text"] for sec in group["sections"])


def get_checkpoint_summary_text(group):
    """
    Retrieve a checkpoint's Summary text if present.
    """
    for sec in group["sections"]:
        if (sec.get("header") or "").lower() == "summary":
            return sec["text"]
    return None


def has_checkpoint_in_progress(scene_text: str) -> bool:
    """
    Detect if any checkpoint is currently marked (In Progress).
    """
    return bool(CHECKPOINT_IN_PROGRESS_RE.search(scene_text))


def parse_collapsed_checkpoints(scene_text: str) -> set:
    """
    Parse collapsed checkpoints from a Scene Summary (Collapsed: ...).
    Returns a set of integers.
    """
    m = SCENE_SUMMARY_RE.search(scene_text)
    collapsed = set()
    if m and m.group(1):
        for part in m.group(1).split(","):
            part = part.strip()
            if "-" in part:
                a, b = map(int, part.split("-"))
                collapsed.update(range(a, b + 1))
            else:
                collapsed.add(int(part))
    return collapsed


# ---------------------------------------------------------
# CHECKPOINT CLEANING UTILITIES
# ---------------------------------------------------------
def remove_empty_checkpoints(lines):
    """
    Remove empty Checkpoint blocks. Returns the modified line list.
    """
    positions = [
        (i, int(m.group(1))) for i, line in enumerate(lines)
        if (m := CHECKPOINT_HEADER_RE.match(line))
    ]
    to_delete = []
    for idx, (line_idx, num) in enumerate(positions):
        next_idx = positions[idx + 1][0] if idx + 1 < len(positions) else len(lines)
        if all(not l.strip() or CHECKPOINT_HEADER_RE.match(l) or re.match(r"^##\s*(Summary|Full)\b", l.strip(), re.I)
               for l in lines[line_idx:next_idx]):
            console.print(f"[yellow]Removed empty Checkpoint {num}[/yellow]")
            to_delete.append((line_idx, next_idx))
    for start, end in reversed(to_delete):
        del lines[start:end]
    return lines


# ---------------------------------------------------------
# SCENE DOCUMENT WRAPPER (OBJECT-ORIENTED UTILITY)
# ---------------------------------------------------------
class SceneDocument:
    """
    A high-level parser for scene text: sections, checkpoints, their summaries and full texts,
    and which ones the Scene Summary already covers.
    """

    def __init__(self, text, token_fn):
        self.text = text
        self.sections = parse_sections(text, token_fn)
        self.checkpoints = extract_groups(self.sections)

    def description(self):
        return extract_description(self.sections)

    def full_checkpoint(self, idx):
        for group in self.checkpoints:
            if group["index"] == idx:
                return get_checkpoint_full_text(group)
        return ""

    def summary(self, idx):
        for group in self.checkpoints:
            if group["index"] == idx:
                return get_checkpoint_summary_text(group)
        return None

    def collapsed_checkpoints(self):
        return parse_collapsed_checkpoints(self.text)

    def has_checkpoint_in_progress(self):
        return has_checkpoint_in_progress(self.text)

    def current_checkpoint(self):
        """The number of the one being played: the last, unless it was closed (it has a summary)."""
        if not self.checkpoints:
            return None
        last = self.checkpoints[-1]
        heads = {(s.get("header") or "").lower() for s in last["sections"]}
        if heads & {"summary", *FULL_HEADERS} or last["index"] in self.collapsed_checkpoints():
            return None
        return last["index"]

    def finished_checkpoints(self):
        """The numbers of the closed ones that hold some text, oldest first."""
        now = self.current_checkpoint()
        return [g["index"] for g in self.checkpoints if g["index"] != now and get_checkpoint_full_text(g).strip()]


# ---------------------------------------------------------
# What the LLM reads of the scene: narration only
# ---------------------------------------------------------
_EMBED = re.compile(r"^\s*!\[\[[^\]]*\]\]\s*$")
_UNDO_NOTE = re.compile(r"^\s*\*\[GM undid: .*\]\*\s*$")


# ---------------------------------------------------------
# Who saw a line: "%%seen: Jane, Night guard%%" at its end
# ---------------------------------------------------------
# Added only while someone at the table is out of the scene (or for "@Name"
# private lines). Obsidian hides %%comments%% in reading view. A line without
# the mark was seen by everyone.
SEEN_ALL = "*"     # viewer for GM-side uses (pictures): every line, marks removed
_SEEN = re.compile(r"\s*%%seen:\s*(.*?)%%\s*$")
_UNMARKED = re.compile(r"^(#|🎲|🖼|!\[\[|\*\[GM undid|\s)")   # headings, rolls, pictures, notes, effect lines


def seen_by(line: str):
    """Names in the line's seen mark, or None when everyone saw it."""
    m = _SEEN.search(line)
    if not m:
        return None
    return [n.strip() for n in m.group(1).split(",") if n.strip()]


def strip_seen(line: str) -> str:
    return _SEEN.sub("", line)


def mark_seen(text: str, names) -> str:
    """Add the seen mark to every story line of `text` (rolls, pictures and headings stay as they are)."""
    names = [n for n in (names or []) if n]
    if not names:
        return text
    tag = f" %%seen: {', '.join(names)}%%"
    out = []
    for line in text.split("\n"):
        if line.strip() and not _UNMARKED.match(line) and not _SEEN.search(line):
            line = line.rstrip() + tag
        out.append(line)
    return "\n".join(out)


# Which rule wrote a line: "%%from: phase:parley%%" (the web UI links it to Edit rules). Like the seen
# mark, it never reaches the LLM and Obsidian hides it.
_FROM = re.compile(r"\s*%%from:\s*[^%]*%%")


def mark_from(text: str, src: str) -> str:
    """Add the from mark to every story line of `text` (before any seen mark)."""
    if not src:
        return text
    tag = f" %%from: {src}%%"
    return "\n".join(line.rstrip() + tag if line.strip() and not _UNMARKED.match(line) and not _FROM.search(line) else line
                     for line in text.split("\n"))


def strip_from(line: str) -> str:
    return _FROM.sub("", line)


def _viewers(viewer):
    if viewer is None or viewer == SEEN_ALL:
        return viewer
    if isinstance(viewer, str):
        return {viewer.lower()}
    return {str(v).lower() for v in viewer}


RESULTS_IN_SCENE = False        # the ruleset's option "results_in_scene" (set when it's loaded)
STORY_RESULTS = False           # the ruleset's option "story_results": rolls are read as their story lines only
STORY_MARK = "📖 "               # a story line under a roll (rules_engine "story" step)


def result_text(lines) -> str:
    """A roll line and its effects in plain words, without dice or numbers going up and down:
    "(Blue Chaff — Volley Fire → Red Whelps: 2 to 0: Red Whelps loses. Red Whelps: 2 wound(s), 1 down, 3 left)"."""
    first = lines[0][1:].strip()
    out = re.search(r"→ \*\*(.+?)\*\*\s*$", first)
    head = re.split(r": |→ \*\*", first, maxsplit=1)[0].strip()
    notes = [x.strip().removeprefix(STORY_MARK) for x in lines[1:]]
    notes = [n for n in notes if " → " not in n and not re.search(r": [+−]\S+$", n) and not n.endswith("acts next")]
    if not out and not notes:
        return ""
    return f"({head}: " + ". ".join(([out.group(1)] if out else []) + notes) + ")"


def story_text(lines) -> str:
    """A roll as its story lines only ("Red Fodder charges at Blue Chaff. Blue Chaff flees."): no dice, no
    numbers. A roll without any says its outcome ("Red Fodder — Charge → Blue Chaff: Blue Chaff runs")."""
    said = [x.strip().removeprefix(STORY_MARK).strip() for x in lines[1:] if x.strip().startswith(STORY_MARK)]
    if said:
        return " ".join(s if s[-1:] in ".!?…" else s + "." for s in said if s)
    first = lines[0][1:].strip()
    out = re.search(r"→ \*\*(.+?)\*\*\s*$", first)
    head = re.split(r": |→ \*\*", first, maxsplit=1)[0].strip()
    return f"{head}: {out.group(1)}." if out else ""


def _last_turn(rows, name) -> int:
    """The row where `name` last spoke or rolled, or where the current checkpoint starts if that's later
    (older rolls are in the scene as it is, or its summaries). -1: neither."""
    low = name.lower()
    for i in range(len(rows) - 1, -1, -1):
        r = strip_seen(rows[i]) if seen_by(rows[i]) is not None else rows[i]
        rl = r.lower()
        if rl.startswith(low + " :") or rl.startswith(low + ":") or rl.startswith(f"🎲 {low} —") or rl.startswith("# checkpoint"):
            return i
    return -1


def what_happened(text: str, name: str) -> str:
    """With STORY_RESULTS: the story of the rolls since `name`'s last turn, as they saw them (what goes
    in "The GM says" instead of the scene)."""
    if not STORY_RESULTS or not text or not name:
        return ""
    got = []
    strip_mechanics(text, [name], story_cut=name, collect=got)
    return " ".join(got)


def strip_mechanics(text: str, viewer=None, story_cut=None, collect=None) -> str:
    """
    Remove the technical lines from scene text before an LLM reads it:
    roll lines (🎲 …) and their indented effect lines, pictures (🖼 caption + ![[file]]),
    and "GM undid" notes. The scene file itself keeps everything.

    Lines with a seen mark are kept only for whoever saw them:
      viewer=None       only lines everyone saw (summaries: nothing private leaks)
      viewer="Jane"     what Jane saw (a name or a list of names: anyone of them)
      viewer=SEEN_ALL   every line (GM-side uses)
    The marks themselves never reach the LLM.
    With RESULTS_IN_SCENE, a roll line becomes its result in plain words (for whoever saw the
    line before it: a roll has no mark of its own).
    With STORY_RESULTS, a roll becomes its story lines only (story_text). story_cut (a name): the rolls
    since their last turn are left out (they're told in "The GM says", see what_happened); with
    collect (a list) their stories go there.
    """
    if not text:
        return text
    viewers = _viewers(viewer)
    out, in_roll, hidden = [], False, False
    rows = text.splitlines()
    cut = _last_turn(rows, story_cut) if STORY_RESULTS and story_cut else None
    for i, line in enumerate(rows):
        if line.startswith("🎲"):
            in_roll = True
            if STORY_RESULTS:
                if not hidden:
                    end = i + 1
                    while end < len(rows) and rows[end].startswith("   ") and rows[end].strip():
                        end += 1
                    said = story_text(rows[i:end])
                    if said and cut is not None and i > cut:
                        if collect is not None:
                            collect.append(said)
                    elif said and collect is None:
                        out.append(f"({said})")
                continue
            if RESULTS_IN_SCENE and not hidden:
                end = i + 1
                while end < len(rows) and rows[end].startswith("   ") and rows[end].strip():
                    end += 1
                said = result_text(rows[i:end])
                if said:
                    out.append(said)
            continue
        if in_roll and line.startswith("   ") and line.strip():
            continue                      # the effect lines under a roll
        in_roll = False
        if line.startswith("🖼") or _EMBED.match(line) or _UNDO_NOTE.match(line):
            continue
        seen = seen_by(line)
        if line.strip():
            hidden = False
        if seen is not None:
            hidden = viewers is None or (viewers != SEEN_ALL and not viewers & {n.lower() for n in seen})
            if viewers is None or (viewers != SEEN_ALL and not viewers & {n.lower() for n in seen}):
                continue                  # someone else's private line
            line = strip_seen(line)
        out.append(strip_from(line))
    cleaned = "\n".join(out)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned + ("\n" if text.endswith("\n") and not cleaned.endswith("\n") else "")
