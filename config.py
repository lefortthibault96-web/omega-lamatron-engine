from pathlib import Path
from rich import print as rprint

DEFAULT_MODEL = "fluffy/l3-8b-stheno-v3.2"
MODEL = "dolphin3:8b"                   # optional, if you need both
DEFAULT_TEMPERATURE = 1.1               # how creative the character-playing LLM is allowed to be
SUMMARY_TEMPERATURE = 0.4               # how creative are summaries allowed to be (keep this lower than default for better results)
CONTEXT_THRESHOLD = 0.4                 # % of context where prompts stay if possible (0-1): past it, finished checkpoints are summarized; not a hard limit
SCENE_CONTEXT_THRESHOLD = 0.8           # critical % of context (0-1), never passed: the start of the current checkpoint is summarized too, then the oldest lines are left out
AUTO_SUMMARIZE = True                   # Automatically summarize past a threshold (off: only at a new checkpoint or with /s)
DYNAMIC_SUMMARY_ALLOW_MID_CHECKPOINT = True    # True: summarize mid-checkpoint when past a threshold; False: only on the next checkpoint (/t)
FULL_CHECKPOINTS_TO_KEEP = 0                  # How many finished checkpoints always stay in full (0 = all summarized; full text only if there is room)
MIN_SUMMARY_CHECKPOINTS_TO_KEEP = 1     # How many older ones keep their own summary, at least
MAX_SUMMARY_CHECKPOINTS_TO_KEEP = 5     # ... and at most: past this, the oldest go into the Scene Summary
FALLBACK_CONTEXT_LENGTH = 8192          # used if `ollama show` can't report the model's context length
MAX_REPLY_SENTENCES = 0                 # cut a character's reply after this many sentences (0 = no limit).
                                        # The model is always stopped before it writes a "GM :" line or
                                        # another character's line; this is an extra, optional cap.

# --- Rules layer ---
ACTIVE_RULESET = "freeform"             # used when session.json names no ruleset: a folder in Rulesets/, or
                                        # "freeform" (built in: play without a ruleset, the GM decides)
MECHANICS_ENABLED = True                # players pick actions and roll on their own (toggle in-game with /mech)
INTENT_TEMPERATURE = 0.3                # temperature for the "decide" call (keep low: it must follow the rules)
UNDO_DEPTH = 30                         # how many turns/edits /undo can go back

# --- Scene state (Scenes/Active/state.json) ---
MAX_FACTS = 12                          # facts kept in the scene state; past this the oldest unpinned one is dropped
# --- Character memory (sheet frontmatter "memory:", see memory.py) ---
MEMORY_SLOTS = 6                        # memories each character keeps during a scene (0 = memory off)
MEMORY_NEW_PER_CHECKPOINT = 3                 # at most this many new or changed memories per character per checkpoint
MEMORY_INCLUDE_COPIES = False           # spawned copies (Goblin 1, Goblin 2…) keep memories too (one call each)
STRICT_TARGETS = "auto"                 # LLM players may only target who/what the scene state lists:
                                        #   "auto" = once you list extras or things there, True = always, False = never

# --- Pictures (Stable Diffusion WebUI Forge, started with --api) ---
IMAGE_API_URL = "http://127.0.0.1:7860"  # where Forge runs (Pinokio shows the address)
IMAGE_PROMPT_PREFIX = "score_9, score_8_up, score_7_up, score_6_up, score_5_up, score_4_up"   # always first
IMAGE_STYLE = "fantasy illustration"    # right after the prefix (empty "" for none)
IMAGE_CHECKPOINT = ""                   # "" = whatever model Forge has selected; or e.g. "dreamshaperXL_lightningDPMSDE"
IMAGE_STEPS = 8
IMAGE_CFG = 2.5                         # Lightning models: keep between 1.5 and 3
IMAGE_SAMPLER = "DPM++ SDE"
IMAGE_SCHEDULER = "Karras"
IMAGE_SIZES = {"wide": (1216, 832), "tall": (832, 1216), "square": (1024, 1024)}
IMAGE_NEGATIVE_BASE = "blurry, lowres, watermark, text, signature"
IMAGE_FREE_VRAM = True                  # unload the LLM before drawing and Forge's model after (needed on small GPUs)
IMAGE_PROMPT_TEMPERATURE = 0.5
IMAGE_TIMEOUT = 900                     # seconds to wait for one picture
HELP_LINES = [
    "/h                   - Show help",
    "/r <dice>            - Roll dice",
    "/act <who> <action> [@target] [param=value]  - Take a character's turn yourself, without the LLM (or use the Actions panel)",
    "/act <who> activate @<name>  - When someone decides who goes next: pick for them",
    "/battle <id>         - Set up one of the ruleset's battles (units, map, phase); /battle end clears it away",
    "/unit <profile> <group> [name] [stat=value]  - Bring one of the ruleset's units to the table",
    "/r {table}           - Roll on a table (Tables/<name>.md): /r {Goblin names}  ·  /r 2 of {Quirks}  ·  /r a | b | c",
    "/c                   - Combat submode",
    "/e                   - Exploration submode",
    "/r  (no argument)    - Roleplay submode",
    "/g                   - Group submode (one call plays everyone present)",
    "/g <groups>          - Group submode for some groups, e.g. /g mobs  or  /g party, mobs (groups = the ruleset's kinds)",
    "/s [n]               - Summarize now: the older checkpoints go into the Scene Summary, except the last n · /s redo writes every summary again",
    "try again <comment>  - Redo the last player turn (reply + roll + sheet changes); comment is added as guidance (cumulative)",
    "/comment [@Name] [direction]  - Name (else the active character) comments on the last action; nobody's turn is used",
    "/ls                  - List characters",
    "/n                   - Next character",
    "/1 /2 /3             - Switch active character",
    "/t  (/checkpoint)    - New checkpoint: closes this part of the scene (memories, summary) and opens the next",
    "*                    - Toggle auto-mode (when True, upon empty user input, switches to next character then sends)",
    ".                    - Append GM text in scene file without summoning LLM",
    "@Name text           - Private aside: Name answers, and only Name sees the exchange",
    "@Name .text          - Private narration for Name only (nobody answers)",
    "/end                 - End scene: summarise every checkpoint, file the scene in Scenes/Finished and start a clean one",
    "/newscene            - File the scene in Scenes/Finished as it is (no summary) and start a clean one",
    "/scrunch             - DESTROYS Scene Summary, summarizing it to a single paragraph to clear accumulated context space",
    "",
    "— Rules —",
    "/actions [who]       - The ruleset's actions; with a name: what they can do right now + their action table (chances)",
    "/move <who> toward|away from <x> [n] · /move <who> <direction> [n] - Move on the battle map (n squares, else their speed)",
    "/phase [name]        - Show the phase, or start one (Edit rules → Phases)",
    "/phase end · next · round · skip - End it · end it and start the next one · end the round · skip this turn",
    "/mod place waves -1 · /set place:Cellblock_1 alert 3 · /trait place +cleared · /mod world control +5 - Map places and the world (Edit rules → Places & world)",
    "/spawn <roll table or sheet> <count or dice> [at <place>] - Characters into a place (copies, with their spawn rolls)",
    "/check <who> <action> [param=value ...] [@target] - Make a character roll an action now",
    "/sheet [who]         - Show a character's stats",
    "/set <who> <path> <value>  - Set a stat, e.g. /set Blarg cliches.Barbarian.level 3  (names with spaces in quotes: /set \"Red Fodder\" panic 2)",
    "/mod <who> <path> <+n|-n>  - Change a number, e.g. /mod Blarg hp -3 · dice too: /mod Blarg hp -1d6",
    "/cond <who> +name|-name    - Add or remove a condition",
    "/trait <who> +name|-name   - Add or remove a trait",
    "/undo  (/u)          - Undo the last turn, roll or edit (scene line + sheet changes)",
    "/ruleset [id]        - Show or switch the active ruleset",
    "/mech                - Toggle players choosing actions and rolling on their own",
    "/img [direction]     - Draw a picture of the scene with Forge, e.g. /img Goblinette's grand entrance",
    "",
    "— Scene state (what the characters know is true right now) —",
    "/state               - Show the scene state (with fact numbers)",
    "/loc <text>          - Set where the scene is (empty clears)",
    "/time <text>         - Set the time (empty clears)",
    "/here +Name | -Name  - Someone comes in or leaves (table characters, or extras with no sheet)",
    "/feature name: text  - Something here, e.g. /feature rusty gate: locked, heavy chain   (/feature -name removes)",
    "/fact <text>         - Add a known fact   (/fact !text = pinned: carries over to the next scene)",
    "/fact -3 · /fact pin 3 · /fact unpin 3  - Remove or (un)pin fact #3",
    "/clock riot +1       - Tick a clock   (riot -1 · riot 0/6 creates or sets · riot 3 · /clock -riot removes)",
]
# ---------------------------------------------------------
# Vault folders
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
vault_root = BASE_DIR

characters_root = vault_root / "Characters"
characters_dir = characters_root / "Active"

scenes_root = vault_root / "Scenes"
scenes_active_dir = scenes_root / "Active"

prompts_dir = vault_root / "Prompts"

RULESETS_DIR = vault_root / "Rulesets"
IMAGES_DIR = scenes_root / "Images"

# ---------------------------------------------------------
# Ensure required directories exist
# ---------------------------------------------------------
REQUIRED_FOLDERS = [
    characters_root,
    characters_dir,
    scenes_root,
    scenes_active_dir,
    prompts_dir,
]

for folder in REQUIRED_FOLDERS:
    if not folder.exists():                 # <-- folder did NOT exist
        folder.mkdir(parents=True, exist_ok=True)
        rprint(f"[green][config][/green] Created folder: [cyan]{folder}[/cyan]")

# ---------------------------------------------------------
# Ensure at least one active scene file exists
# ---------------------------------------------------------
def ensure_active_scene_exists():
    md_files = list(scenes_active_dir.glob("*.md"))
    if not md_files:
        default_scene = scenes_active_dir / "scene1.md"
        default_scene.write_text(
            "# Description\n\nStart your adventure here.\n", encoding="utf-8"
        )
        rprint(f"[green][config][/green] Created default active scene: [cyan]{default_scene}[/cyan]")
        return default_scene
    return md_files[0]

ACTIVE_SCENE_FILE = ensure_active_scene_exists()