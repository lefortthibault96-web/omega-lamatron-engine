# images.py — scene pictures through Stable Diffusion WebUI Forge (its --api).
#
#   /img [request]       e.g.  /img        or   /img the prison gate at night, rain
#
# 1. The LLM writes booru tags for the picture (after the score prefix, config.py). With a request, the request decides
#    what's shown (only the characters it names are described; one retry if the
#    LLM adds someone else). Without one, it shows the latest moment of the scene.
# 2. The LLM is unloaded from the graphics card, Forge draws, Forge's model is
#    unloaded again — so a small GPU never has to hold both.
# 3. The PNG is saved in Scenes/Images and embedded in the scene (Obsidian
#    shows it too). /undo removes the embed; the file stays on disk.

import base64
import json
import re
import time
import urllib.error
import urllib.request

import ollama
from rich.console import Console

from config import (IMAGE_API_URL, IMAGE_CFG, IMAGE_CHECKPOINT, IMAGE_FREE_VRAM,
                    IMAGE_NEGATIVE_BASE, IMAGE_PROMPT_TEMPERATURE, IMAGE_SAMPLER,
                    IMAGE_SCHEDULER, IMAGE_SIZES, IMAGE_STEPS, IMAGE_STYLE, IMAGE_TIMEOUT,
                    IMAGES_DIR, prompts_dir)
from sheets import split_frontmatter
try:
    from config import IMAGE_PROMPT_PREFIX
except ImportError:
    IMAGE_PROMPT_PREFIX = "score_9, score_8_up, score_7_up, score_6_up, score_5_up, score_4_up"
from utils import SEEN_ALL, strip_mechanics

console = Console()

DEFAULT_PROMPT_RULES = """You write ONE picture prompt for an image model, as booru tags: short lowercase danbooru-style tags separated by commas, no sentences. The GM's request says what the picture shows: follow it exactly.

The GM's request comes first:
- Keep everything it asks for: who, what, where, how many, the moment, the mood. Never swap it for something else from the scene.
- If it asks for a place, an object, a creature or a crowd, that is the subject, even with no character in it.
- Put a character in the picture only if the request names them, or there is no request.
- Use the scene and the characters' notes only to fill in what the request leaves open (what the place looks like, what people wear, the time of day).

How to tag, in this order:
1. Who is in it: 1girl, 1boy, 2girls, 1boy 1girl, solo, multiple girls… or no humans for a place or an object without people.
2. Each character's look, from their notes: hair colour and style, eye colour, build, skin, expression, clothes, gear (red hair, hair bun, green eyes, tall, uniform, brass buttons, smirk). Never personality words: turn them into what shows (frown, crossed arms, smug).
3. What is happening: pose and action (standing, sitting, holding keys, handing over, running, fighting, blood).
4. Objects and place (prison, stone wall, barbed wire, watchtower, puddle, indoors/outdoors).
5. Time, weather and light (night, rain, moonlight, backlighting, candlelight).
6. The view (wide shot, cowboy shot, upper body, close-up, from above, from below).
- Give more weight to what matters most with (tag:1.2), e.g. (rusty keys:1.2). Use it on two or three tags at most.
- No character names, no score or quality tags (they are added for you).

Fields:
- tags: the whole prompt, as above. This is the most important field.
- framing: "wide shot", "medium shot" or "portrait" (sets the picture's shape).
- negative: tags to avoid, e.g. people who weren't asked for: "1girl, 1boy, people".
- caption: a few plain words naming the picture.
- Never give one character's tags to another. Anyone not asked for stays out.
- Show what happened faithfully, violence included.

Example. Request: "Blarg smashing the goblin gate at dusk"
{"tags": "1boy, solo, muscular, tall, tan skin, long brown hair, beard, fur armor, bone necklace, holding axe, greataxe, swinging, (breaking gate:1.3), wooden gate, splinters, goblin camp, tents, campfire, small goblins running away, dusk, orange sky, firelight, wide shot, dynamic angle", "framing": "wide shot", "negative": "orc, green skin, horns, crowd", "caption": "Blarg smashes the goblin gate"}

Example. Request: "the prison yard at night, empty, rain"
{"tags": "no humans, scenery, (prison yard:1.2), courtyard, stone wall, barbed wire, watchtower, iron gate, lamppost, cobblestone, puddle, reflection, night, (rain:1.2), dark clouds, moonlight, blue theme, wide shot", "framing": "wide shot", "negative": "1girl, 1boy, people, person", "caption": "The prison yard at night"}"""

PROMPT_SCHEMA = {
    "type": "object",
    "properties": {
        "tags": {"type": "string", "minLength": 20},
        "framing": {"type": "string", "enum": ["wide shot", "medium shot", "portrait"]},
        "negative": {"type": "string"},
        "caption": {"type": "string"},
    },
    "required": ["tags", "framing", "negative", "caption"],
}

PROMPT_FILE = prompts_dir / "image_prompt.md"
LOOK_PROMPT_FILE = prompts_dir / "image_appearance.md"

DEFAULT_LOOK_RULES = """Turn a character description into what the character LOOKS like, for an image model.
Only what can be seen: species, size and build, skin, hair, face and expression, clothing, gear, colours.
Turn personality into visible details ("stupid" becomes "vacant cross-eyed grin"; "snobby" becomes "nose in the air").
If something isn't stated, pick a plausible look that fits the description.
Comma-separated phrases, under 40 words. No name, no sentences.

Example: "huge human barbarian, tanned skin, shaggy brown hair and beard, vacant grin, fur-and-bone armour, belt of monster teeth, massive greataxe"
"""

LOOK_SCHEMA = {"type": "object", "properties": {"look": {"type": "string", "minLength": 15}},
               "required": ["look"]}


def _load_prompt(path, default) -> str:
    """Prompts are files in Prompts/ (edit them in Obsidian). Read fresh every time,
    so edits apply to the next picture. Recreated with the default text if missing."""
    try:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    except FileNotFoundError:
        pass
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(default + "\n", encoding="utf-8")
        console.print(f"[green]Created Prompts/{path.name} (edit it to change how pictures are made).[/green]")
    except OSError:
        pass
    return default


def load_prompt_rules() -> str:
    return _load_prompt(PROMPT_FILE, DEFAULT_PROMPT_RULES)


def load_look_rules() -> str:
    return _load_prompt(LOOK_PROMPT_FILE, DEFAULT_LOOK_RULES)


SHAPE_FOR_FRAMING = {"wide shot": "wide", "medium shot": "square", "portrait": "tall"}
MIN_PROMPT_WORDS = 12     # below this the prompt is too thin to be worth drawing


def _tags(text) -> list:
    """Comma-separated tags, cleaned: no empties, no repeats, no score tags (the prefix has them)."""
    out, seen = [], set()
    for t in str(text or "").replace("\n", ",").split(","):
        t = re.sub(r"\s+", " ", t).strip().strip(".")
        if not t or re.match(r"^\(?score_\d", t, re.I) or t.lower() in seen:
            continue
        seen.add(t.lower())
        out.append(t)
    return out


def assemble_prompt(fields: dict) -> str:
    """Booru-style: the score prefix, the style, then the LLM's tags."""
    parts = [IMAGE_PROMPT_PREFIX] if IMAGE_PROMPT_PREFIX else []
    if IMAGE_STYLE:
        parts.append(IMAGE_STYLE)
    parts += _tags(fields.get("tags"))
    return ", ".join(parts)


class ImageError(Exception):
    pass


# ----------------------------------------------------------------------
# Forge client
# ----------------------------------------------------------------------
def _forge(path, payload=None, timeout=30):
    url = IMAGE_API_URL.rstrip("/") + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ImageError("Forge is running without its API. In Pinokio, stop Forge and start "
                             "it again (its launch file now has --api).")
        detail = e.read().decode("utf-8", "replace")[:300]
        raise ImageError(f"Forge refused the request ({e.code}): {detail}")
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        reason = getattr(e, "reason", e)
        if "timed out" in str(reason).lower():
            raise ImageError("Forge took too long to answer. Is it busy with something else?")
        raise ImageError(f"Can't reach Forge at {IMAGE_API_URL}. Start it in Pinokio "
                         f"(and check the address in config.py).")
    return json.loads(body) if body else {}


def forge_txt2img(prompt, negative, shape):
    width, height = IMAGE_SIZES.get(shape, IMAGE_SIZES["wide"])
    payload = {
        "prompt": prompt,
        "negative_prompt": negative,
        "steps": IMAGE_STEPS,
        "cfg_scale": IMAGE_CFG,
        "sampler_name": IMAGE_SAMPLER,
        "scheduler": IMAGE_SCHEDULER,
        "width": width,
        "height": height,
        "seed": -1,
        "batch_size": 1,
        "n_iter": 1,
        "send_images": True,
        "save_images": False,
        "override_settings": {"live_previews_enable": False},
        "override_settings_restore_afterwards": True,
    }
    if IMAGE_CHECKPOINT:
        payload["override_settings"]["sd_model_checkpoint"] = IMAGE_CHECKPOINT
    out = _forge("/sdapi/v1/txt2img", payload, timeout=IMAGE_TIMEOUT)
    images = out.get("images") or []
    if not images:
        raise ImageError("Forge answered without an image.")
    return base64.b64decode(images[0].split(",", 1)[-1])


def forge_unload():
    try:
        _forge("/sdapi/v1/unload-checkpoint", {}, timeout=60)
    except ImageError as e:
        console.print(f"[yellow][images] Couldn't unload Forge's model: {e}[/yellow]")


# ----------------------------------------------------------------------
# The command (mixed into GMInterface)
# ----------------------------------------------------------------------
def _clean_markdown(text: str) -> str:
    text = re.sub(r"[*_`>#]+", "", text)
    text = re.sub(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\]", r"\1", text)   # [[links]]
    text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


def describe_from_body(body: str, limit: int = 600) -> str:
    """A sheet's description section (or its first paragraph), as plain text."""
    m = re.search(r"(?ims)^#{1,3}\s*description\s*$(.*?)(?=^#{1,3}\s|\Z)", body)
    text = m.group(1) if m else body.strip().split("\n\n")[0]
    return _clean_markdown(text)[:limit]


def scene_description(scene: str) -> str:
    """The '# Description' section of the scene file, as plain text."""
    m = re.search(r"(?ims)^#\s*description\s*$(.*?)(?=^#\s|\Z)", scene)
    return _clean_markdown(m.group(1))[:300] if m else ""


class ImagesMixin:
    def appearance_of(self, name):
        """The sheet's 'appearance' if set; otherwise the description, cleaned of Markdown."""
        sheet = self.sheet_for(name)
        if sheet is None:
            return ""
        fm, body = split_frontmatter(sheet.text)
        look = fm.get("appearance")
        if isinstance(look, str) and look.strip():
            return look.strip()
        return describe_from_body(body)

    def visual_look(self, name):
        """What a character looks like, for pictures:
        1. the sheet's Appearance field, else
        2. a look derived from the description by the LLM (once per session), else
        3. the description itself."""
        sheet = self.sheet_for(name)
        if sheet is None:
            return ""
        fm, body = split_frontmatter(sheet.text)
        look = fm.get("appearance")
        if isinstance(look, str) and look.strip():
            return look.strip()
        desc = describe_from_body(body)
        cache = self.__dict__.setdefault("_derived_looks", {})
        if cache.get(name, (None,))[0] == desc:
            return cache[name][1]
        derived = ""
        if desc:
            try:
                raw = self.agent.chat([{"role": "system", "content": load_look_rules()},
                                       {"role": "user", "content": f"Character description:\n{desc}"}],
                                      temperature=0.3, format=LOOK_SCHEMA)
                derived = str(json.loads(raw).get("look") or "").strip()
            except (json.JSONDecodeError, TypeError, AttributeError):
                derived = ""
        if len(derived.split()) < 4:
            derived = desc[:250]
        else:
            console.print(f"[dim]{name} has no Appearance yet; using: {derived} "
                          f"(paste it into their sheet to keep it)[/dim]")
        cache[name] = (desc, derived)
        return derived

    def named_characters(self, direction=""):
        """Characters the GM's request mentions (full name or first name)."""
        low = (direction or "").lower()
        words = set(re.findall(r"[\w'-]+", low))
        return [n for n in self.agent.character_names
                if n.lower() in low or n.split()[0].lower() in words]

    def focus_character(self, direction=""):
        """Who the picture is about: a character named in the direction, else the active one."""
        names = self.agent.character_names
        low = (direction or "").lower()
        for n in names:
            if n.lower() in low or n.split()[0].lower() in low.split():
                return n
        return names[self.agent.active_character_index] if names else None

    def write_image_prompt(self, direction=""):
        scene = self.agent.read_active_scene()
        lines = [l for l in strip_mechanics(scene, SEEN_ALL).splitlines()   # pictures are for the GM: everything
                 if l.strip() and not l.startswith("![[") and not l.startswith("🖼")
                 and not l.startswith("#")]
        direction = (direction or "").strip()
        if direction:
            # A request: only the characters it names, and less of the scene to distract the LLM.
            named = self.named_characters(direction)
            focus = named[0] if named else None
            recent = "\n".join(lines)[-1200:]
        else:
            named = list(self.agent.character_names)
            focus = self.focus_character("")
            recent = "\n".join(lines)[-3000:]
        cast = "\n".join(f"- {n}: {self.visual_look(n)}" for n in named)
        if direction:
            user = (f"GM's request (follow it exactly): {direction}\n\n"
                    + (f"Characters in the request and how they look:\n{cast}\n\n" if cast else
                       "The request names no character: don't add any unless it asks for people.\n\n")
                    + f"Where the scene takes place (only to fill in details):\n{scene_description(scene) or '(not described)'}\n\n"
                    f"Recent scene (only to fill in details):\n{recent or '(the scene has just started)'}\n\n"
                    f"Again, the picture must show: {direction}\n"
                    "Answer with the JSON fields only; the tags in booru style.")
        else:
            user = (f"Characters and how they look:\n{cast or '(none)'}\n\n"
                    f"Where the scene takes place:\n{scene_description(scene) or '(not described)'}\n\n"
                    f"Recent scene:\n{recent or '(the scene has just started)'}\n\n"
                    f"Main character for this picture: {focus or 'whoever the scene is about'}\n"
                    "No request from the GM: show the latest moment.\n\n"
                    "Answer with the JSON fields only; the tags in booru style.")
        def ask(extra=""):
            try:
                raw = self.agent.chat([{"role": "system", "content": load_prompt_rules()},
                                       {"role": "user", "content": user + extra}],
                                      temperature=IMAGE_PROMPT_TEMPERATURE, format=PROMPT_SCHEMA)
                out = json.loads(raw)
                return out if isinstance(out, dict) else {}
            except (json.JSONDecodeError, TypeError):
                return {}

        def intruder(f):
            """A character who wasn't asked for but whose look shows up in the answer."""
            if not direction or named:
                return None
            text = set(re.findall(r"[a-z]{3,}", str(f.get("tags") or "").lower()))
            for n in self.agent.character_names:
                look = set(re.findall(r"[a-z]{3,}", self.visual_look(n).lower()))
                if look and len(text & look) >= 3:
                    return n
            return None

        fields = ask()
        who = intruder(fields)
        if who:   # one retry, telling the LLM what it did
            console.print(f"[dim]Picture: the description added {who}, who wasn't asked for; asking again.[/dim]")
            fields = ask(f"\n\nYour last answer drew {who}, but the request doesn't ask for {who}. "
                         f"Describe only what the request asks for: {direction}")
            who = intruder(fields)
            if who:
                console.print(f"[dim]Picture: left {who}'s look out of the prompt.[/dim]")
                look = set(re.findall(r"[a-z]{3,}", self.visual_look(who).lower()))
                fields["tags"] = ", ".join(t for t in _tags(fields.get("tags"))
                                           if not (set(re.findall(r"[a-z]{3,}", t.lower())) & look))
                if fields.get("framing") == "portrait":
                    fields["framing"] = "wide shot"

        # Safety net: a small model may leave the tags thin.
        if len(_tags(fields.get("tags"))) < 5:
            extra = [direction] if direction else []
            if focus:
                extra.append(self.visual_look(focus)[:300])
            gm_lines = [l.split(":", 1)[1].strip() for l in lines if l.startswith("GM") and ":" in l]
            if gm_lines:
                extra.append(gm_lines[-1][:200])
            elif scene_description(scene):
                extra.append(scene_description(scene))
            fields["tags"] = ", ".join(_tags(fields.get("tags")) + [x for x in extra if x])
        prompt = assemble_prompt(fields)
        if len(_tags(fields.get("tags"))) < 4:
            raise ImageError("Not enough to draw yet. Give a direction in the box, e.g. "
                             "'Blarg smashing the goblin gate at dusk', or fill in the "
                             "character's Appearance.")
        framing = fields.get("framing") if fields.get("framing") in SHAPE_FOR_FRAMING else "wide shot"
        shape = SHAPE_FOR_FRAMING[framing]
        negative = ", ".join(x for x in (str(fields.get("negative") or "").strip(), IMAGE_NEGATIVE_BASE) if x)
        caption = str(fields.get("caption") or "").strip() or (direction[:60] if direction else "Picture")
        return prompt, negative, shape, caption

    def unload_llm(self):
        models = [self.agent.model]
        dm = self.decision_model() if hasattr(self, "decision_model") else self.agent.model
        if dm not in models:
            models.append(dm)                  # the decision model, when it's another one
        for m in models:
            try:
                ollama.generate(model=m, prompt="", keep_alive=0)
            except Exception as e:  # not fatal: Forge just gets less memory
                console.print(f"[yellow][images] Couldn't unload {m}: {e}[/yellow]")

    def cmd_img(self, arg):
        direction = (arg or "").strip()
        scene_path = self.agent.get_active_scene_path()
        if scene_path is None:
            console.print("[red]No active scene.[/red]")
            return
        try:
            console.print("[cyan]Writing the picture prompt…[/cyan]")
            prompt, negative, shape, caption = self.write_image_prompt(direction)
            console.print(f"[dim]Picture prompt: {prompt}[/dim]")
            if IMAGE_FREE_VRAM:
                self.unload_llm()
            console.print("[cyan]Painting… (this takes a while on a small graphics card)[/cyan]")
            t0 = time.time()
            png = forge_txt2img(prompt, negative, shape)
            if IMAGE_FREE_VRAM:
                forge_unload()
        except ImageError as e:
            console.print(f"[red]Picture failed: {e}[/red]")
            return

        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        fname = f"{scene_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}.png"
        (IMAGES_DIR / fname).write_bytes(png)
        self.last_image = {"file": fname, "prompt": prompt, "negative": negative, "caption": caption}

        self.journal.begin(f"Picture: {caption}")
        try:
            self.agent.append_to_active_scene(f"🖼 {caption}\n![[{fname}]]")
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            raise
        console.print(f"[green]Picture added ({time.time() - t0:.0f}s): {fname}[/green]")
