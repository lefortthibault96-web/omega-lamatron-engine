from pathlib import Path
from rich.console import Console

from config import vault_root, scenes_active_dir, FULL_CHECKPOINTS_TO_KEEP
from utils import read_vault_file, SceneDocument, get_checkpoint_full_text, get_checkpoint_summary_text

console = Console()


class PromptManager:
    """
    Central handler for:
      - loading prompt templates (cached)
      - building system/submode/group messages
      - building summary and memory prompts
      - building collapsed scene text through SceneDocument
    """

    def __init__(self, prompts_dir: Path, scene_text: str = ""):
        self.prompts_dir = prompts_dir
        self.cache = {}
        self.vault_root = vault_root
        self.scenes_active_dir = scenes_active_dir

    # ------------------------------------------------------------------
    # Scene Loading
    # ------------------------------------------------------------------
    def get_active_scene_file(self) -> Path | None:
        md_files = sorted(self.scenes_active_dir.glob("*.md"))
        return md_files[0] if md_files else None

    def load_scene(self) -> str:
        active_scene = self.get_active_scene_file()
        if not active_scene:
            return ""
        rel_path = str(active_scene.relative_to(self.vault_root))
        return read_vault_file(self.vault_root, rel_path)

    # ------------------------------------------------------------------
    # Cached Prompt Loading
    # ------------------------------------------------------------------
    def load(self, path: Path) -> str:
        if path in self.cache:
            return self.cache[path]
        if path.exists():
            content = path.read_text(encoding="utf-8")
        else:
            content = ""
        self.cache[path] = content
        return content

    # Base prompts
    def system_prompt(self) -> str:
        return self.load(self.prompts_dir / "system.md")

    def character_instructions(self) -> str:
        return self.load(self.prompts_dir / "character_instructions.md")

    def summary_prompt(self) -> str:
        return self.load(self.prompts_dir / "summary_system.md")

    def submode(self, mode: str) -> str:
        return self.load(self.prompts_dir / "submode" / f"{mode}.md")

    # ------------------------------------------------------------------
    # SUMMARY MESSAGES
    # ------------------------------------------------------------------
    def build_summary_messages(self, scene_text: str, prior_summary_text: str = "") -> list[dict]:
        """
        Build system+user messages to summarize a batch of checkpoints.
        """
        if prior_summary_text:
            system_content = (
                f"{self.summary_prompt()}\n\n"
                f"Here is the previously written summary:\n{prior_summary_text}\n\n"
                "Do not rewrite this; continue from it as if the entire summary were written by one author.\n"
                "Summarize only the new batch text chronologically into ONE concise paragraph."
            )
        else:
            system_content = self.summary_prompt()

        user_content = (
            "Batch of scene text to summarize:\n"
            f"{scene_text}\n\n"
            "Your task:\n"
            "- Summarize ONLY this batch into ONE short paragraph (4–5 sentences max).\n"
            "- Start with the earliest event and proceed chronologically.\n"
            "- Only use information in this batch; do NOT invent new events.\n"
            "- No headings or bullet points.\n"
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    def build_checkpoint_summary_messages(self, text: str, num: int) -> list[dict]:
        """
        Build a short, single-sentence-per-character summary message for one checkpoint.
        """
        user_instruction = (
            f"Please write a short summary of this part of the scene:\n"
            f"{text}\n\n"
            "Write one sentence per character, summarizing factual events.\n"
            "No new information. Do not continue the story.\n"
        )

        return [
            {"role": "system", "content": self.summary_prompt()},
            {"role": "user", "content": user_instruction},
        ]

    # ------------------------------------------------------------------
    # MEMORY MESSAGES
    # ------------------------------------------------------------------
    def build_memory_messages(self, scene_text: str, char_name: str, char_sheet: str) -> list[dict]:
        """
        Build a one-sentence “memory” summary for a specific character.
        """
        system_block = f"{self.summary_prompt()}\n\n{char_sheet}"

        user_instruction = (
            f"Based on this scene:\n{scene_text}\n\n"
            f"Write ONE sentence describing the personal memory '{char_name}' will retain. "
            f"Include key events, people, and places relevant to this character."
        )

        return [
            {"role": "system", "content": system_block},
            {"role": "user", "content": user_instruction},
        ]

    # ------------------------------------------------------------------
    # MAIN DIALOGUE MESSAGE BUILDERS
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # SHARED PROMPT HEAD
    # ------------------------------------------------------------------
    # Ollama keeps the last prompt in memory and only re-reads it from the first
    # character that differs. So every character's prompt (and the decide and the
    # speak call of one turn) starts with the same text, in this order:
    #   1. shared_system: instructions, rules, submode (changes rarely)
    #   2. scene_block:   the scene (only grows at the end)
    #   3. state_block:   Scenes/Active/state.json (changes when the GM edits it)
    #   4. character_block: the speaking character (changes every turn)
    #   5. what this call asks for (decide or speak)
    # Keep these three helpers byte-identical between calls, or the cache is lost.

    @staticmethod
    def shared_system(system_prompt: str, character_instructions: str,
                      submode_instructions: str, rules_text: str = "") -> str:
        parts = [system_prompt.strip()] if (system_prompt or "").strip() else []
        if (character_instructions or "").strip():         # (a part switched off on the Prompts page is "")
            parts.append("### Character Instructions\n" + character_instructions.strip())
        if rules_text and rules_text.strip():
            parts.append("### Game rules\n" + rules_text.strip())
        if (submode_instructions or "").strip():
            parts.append("### Submode Instructions\n" + submode_instructions.strip())
        return "\n\n".join(parts)

    @staticmethod
    def scene_block(scene_text: str) -> str:
        return f"Here is the scene so far:\n{scene_text}\n\n" if scene_text is not None else ""

    @staticmethod
    def state_block(scene_state: str) -> str:
        return f"### Scene state\n{scene_state}\n\n" if scene_state else ""

    @staticmethod
    def character_block(speaker_name: str, character_sheet: str) -> str:
        return f"### Your character: {speaker_name}\n{character_sheet}\n\n" if character_sheet is not None else ""

    def build_single_character_messages(
        self,
        system_prompt: str,
        character_instructions: str,
        submode_instructions: str,
        character_sheet: str,
        speaker_name: str,
        scene_text: str,
        user_input: str,
        rules_text: str = "",
        scene_state: str = "",
    ) -> list[dict]:

        # ---- System message: identical for every character ----
        system_content = self.shared_system(
            system_prompt, character_instructions, submode_instructions, rules_text
        )

        # ---- User message: scene, scene state, the character, then the request ----
        user_content = (
            self.scene_block(scene_text)
            + self.state_block(scene_state)
            + self.character_block(speaker_name, character_sheet)
            + f"You are {speaker_name}. Respond only as this character.\n"
            f"The GM says:\n{user_input}\n"
            f"Keep your answer short unless the GM requests more detail."
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    def build_group_messages(
        self,
        agent,
        system_prompt: str,
        scene_text: str,
        user_input: str,
        scene_state: str = "",
        present: list[str] | None = None,
    ) -> list[dict]:
        """
        Build full group prompt:
        - Loads a 'group.md' template.
        - Injects the sheets of the characters in the scene (`present`; None = everyone at the table).
        """

        template_path = self.prompts_dir / "submode" / "group.md"
        template = self.load(template_path)

        # Character sheets of everyone in the scene
        names_here = [n for n in agent.character_names if present is None or n in present]
        sheet_blocks = []
        for name, path in zip(agent.character_names, agent.character_paths):
            if name not in names_here:
                continue
            sheet_text = read_vault_file(
                agent.vault_root, str(path.relative_to(agent.vault_root))
            )
            sheet_blocks.append(f"### CHARACTER: {name}\n{sheet_text}")

        combined_sheets = "\n\n".join(sheet_blocks)

        # Replace placeholders
        resolved = (
            template.replace("{{GROUP_NAMES}}", ", ".join(names_here))
            .replace("{{CHARACTER_SHEETS}}", combined_sheets)
        )

        # System block
        system_content = f"{system_prompt}\n\n{resolved}"

        # User block
        user_content = (
            self.scene_block(scene_text)
            + self.state_block(scene_state)
            + f"The GM asks the group:\n{user_input}"
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
