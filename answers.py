# answers.py — the choices a model makes (which action, who goes next, which order…): an answer that
# can't be used is written down for debugging and asked again. The game never picks in its place.
#
#   value = self.ask_model(who, "which order", messages, schema, read)
#
# `read(raw)` turns the model's text into the value, or raises BadAnswer("why it can't be used"). The
# reason is told to the model when it's asked again. After DECISION_TRIES answers (config.py, or
# Settings → Model) UnusableAnswer stops the turn: everything it did so far is taken back, and it's
# still that character's go.
#
# Logs/unusable_answers.md: when, who, what was asked, the reason, the raw answer and the prompt.
# Past MAX_LOG bytes it becomes unusable_answers.old.md and a new one starts.

import json
import time
from pathlib import Path

import config
from rich.console import Console
from rich.markup import escape

console = Console()
LOG = Path(config.__file__).resolve().parent / "Logs" / "unusable_answers.md"
MAX_LOG = 2_000_000


class BadAnswer(Exception):
    """This answer can't be used; the text says why (the model reads it)."""


class UnusableAnswer(Exception):
    """No usable answer after all the tries."""


def read_json(raw) -> dict:
    if not str(raw or "").strip():
        raise BadAnswer("it is empty")
    try:
        data = json.loads(raw)
    except (ValueError, TypeError) as e:
        raise BadAnswer(f"it isn't valid JSON ({e})")
    if not isinstance(data, dict):
        raise BadAnswer("it isn't a JSON object")
    return data


def pick_from(value, options, what):
    """The option meant by `value` (upper / lower case and spaces don't matter)."""
    flat = lambda s: " ".join(str(s).split()).lower()                                  # noqa: E731
    hit = next((o for o in options if o == value), None)
    hit = hit if hit is not None else next((o for o in options if flat(o) == flat(value)), None)
    if hit is None or value in (None, ""):
        said = f"is {str(value)[:80]!r}" if value not in (None, "") else "is missing"
        raise BadAnswer(f"'{what}' {said}; it must be exactly one of: {' | '.join(map(str, options))}")
    return hit


def write_log(who, what, n, tries, reason, raw, messages, model, meta):
    """Never stops the game."""
    fence = "````"
    text = (f"## {time.strftime('%Y-%m-%d %H:%M:%S')} · {who} · {what} · answer {n} of {tries}\n\n"
            f"- Why it can't be used: {reason}\n- Model: {model}\n"
            + "".join(f"- {k}: {v}\n" for k, v in (meta or {}).items() if v is not None)
            + f"\n### The answer\n\n{fence}\n{raw if str(raw or '').strip() else '(nothing)'}\n{fence}\n"
            + ("\n### The prompt\n\n" + "\n".join(f"{fence}\n[{m['role']}]\n{m['content']}\n{fence}\n" for m in messages) if n == 1
               else "\n(The prompt: as for answer 1, plus this answer's predecessor and why it couldn't be used.)\n") + "\n---\n\n")
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        if LOG.exists() and LOG.stat().st_size > MAX_LOG:
            LOG.replace(LOG.with_name(LOG.stem + ".old.md"))
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(text)
    except OSError as e:
        console.print(f"[yellow]Couldn't write {LOG.name}: {escape(str(e))}[/yellow]")


class AnswersMixin:
    def ask_model(self, who, what, messages, schema, read):
        """The model's choice, asked again until `read` accepts it."""
        from config import INTENT_TEMPERATURE
        tries = max(1, int(getattr(config, "DECISION_TRIES", 3)))
        dm = self.decision_model()
        ask, reason = messages, ""
        for n in range(1, tries + 1):
            raw = self.agent.chat(ask, temperature=INTENT_TEMPERATURE, format=schema,
                                  **({"model": dm} if dm != self.agent.model else {}))
            try:
                return read(raw)
            except BadAnswer as e:
                reason = str(e)
            write_log(who, what, n, tries, reason, raw, ask, dm, getattr(self.agent, "last_reply_info", None))
            short = reason if len(reason) < 160 else reason[:157] + "…"
            console.print(f"[yellow]{escape(who)}, {escape(what)}: answer not usable ({escape(short)}). "
                          + (f"Asking again ({n + 1} of {tries})." if n < tries else "") + "[/yellow]")
            ask = [*messages, {"role": "user", "content": f"\nYou already answered:\n{str(raw or '(nothing)')[:600]}\n"
                                                          f"That can't be used: {reason}.\nAnswer again, with JSON only."}]
        raise UnusableAnswer(f"{who} gave no usable answer {tries} times ({what}: {reason[:200]}). Nothing was done, it's still "
                             f"their go: let them try again, or play it yourself. The answers are in Logs/{LOG.name}.")
