# batch.py — what of the scene fits in a prompt, and in how much detail.
#
#   description, current checkpoint          always, in full
#   the last FULL_CHECKPOINTS_TO_KEEP        in full (finished ones: the current one isn't counted)
#   the older ones                           their summary ("## Summary", written when they closed)
#   the oldest                               collapsed into "# Scene Summary (Collapsed: 1,2)", which
#                                            grows by a paragraph each time
#
# Two levels, as shares of the model's window, prompts included (turns.scene_rooms):
#   CONTEXT_THRESHOLD         where it stays if possible. Below it, summaries are swapped back for the full
#                             text, newest first. Above it, the summaries there are get used. Still above:
#                             new ones are written, for finished checkpoints only: those without one (not
#                             the last FULL_CHECKPOINTS_TO_KEEP), then the oldest go into the Scene Summary,
#                             only as many as needed (or past MAX_SUMMARY_CHECKPOINTS_TO_KEEP), and never the
#                             last MIN_SUMMARY_CHECKPOINTS_TO_KEEP. Still above: it's sent all the same.
#   SCENE_CONTEXT_THRESHOLD   critical. Above it, those kept in full are summarised too, and so is the start
#                             of the current one. Only when that can't be done are its oldest lines left out.
#
# plan() only looks; turns.py asks the LLM for the summaries and writes the scene file.

from config import (
    FULL_CHECKPOINTS_TO_KEEP,
    MIN_SUMMARY_CHECKPOINTS_TO_KEEP,
    MAX_SUMMARY_CHECKPOINTS_TO_KEEP,
)
from utils import SceneDocument, get_checkpoint_full_text, get_checkpoint_summary_text

SUMMARY_GUESS = 160         # tokens a summary that isn't written yet will take, about
KEEP_OF_CURRENT = 1200      # tokens of the current checkpoint that always stay in full


class Plan:
    """text: the scene as it would be sent. summaries / fulls: [(n, text)] in it. To do first:
    collapse: checkpoints to move into the Scene Summary; summarize: those that need their own summary;
    cut: the tokens the current checkpoint may keep, when its start has to be summarised (else None).
    cost: tokens; critical: more than the model can be given."""

    def __init__(self, text, summaries, fulls, collapse, summarize, cut, cost, critical):
        self.text, self.summaries, self.fulls, self.collapse, self.summarize = text, summaries, fulls, collapse, summarize
        self.cut, self.cost, self.critical = cut, cost, critical


class BatchManager:
    def __init__(self, agent):
        self.agent = agent

    def plan(self, scene_text: str, room: int, most: int, collapsed=None) -> Plan:
        """scene_text: what the reader saw of the scene. room: tokens it should stay within if possible;
        most: never more."""
        count = self.agent.count_tokens_string
        doc = SceneDocument(scene_text, lambda t: 0)
        collapsed = doc.collapsed_checkpoints() if collapsed is None else set(collapsed)
        desc = (doc.description() or "").strip()
        story = next((s["text"].strip() for s in doc.sections if (s["header"] or "").lower().startswith("scene summary")), "")
        current = doc.current_checkpoint()

        full, short = {}, {}
        for group in doc.checkpoints:
            n = group["index"]
            if n == current or n in collapsed:
                continue
            f, s = get_checkpoint_full_text(group).strip(), (get_checkpoint_summary_text(group) or "").strip()
            if f or s:                         # (nothing: this reader saw none of it)
                full[n], short[n] = f or s, s
        done = sorted(full)
        keep = max(0, int(FULL_CHECKPOINTS_TO_KEEP))
        older = done[:-keep] if keep else list(done)
        now = doc.full_checkpoint(current).strip() if current is not None else ""
        now = f"# Checkpoint {current} (In Progress)\n{now}" if now else ""

        def text_of(as_full):
            parts = [f"# Description\n{desc}" if desc else "", f"# Scene Summary\n{story}" if story else ""]
            parts += [f"# Checkpoint {n}\n{full[n]}" if n in as_full or not short[n] else f"## Checkpoint {n} (summary)\n{short[n]}"
                      for n in done]
            return "\n\n".join(p for p in [*parts, now] if p).strip()

        shown = (set(done) - set(older)) | {n for n in done if not short[n]}
        text = text_of(shown)
        cost = count(text)
        for n in reversed(older):              # room left: more detail, newest first
            if n in shown or cost > room:
                continue
            more = text_of(shown | {n})
            c = count(more)
            if c > room:
                break
            shown, text, cost = shown | {n}, more, c
        for n in done:                         # critical: even those kept in full
            if cost <= most:
                break
            if n in shown and short[n]:
                shown = shown - {n}
                text = text_of(shown)
                cost = count(text)
        critical = cost > most

        collapse, summarize, cut = [], [], None
        can = older[:max(0, len(older) - max(0, int(MIN_SUMMARY_CHECKPOINTS_TO_KEEP)))]
        if cost > room:
            bare = [n for n in (done if critical else older) if not short[n] and count(full[n]) > 2 * SUMMARY_GUESS]
            over = cost - room - sum(count(full[n]) - SUMMARY_GUESS for n in bare)
            gain, best = 0, 0                  # a paragraph of the Scene Summary instead of its own summary
            for i, n in enumerate(can, 1):
                if best >= over:
                    break
                gain += (count(short[n]) if short[n] else 2 * SUMMARY_GUESS) - SUMMARY_GUESS
                if gain > best:                # (a short summary gains nothing: it stays)
                    collapse, best = can[:i], gain
            summarize = [n for n in bare if n not in collapse]
            saved = sum(count(full[n] if n in shown else short[n]) for n in collapse) + sum(count(full[n]) for n in summarize)
            if critical and cost - saved + SUMMARY_GUESS * (bool(collapse) + len(summarize)) > most:
                cut = max(KEEP_OF_CURRENT, room - (cost - count(now)))      # the current one is what's long
                if not bare:                   # (its start, summarised, comes first; then it's looked at again)
                    collapse = []
        as_summary, limit = [n for n in older if n not in shown], MAX_SUMMARY_CHECKPOINTS_TO_KEEP
        if limit is not None and len(as_summary) > int(limit):
            extra = [n for n in can if n in as_summary][:len(as_summary) - int(limit)]
            if extra:                          # the oldest, in order: nothing older stays behind
                collapse = [n for n in can if n <= max(extra + collapse)]
                summarize = [n for n in summarize if n not in collapse]
        return Plan(text, [(n, short[n]) for n in done if n not in shown], [(n, full[n]) for n in done if n in shown],
                    collapse, summarize, cut, cost, critical)

    def pack(self, blocks: list[str], most: int, enough: int = 1000) -> list[str]:
        """Texts in order, in pieces that each get a paragraph: short ones go together until there are
        `enough` tokens; one longer than `most` is cut between lines."""
        count, out, cur, size = self.agent.count_tokens_string, [], [], 0
        for block in blocks:
            bits = [block]
            if count(block) > most:
                bits, piece, n = [], [], 0
                for line in block.splitlines():
                    c = count(line) + 1
                    if piece and n + c > most:
                        bits.append("\n".join(piece))
                        piece, n = [], 0
                    piece.append(line)
                    n += c
                bits.append("\n".join(piece))
            for b in bits:
                c = count(b) + 2
                if cur and (size >= enough or size + c > max(enough, 1) and c >= enough or size + c > most):
                    out.append("\n\n".join(cur))
                    cur, size = [], 0
                cur.append(b)
                size += c
        return out + (["\n\n".join(cur)] if cur else [])
