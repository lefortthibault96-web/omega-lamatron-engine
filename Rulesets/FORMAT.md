# LAMATRON ruleset pack — format v1

A ruleset is a folder in `Rulesets/`:

```
Rulesets/<id>/
  ruleset.json   ← everything mechanical (this document)
  rules.md       ← plain-language rules, given to LLM players when they decide what to do
```

Pick the active one in `config.py` (`ACTIVE_RULESET`) or in-game with `/ruleset <id>`.
**LAMATRON contains no game-specific code.** A new system should only ever need a new folder.

---

## Top level

```json
{
  "format": "lamatron-ruleset",
  "version": 1,
  "id": "risus",
  "name": "Risus",
  "rules_file": "rules.md",
  "sheet":      { ... },
  "conditions": { ... },
  "tables":     { ... },
  "formulas":   { ... },
  "actions":    { ... }
}
```

## `sheet`: what a character sheet holds

State is stored in each character's **frontmatter**, under the ruleset id, so one sheet can carry several systems:

```yaml
---
risus:
  cliches:
    Barbarian: {level: 4, max: 4}
  conditions: []
---
```

```json
"sheet": {
  "fields": {
    "hp":      { "type": "number", "default": 10 },
    "cliches": { "type": "map", "default": {} }
  },
  "import": [ ... ]
}
```

Field types: `number`, `text`, `bool`, `list`, `map`, `derived`. A `conditions` list is always present.

### Stats typed in the rules text

On the editor's **Rules text** page, a name in brackets (`[Defense]`) creates a stat. The panel beside the text asks what it is, and checks it as you type:

| you type | the stat is |
|---|---|
| `10` | a number starting at 10 |
| `number` | a number with no starting value (asked when first needed) |
| `yes` / `no`, `text`, `text: 1d8`, `list`, `map` | the other field types |
| `con modifier + 10` | **calculated** (`"type": "derived"`) |

A calculation can use `+ - * /`, `//` (divide, rounded down), brackets, dice (`1d6`, rolled each time it's read), stats by id, name or ability name (`con`, `Constitution`, `[Max HP]`), formulas after a value (`con modifier`, `con mod`) or as calls (`modifier(con)`), and `min(a, b)`, `max(a, b)`, `abs(x)`, `floor(x)`, `bonus(attack)` (everything the character's conditions, traits and items add to `attack`).

```json
"defense": { "type": "derived", "name": "Defense", "expr": "con modifier + 10", "from_rules": true,
             "body": { "type": "math", "op": "add", "args": [ { "type": "formula", "name": "modifier",
                       "args": { "score": { "type": "get", "path": "self.con", "default": 10 } } }, 10 ] } }
```

- A calculated stat is never stored on sheets: `actor.defense` / `target.defense` work it out when read, with `self` being that character. The party panel, the character editor and LLM prompts show its current value.
- A character with no sheet has nothing to calculate from, so the GM is asked for the value itself.
- `expr` is what was typed; `body` is what runs. A stat can't be calculated from itself, even through others.
- Bracketed names left undefined become plain numbers when you leave the text or save. Ones you never defined disappear when their brackets do; defined ones are listed under "No longer in the text" until you delete them.

**`import`** (optional) reads stats from the existing Markdown the first time a sheet is used with this ruleset. Each rule is a regular expression (case-insensitive, multiline):

- scalar: `{ "field": "str", "pattern": "STRENGTH\\W{0,6}(?P<value>\\d+)" }`
- map: `{ "field": "cliches", "pattern": "...(?P<key>...)...(?P<level>\\d+)...", "key": "key", "values": { "level": "level", "max": "max" } }`

### Sheets made during play

When an action targets someone with no sheet (an NPC you made up), the GM is asked whether to create one. A new sheet starts empty and has `fill_on_ask: true` in its frontmatter. Each stat the game needs is then asked once and written in, so it's never asked again. Maps and lists (limbs, items, conditions) start from their defaults instead of being asked. Saying no stops the offer for that name until LAMATRON restarts. Undo removes a sheet created that way. Sheets taken off the table (in `Characters/`) can still be targeted by name.

## `categories`: kinds of character

Optional. Split characters into kinds you name yourself (main characters, mobs, bosses…):

```json
"categories": { "main": { "name": "Main characters" }, "mob": { "name": "Mobs" } }
```

- Any sheet field or action can be limited with `"categories": ["main"]`. With no list, it's for everyone.
- A character's kind is stored in its stats as `category` (that field name is reserved). Missing or unknown → the first kind.
- New sheets only get the fields of their kind. LLM players are only offered their kind's actions.
- The party panel shows one group per kind, in this order. Groups can be added, renamed and removed there too (it edits this list), and characters moved between them.
- `"memory": false` on a kind: its members keep no memories (Lamatron's memory slots). Default: they do.
- `"folder": "Mobs"` on a kind: sheets from that character folder start in this kind (one folder per kind).
- `"reasoning": false` on a kind (only with the `fast_decisions` option on, see `options`): its members don't reason; the game rolls on their action table (see `weight` under `actions`). `true` forces reasoning; missing = as their folder says (`Characters/folders.json`). A character's own `reasoning:` in its frontmatter comes first.
- `"player": "you"` or `"ai"` on a kind (*Played by*, in the group's ⚙ at the table): who answers when its members have a choice during an action (`ask_character`, `"casualties": "owner"`), also on the other side's turn. Missing: whoever plays the turn. It doesn't decide who acts: that stays *Do it* or *Let X act*.
- `/g <kind>` (or `/g party, mobs`, or the group picker shown in Group mode) makes one call play the present members of those kinds.
- Any character can be spawned as numbered copies (Goblin 1, Goblin 2…) from the character editor. Each copy has its own stats and remembers `copy_of: Goblin` in its frontmatter. Removing a copy deletes its file; undo brings it back.

## `conditions`, `traits` and `tables`

Conditions come and go during play (`/cond`). Traits are permanent features of a character (`/trait`). Both can carry **modifiers**: named bonuses that actions add up with `modifier_total`.

```json
"conditions": {
  "stoneskin": { "description": "Skin like rock.", "modifiers": { "damage_reduction": 2 } },
  "raging":    { "description": "Shrugs off pain.", "modifiers": {
      "damage_reduction": { "type": "formula", "name": "modifier", "args": { "score": { "type": "get", "path": "self.con" } } },
      "damage": 2 } }
},
"traits": { "thick_skinned": { "description": "", "modifiers": { "damage_reduction": 1 } } },
"tables": { "loot": { "rows": { "goblin": { "gold": 3, "item": "rusty knife" } } } }
```

- A modifier value is a number or a spec. Inside it, `self` is whoever carries the condition or trait (`self.con`).
- Modifier keys are free names, and they apply **by name, automatically**:
  - named like a number stat (`strength: -2`): that stat changes wherever it's read (`actor.strength`, calculated stats, the party panel, prompts);
  - named like a value an action works out (`total_damage: 2`, from a `total_damage = …` line / `set_var`): added when it's worked out, for the character acting;
  - unless the ruleset adds that name up itself somewhere with `modifier_total` (`bonus(…)`): then it counts only there. A `modifier_total` with a `{placeholder}` key (like `{ability}`) makes every stat-named modifier manual.
- The roll line lists what was applied (`Jane strength 14: bleeding -2`).
- A modifier can be a **percentage**: `{"percent": 20}` (or a calculation in place of 20), typed `+20%` in the quick-edit cards. Flat amounts are added first, then all percentages together: (10 + 3) × 1.2. Whole numbers stay whole (rounded to the nearest). Percentages don't count in `bonus()`, which adds up flat amounts only.
- When a ruleset defines `traits`, sheets get a `traits: []` list next to `conditions`.
- `"in_log": false` on a sheet field or a condition: its changes are left out of the roll lines (bookkeeping such as "acted"). They still happen.
- `"show_on_card": false` on a trait hides it from the character's card at the table. It still applies and stays on the full sheet.

### Group entities: several bodies, one sheet

A trait with a `group` entry makes whoever has it a **group entity**: one character (one sheet, one turn) that is several bodies on the battle map, like a unit of soldiers, a swarm or a pack.

```json
"traits": { "coherency": { "description": "A unit that stays together.", "show_on_card": false,
  "group": { "count": "models", "link": 1, "spread": 8, "gap": 1, "foe_gap": 1, "blocks_sight": true } } }
```

| `group` | |
|---|---|
| `count` (needed) | the number stat that says how many bodies there are. Lower it and bodies go from the outside in, never splitting the group; raise it and new ones appear next to the others. At 0 the character is out: off the map, not a target, no turn |
| `link` | each body stays within this many squares of another (1 = next to it), all in one piece |
| `spread` | and within this many squares of every other body |
| `gap` | doesn't end a move this close to another group that has a `gap` too |
| `foe_gap` | nor to a foe, and can't walk through that zone; only a charge (`walk` with `charge`) can |
| `blocks_sight` | its bodies hide what's behind them |
| `casualties` | which bodies go when the count drops during an action: `"outermost"` (default), `"closest"` (to the enemy) or `"owner"` (the owner picks: you click them on the battle map; for a group played by the AI the outermost go). Never splits the group. Changes made outside an action (`/mod`) take the outermost |

Distances, reach and sight go from the nearest body to the nearest body. Moves keep the group together: every body has the whole distance to spend, and the shape is kept where there's room. On the battle map, drag moves the whole group and **Alt + drag** one body (refused if that splits the group). The bodies are kept in `Scenes/Active/battlemaps.json`. In the editor: tick *Group entity* on the trait's card. A lone officer can have a `group` with only a `count`: it then leaves the battle at 0 too.

## `slots` and `items`: equipment, durability, states

```json
"slots": { "weapon": { "name": "Weapon" }, "armor": { "name": "Armor" } },
"items": {
  "chainmail": {
    "name": "Chainmail", "slot": "armor", "durability": 50,
    "stats": { "armor": 4 },
    "modifiers": { "dodge_chance": -5 },
    "states": [ { "at": 75, "name": "dented", "modifiers": { "dodge_chance": -5 } },
                { "at": 30, "name": "torn",   "modifiers": { "damage_reduction": -1 } } ]
  }
}
```

- **Characters carry copies** under `items` in their stats, keyed by name: `Chainmail: {item: chainmail, durability: 37, equipped: true}`. Any catalog field can be overridden on the copy (`stats`, `durability_max`, `slot`…). An entry with no `item` is a one-off item.
- **Durability** is optional; without it the item never wears. At 0 the item is **broken**: no stats, no modifiers.
- **Numeric stats scale** with durability % (armor 4 at 60% → 2, rounded down). `"scale": false` turns that off. Text stats (dice) don't scale; use the `condition` stat (durability %) to scale a damage roll yourself.
- **States** apply at or below a durability %; the lowest matching one wins. Their modifiers, and the item's own, count in `modifier_total` while the item is equipped.
- One equipped item per slot. Items dropped by disarms lie **on the ground** (`Scenes/Active/ground.json`); the party panel lists them, with "Give to…" and discard.

## `formulas`: calculations defined once

A formula is a named calculation with inputs. Actions use it instead of repeating the maths:

```json
"formulas": {
  "modifier": {
    "description": "Ability modifier: (score − 10) ÷ 2, rounded down",
    "inputs": ["score"],
    "body": { "type": "math", "op": "floor_div", "args": [ { "type": "math", "op": "sub", "args": [ { "type": "var", "name": "score" }, 10 ] }, 2 ] }
  }
}
```

Inside `body`, each input is a variable (`{"type": "var", "name": "score"}`). A body can also read stats (`actor.level`), add up modifiers and use other formulas. In an action:

```json
{ "type": "formula", "name": "modifier", "args": { "score": { "type": "get", "path": "actor.{ability}" } } }
```

## `actions`: what players can do

```json
"use_cliche": {
  "name": "Use a Cliché",
  "description": "Shown to the LLM player.",
  "target": "none | optional | required",
  "params": {
    "cliche": { "source": "llm", "description": "...", "choices": { "keys_of": "actor.cliches" } },
    "tn":     { "source": "dm", "type": "number", "label": "TN", "prompt": "Target number?", "default": 10 },
    "weapon": { "source": "sheet", "path": "actor.weapon", "type": "text", "prompt": "Damage dice for {actor}?", "default": "1d6" }
  },
  "requires": { ...spec... },
  "requires_text": "the target's legs at least 50% injured",
  "resolve": { ...spec... }
}
```

- `automatic: true`: never offered to LLM players; the game rolls it itself (see `turn_start`). The GM can still force it with `/check`.
- `nearest` (optional, actions with a target on a battle map): `true`, or a yes/no spec over the actor: only the closest of the possible targets in sight is offered (all of them when equally close).
- `range` (optional, actions with a target): squares, a number or a value spec over the actor (`actor.reach`). On a battle map (the **Battle** view, one grid per map place), only targets that many squares away or closer are offered (1 = next to you; a diagonal counts as one square). Weights and target weights can read `target.distance`. Top-level `"battlemap"` also takes `traits` and `capture` (see *The battle map in rules*). `"battlemap": {"speed": 6}` is how many squares a move goes (a sheet's own `speed` stat wins); on a battle map characters get a built-in `move` action (toward / away from someone or something on the map, or a direction), and the action table a "Move toward" row (toward a foe not next to you yet, tagged `move`, weight `"weights": {"move": 10}`). Characters who reason see an *Around you* list with distances and directions. Each battle map can be squares or hexes (flat-top or pointy-top, the grid picker in the **Battle** view): on hexes, `range`, `speed` and distances count hexes, and objects can have any shape (**Paint its hexes**).
- `"options": {"results_in_scene": true}` (default off): characters read each roll's result in plain words ("Red Whelps: 2 wound(s), 1 down, 3 left"), in the scene, the summaries and their memories. Off, they only read what was said, and you narrate the results.
- `"options": {"speak_after": true}` (default off; "Dice before words" in the editor): the dice are thrown **before** the character speaks. They're then told in plain words what happened, and tell it. What they're told are the action's `tell` steps (see *Specs*); without any, the roll line in plain words. The question is the prompt `after_roll` (see `prompts`). Off: they announce what they attempt, then the dice are thrown. A line that needs no roll is spoken as usual.
- `options` (optional, top level): switches for the whole ruleset, e.g. `"options": {"fast_decisions": true, "world_map": false, "battle_map": false}`. `fast_decisions` (default **off**): off, every character reasons before acting; on, and once at least one AI package exists, characters, groups or folders set to roll skip reasoning and roll on their action table. `world_map` (default on) off: the map is ignored (kept on disk) and the scene's *Where* is plain text. `battle_map` (default on) off: no battle map, distances or moves. Edit them on the **Options** page of the ruleset editor. The ruleset you last used is remembered in `session.json` and loaded at the next start.
- `phases` (optional, top level): the game's rhythm, e.g. combat rounds or a day that ends with income. Edit them on the **Phases** page of the ruleset editor; start one from the phase bar at the table, or `/phase <name>` (`/phase end`, `next`, `round`, `skip`). Each phase:
  - `name`, `description` (how the phase is played: the characters read it while it lasts), `mode` (optional: switch to roleplay / exploration / combat / group while it lasts; the earlier mode comes back after).
  - `order`: `alternate` (sides take turns, see below), `free` (you pick who acts, as without phases), `initiative` (`initiative`: a formula worked out for each character in the scene, highest first, e.g. `actor.dex + roll(1d20)`; `reroll: true` works it out again each round) or `groups` (`groups`: group ids, in order; table order within a group). With an order, the next character becomes active after each turn; after the last one the round ends. Next skips a turn.
  - `order: "alternate"`: one character of a side acts, then one of the next side, each once a round. `groups`: the sides. `first`: who starts, a group, `"roll"` (a roll-off, the default) or `"same"` (as in the phase before). `stages`: `[{"name": "Officers", "if": spec}, {"name": "The rest"}]`, everyone a stage fits acts before the next stage, and the side that finishes a stage first starts the next one. `pick`: a value spec, the highest of the side is proposed first (you can click another of that side). An action can make someone act next, inside the same go, with the `activate` step.
    A stage's `through`: the id of an action, for someone who can go alone **or have someone else act** (an officer's order). Everyone that action can target is then a possible choice too: picking them plays that action first (the officer is done for the round) and they act at once. The action isn't offered by itself while a `chooser` is there.
    Each new round writes a line in the scene ("— The battle, round 2 of 4 —"), and with `victory.score` characters read the score so far.
  - `chooser` (order `alternate`): `{"who": spec, "prompt": "who_next"}`. Each time a side's go comes, one character of that side decides **who goes next**, with that prompt and nothing else: one call, no speech, no action of their own. Their reason is then given to the one who goes, as their orders. `who`: the highest of the side decides, whether they have acted or not; 0 = never. `"actions": true`: they also decide **what** that one does. Each action someone could take is an option ("Blue Stump Gun: Stand by"); the one picked can then only do that, and still chooses the details (where to, which of several targets). An action with nothing left to choose or aim at is done at once, without a call. With one option left nobody is asked. At the table the **What they can do** panel shows the same list and you can pick instead (`/act <who> activate @<name>`). Nobody fits `who` (they're all out): the first in line goes, as without a chooser.
    `prompt` can have `"why": false`: they say who, and no reason.
  - `checkpoint` (any order): when the scene gets a new **checkpoint** on its own. `"round"`: after every round, and when the phase ends; `"end"`: only when it ends; nothing: only when you make one (**New checkpoint**, `/t`). A checkpoint isn't a turn: it cuts the scene in parts, so the part that ends is summarised, the characters keep their memories of it, and their prompts stay short (Settings → Context and summaries says how many stay in full). It comes after the `round_end` steps and before the next round's first line; the result of a `victory` opens the new one. It belongs to the go that ended the round: Undo takes both back. Each one costs a summary (one LLM call, plus one per character who keeps memories), so for short rounds prefer `"end"`.
  - `must_act: true` (any order): on their go a character has to pick one of the actions. *none* (just talk) isn't offered, neither to reasoning characters nor on the action table. Without it, a small model often describes a step or an order in words and picks *none*: nothing happens and the go is used up. Give everyone something they can always do (a "Hold"). A choice that can't be used (no such action, a goal or a target missing, unreadable) is never replaced by a guess: it's written to `Logs/unusable_answers.md` with the prompt, and asked again with the reason, up to *Tries per decision* times (Settings → Model). After that the turn stops and nothing is done.
  - `comment: true` (or the text of that option): whoever decides what to do can first pick *comment* and say something about the last action, asked with the prompt `comment`. It doesn't end their turn: they're asked again right away, without that option. Once a turn, only when there is an action to comment on. Someone who gives or carries out an order isn't asked: they choose nothing, or only the order.
  - `hints` (any order): `[{"if": spec, "text": "…"}]`. Extra guidance for whoever's turn it is, when `if` holds for them, e.g. "nobody to order: move to someone you can order". Read with the GM's words, by a character who decides. Not written in the scene.
  - `victory` (orders `groups` and `alternate`): `{"score": spec, "lost": spec}`, worked out for each side. `lost` is checked after every turn: when only one side is left, it wins and the phase ends. `score` is compared when the `rounds` run out.
  - `rounds` (optional): the phase ends after that many rounds; `next` (optional): the phase that starts when this one ends.
  - `actions`: `{"allow": [...]}` (only these) or `{"deny": [...]}` (all but these): action ids, `#tag`, or the built-ins `move`, `go`, `ask_gm`. Actions that aren't allowed are offered neither to reasoning characters nor on the action table.
  - `hooks`: `phase_start`, `round_start`, `turn_start`, `turn_end`, `round_end`, `phase_end`, each a list of steps run in order, inside the undo step:
    `{"type": "do", "lines": ["/mod {who} gold +2d6", "Text written to the scene."]}` (commands `/mod` `/set` `/cond` `/trait` `/r`),
    `{"type": "action", "action": "charm_check", "against": "main"}` (rolls an action, like `turn_start` at the top level),
    `{"type": "ask_gm", "text": "Anyone changes equipment?", "choices": [{"label": "Yes", "lines": [...]}]}` (no choices: your answer is written to the scene),
    `{"type": "ask_character", "text": "Rest or keep watch?", "choices": [{"label": "Rest", "lines": ["/mod {who} stamina +5"]}, {"label": "Keep watch"}]}` (the character's model picks, with the decision model).
    Turn hooks are for the character whose turn it is; phase and round hooks run once, or `"who": "each"` for each character in the scene. Optional `"kinds": [group]` and `"if": formula` (e.g. `actor.gold < 10`). In lines: `{who}`, `{round}`, `{phase}`.
  The running phase is kept in `Scenes/Active/phase.json`.
  Steps can also be `{"type": "change", "on": "place" | "world" | "who", "path": "alert", "op": "add" | "sub" | "set", "value": formula}`, `{"type": "trait", "on": "place" | "world" | "who", "trait": "cleared", "add": true}` (on `who`: a condition) and `{"type": "spawn", "what": "Prison mobs", "count": formula}` (copies from a roll table, whose entries name sheets, or of a sheet, into the place; `{place.table}` reads a place stat). Phase and round steps can run `"who": "each_place"`: once for each map place (their `if` reads `place.*`).
- `place_sheet` and `world_sheet` (optional, top level): map places and the world as sheets, used only for the map. Edit them on the **Places & world** page.
  - `fields`: `{"alert": {"type": "number" | "text" | "bool", "default": 0, "shown": true}}` (`shown`: written in the characters' prompts). Every place has the place fields; the world has the world fields. Values are kept per game in `Scenes/Active/map_state.json`, and set by hand on the map.
  - `place_sheet.traits`: `{"cleared": {"name": "Cleared", "description": "...", "shown": true}}`, tags a place can have. On a hexcrawl world map (the grid picker in the **Map** view: free places, or hexes flat-top / pointy-top), they are the terrain too: **Paint terrain** gives hexes a trait, every hex next door is a way out (characters read its direction and its shown traits, e.g. "north-east → Hex 6,2, Forest"), an empty hex becomes a place ("Hex 6,2") when someone goes there or it gets painted or named, and characters also read how many hexes away the named places are.
  - Formulas read `place.<stat>` (where the character acting is; in a step, the place the step is about), `target_place.<stat>`, `world.<stat>`, `has("place", "trait", "cleared")`, and who stands in the place: `place.here.all`, `place.here.party`, `place.here.others`, `place.here.<group>`. Actions change them like sheets: `place.alert += 1`, `world.control -= 5`, `add condition "cleared" to place` (a place trait). So do the commands `/mod place alert +1`, `/set place:Cellblock_1 waves 3`, `/trait place +cleared`, `/mod world control -5`, and `/spawn <table or sheet> <count or dice> [at <place>]`.
  - `place_sheet.party`: groups that make the party (none: everyone but characters spawned by steps, who stay in their place when the scene moves on). `place_sheet.down`: a formula (on `actor`) for characters who no longer count as standing, e.g. `has("actor", "condition", "downed")`.
  - `place_sheet.events`: steps about one place, checked after each thing that happens at the table: `enter` (the first of the party comes in), `leave` (the last one goes), `turn` (after each character's turn there), and `when`: `[{"name": "Wave down", "if": formula, "steps": [...]}]`, run when the formula turns true while the party is there (not on coming in). An undo never makes a place event fire again.
- `aim` (optional, actions with a target): `"foes"`, `"friends"` or `"any"` (default). Characters in the same kind (group) are friends — everyone is their own friend — and those in other kinds foes; targets that don't fit are left out, for the action table and for characters who reason (who see each target marked friend or foe). No kinds = everyone is "any". In the editor: the **Friend or foe** page (all actions at once) or an action's **Targets** tab.
- `info` (optional): a live fact about the action, a value spec that gives a text. Characters who reason read it after the description ("right now: …"), and it shows in the **What they can do** panel. Use it for what the description can't say: what's in reach, the odds. Empty text = nothing shown. Example: `"info": {"type": "formula", "name": "objectives_near", "args": {"far": 12}}`.
- `target_weight` (optional, actions with a target): a value spec over the actor and the target; none = 1. A target whose weight is 0 or less isn't a target of this action right now (Heal: `target.max_hp - target.hp` leaves out the unhurt). The actor itself can be a target only of actions that have a `target_weight`. Characters who reason get each action's targets sorted by it, most wanted first; the action table rolls the target with it. `target_info` (optional): what characters who reason see about each target, with stats in braces: `"{target.hp}/{target.max_hp} hp"` → *targets now: Rex (2/10 hp), Jane (7/10 hp)*. An action that needs a target and has none left isn't offered. In the editor: the **Targets** tab.
- `weight` (optional): a value spec over the actor, used for characters that don't reason. Instead of the decide call, the game rolls twice: first the action, among those **available right now** (`requires` holds, a target is left if one is needed), weighted by `weight`; then its target, weighted by `target_weight`. A weight of 0 or less leaves the action out. No weight = the ruleset's `"weights": {"default": 10}`; just talking has `"weights": {"talk": 10}`. Arguments the player would pick are picked at random among their choices (an action whose argument has no choices and no default is left out). The LLM still speaks the line. In the editor: the **Weight** tab. `/actions <who>` shows what's available and both tables with their chances.
- `tags` (optional): words like `["aggressive", "melee"]` that **AI packages** (notes in `AI packages/`, shared by every game) use to make actions likelier or rarer for characters that don't reason: a Brute has `aggressive: 3`, a Mage `melee: 0.1`. Top-level `"strength"` (a value spec over `target`, e.g. `target.hp * target.level`) is what packages that prefer the strongest or weakest target compare. A character's package comes from its frontmatter (`ai: Brute`), else its kind (`"ai": "Brute"` on the category), else its folder (`Characters/folders.json`). In the editor: the action's **Weight** tab.
- `requires` (optional): a yes/no spec; the action can only be used when it's true. It can look at the actor and the target. LLM players are only offered the action when it works on someone at the table, with the list of those targets. If it's used anyway, the roll card says **Not possible** (with `requires_text`) and nothing happens. In the editor: the **Only available when** tab.

- `source: "llm"`: the player picks it. `choices` can be a list, `{ "keys_of": "<path>" }`, `{ "list_at": "<path>" }` or `{ "goals": […] }` (a reason to move, see *Goals*) or `{ "moves": true }` (everywhere the actor can head to on the battle map: `toward X`, `away from X`, a direction; you can also pick a square on the map, `to 12,9`). Invalid picks are fuzzy-matched, or the GM is asked.
- `source: "dm"`: the GM is asked at the console, **only when the spec actually needs it**.
- `source: "sheet"` with `path` (e.g. `"actor.weapon"`, `"actor.cliches.{cliche}.level"`): read from the sheet automatically. If it isn't there (a character without a sheet, an empty field), the GM is asked with `prompt` / `default`.
- Params are typed `number`, `text` or `bool`.

## `house_rules`: choices left open

```json
"house_rules": { "charge_reroll": { "name": "Short charges", "description": "…", "value": "automatic",
  "choices": { "automatic": "re-rolled without asking", "ask": "the unit decides" } } }
```

Switches of your own, changed on the **Options** page of the editor. Actions and formulas read the one in force as `rules.charge_reroll` (a text, e.g. `if rules.charge_reroll == "ask":`). No `value`: the first choice. New ones are added in **Raw JSON**.

## `turn_start`: rolls at the start of a turn

```json
"turn_start": [ { "kinds": ["mob"], "action": "charm_check", "against": "main" } ]
```

When the turn of a character of one of `kinds` starts (no `kinds` = everyone), the game resolves `action` (skipped silently when its `requires` isn't met) with them as the actor, before the LLM decides what to do. `against` is a kind: the target is the first character of that kind at the table, and the roll is skipped if there's none. The roll line goes into the scene, and undo / try again cover it. Typical use: the action gives or removes a condition (`friendly`), and other actions check it in `requires`. In the editor: the **Start of turn** page.

## `profiles` and `battles`: ready-made units and set-ups

```json
"profiles": { "fodder": { "name": "Fodder", "description": "…", "stats": { "models": 12, "move": 6 }, "traits": ["coherency"] } },
"battles": { "long_march": { "name": "A Long March", "description": "…", "w": 48, "h": 48, "phase": "opening",
  "objects": [ { "name": "Bog", "kind": "terrain", "x": 4, "y": 33, "w": 9, "h": 9, "traits": ["dangerous"], "note": "…" } ],
  "units": [ { "profile": "fodder", "group": "red", "name": "Red Fodder", "at": [24, 42], "set": { "weapon": "missile" } } ] } }
```

- `/battle <id>` (or ⚔ on the phase bar): makes a sheet at the table for each unit, draws this scene's battle map, has everyone else step out of the scene and starts the `phase`. One undo step. `/battle end` puts the units aside and brings the others back. Only sheets made from a profile are touched.
- **Your own troops come back.** A unit you renamed, described or gave a picture stays that unit: `/battle <id>` again takes the sheets that are at the table, then those put aside (`Characters/_Troops/<ruleset>`), and only makes the ready-made unit when one is missing. A sheet fits a place in `units` by the place it had last time (`battle`, `battle_unit` in its frontmatter), else by name, else by profile and group. Units you added with `/unit` come along, near the middle of their side.
- What goes back to its starting value: conditions, and every stat the rules change in play (found by itself: what a `modify` / `change` step or a `/mod` / `/set` line writes to). The rest of the sheet stays as you edited it. `"keep": true` or `false` on a sheet field decides otherwise. The starting value is the profile's, then the unit's `set`, then the sheet's own `start` line in its frontmatter: `start: models=14 panic=1`.
- `/unit <profile> <group> [name] [stat=value …]` adds one unit, e.g. `/unit brutes red "Mud Guard" weapon=missile`.
- `x`, `y` and `at` count squares from 1, as the battle map shows them. A group forms up around its `at`.

## Goals: moving for a reason

A list of places ("toward X", "away from Y") says nothing about why one would go there. With goals, a character picks **what it's trying to do**; the game only offers what makes sense right now, says what would come of it, and finds the squares that do it.

```json
"battlemap": { "goals": {
  "take":  { "text": "take {goal}", "to": "objective", "how": "reach", "within": 1, "held": false, "far": true },
  "shoot": { "text": "get {goal} in range", "to": "foes", "how": "aim", "within": { "type": "get", "path": "actor.range" } },
  "cover": { "text": "get behind {goal}", "to": "#cover", "how": "cover", "max": 2 }
} }
```

and on an action's parameter:

```json
"to": { "source": "llm", "description": "What you are trying to do with this move",
        "choices": { "goals": ["shoot", "take", "cover"], "distance": 6, "range": { "type": "get", "path": "actor.range" } } }
```

They then read, for instance: *take Objective 5: 12 squares, you probably get there; then 9 from the nearest enemy; WARNING: crosses South bog (dangerous), avoiding it makes it 17 squares*. Their *Around you* list says who the nearest enemy is (several when equally close). Every fact comes from trying the move on a copy of the map.

A goal:
- `text`: what it's called; `{goal}` is who or what it's about. Two goals can't have the same text.
- `to`: `foes`, `friends`, `self` (nobody), a kind of object (`objective`) or `#trait` (`#cover`).
- `how`: `reach` (end within `within` squares), `inside` (the whole group ends in it), `aim` (it becomes the closest foe in sight, within `within`; only offered when that works and needs a move; with `"whole": true` every body of the group ends in range when the move allows it, else as many as it can, by the shortest way, so that losing one on the way doesn't cancel the shot; without it, the first of them is enough), `cover` (it stands between them and the closest foe), `away`, `stay`.
- `within` (value, default 1) and `if` (value; target = the one it's about, when it's a character).
- `far: true`: also offered when it's too far for this time, as a step that way. `held: false`: not the ones their side already holds. `contested` (objectives, by the `capture` rule): `false`: only where no foe stands, `true`: only where some do. Two goals then keep the names honest: "take {goal}" and "contest {goal}" (a model believes the name of an option more than the note under it). `once: true`: not when it's already so for one of them (already in some officer's range). `max` (3): at most so many, nearest first; whatever their orders name is always offered.

The parameter's `choices`: `goals` (in this order), `distance` (what to count on), `sure` and `most` (at least, at best, when the distance is rolled: "only with a lucky roll"), `range` (how far they shoot afterwards; leave it out when they don't), `foe_info` (a text formula over the actor and, as the target, the foe they'd shoot from there, with everyone standing as after the move: whether it shoots back, for instance), `any_target` (a yes/no: they may shoot a foe that isn't the closest, like sharpshooters; the goals then list everyone they could shoot from there. To let them choose after the move: `ask_character` with `"choices": {"targets": distance, "prefer": name, "info": text formula about each}`, the foes in sight and within that distance; with one of them, or when the preferred one is among them, nothing is asked), `only_if` (`{goal id: formula}`, true or false over the actor and, as the target, the one the goal is about: in this action only, that goal is offered when it's true; e.g. no "close in on" someone they're sure to reach with a charge), `needs_target: true` (with `range`: only the moves after which the closest foe in sight is in range; when there's none, the action isn't offered at all). `ask_character` takes the same, with `also`.

Give the answer to `walk` as its `how`, with the distance really rolled: the squares are worked out then. Bad ground is walked around when that costs little.

**Avoiding bad ground.** When a move would still cross some, the character can choose to go round it. Give the action a second parameter about the first:

```json
"route": { "source": "llm", "label": "bad ground", "description": "When the move you pick crosses dangerous terrain", "choices": { "avoid": "to" } }
```

- The goal then says what both ways come to: *take Objective 5: 12 squares, you probably get there; then 9 from the nearest enemy; WARNING: crosses South bog (dangerous), avoiding it: 17 squares, about 2 goes; then 14 from the nearest enemy*. `route` is answered with *Go around it* or *Go straight through*. It's only asked when one of the goals offered crosses bad ground, and only counts for a goal that does.
- An action that gives an order has its own, about the order: `"choices": {"avoid": "order"}`. The officer decides, the unit isn't asked.
- Without such a parameter (and in `ask_character`, which has one answer), the goal is in the list twice instead: *take Objective 5* and *take Objective 5, avoiding dangerous terrain*.
- Whoever goes round never sets foot in it, not one body of the group, even when the dice give them less than hoped (ground they already stand in is the exception: they walk out). When round is no longer than through, they go round without asking. When there's no way round, the warning says so.
- `"battlemap": {"avoid": {"trait": "dangerous", "text": "{move}, avoiding dangerous terrain", "yes": "Go around it", "no": "Go straight through"}}` is the default: the objects with that trait, how the move is called then, and the two answers. `"avoid": false` turns it off.

**Being a target.** `"battlemap": {"threats": {…}}` warns characters about the foes that could go for them:

```json
"threats": {
  "who":   { "type": "has", "target": "actor", "kind": "trait", "name": "officer" },
  "reach": { "type": "get", "path": "actor.range" },
  "now":   "You are the closest target of {foes}.",
  "new":   "would make you the closest target of {foes}",
  "still": "you'd still be the closest target of {foes}",
  "safe":  "this move would put you in safety"
}
```

- `who` (yes/no, about the actor): who is warned; left out: everyone. `reach`: how far a foe can go for someone, worked out with **that foe as the actor**. `any` (optional, same actor): that foe picks whoever it likes in reach, not only the closest (sharpshooters).
- A foe goes for the closest one it sees (several when equally close). Someone out of its sight or reach isn't a target.
- `now` (and `now_any`, for the foes with `any` when they aren't its closest) is told on their go, before they choose anything. `new`, `still`, `new_any`, `still_any` and `safe` go with each goal, about where that move would leave them. A text left out isn't said. Nothing at all without `reach`.
- In formulas: `@board(ask: "threats")` is the names of the foes whose closest target they are (with `any: true`: those who can pick them anyway), empty when there are none.

You can still click a square, or use `toward X`. Edited in **Friend or foe · reach**, and on the action's parameter (*a reason to move*).

## Orders: one decides, another does it

An officer's order is an ordinary action with one special parameter:

```json
"give_order": {
  "name": "Give an order", "target": "required", "aim": "friends", "range": 6,
  "must": true,
  "who": { "type": "has", "target": "actor", "kind": "trait", "name": "officer" },
  "prompts": { "target": "which_unit", "order": "which_order" },
  "params": {
    "order":  { "source": "llm", "label": "order", "choices": { "orders_for": "target" } },
    "follow": { "source": "llm", "label": "and you", "choices": ["Go along", "Stay where you are"] }
  },
  "resolve": { "type": "activate", "target": "target", "order": { "type": "param", "name": "order" } }
}
```

- `"choices": {"orders_for": "target"}`: every action the target could take right now, complete, one label each ("March: take Objective 5", "Volley Fire at Red Fodder"), with the same facts a move or a target has. Actions that are orders themselves, `automatic` ones and those with a detail that can't be listed are left out.
- `activate` with `order`: the target acts next and does **exactly that**. Nothing is asked of them, they only speak. The human who plays the one ordered clicks **Carry it out**; someone giving an order by hand can also pick "March (you choose when they go)".
- The other parameters with a fixed list (`follow`) are answered in the same call as the order. Keep the answer on the target's sheet (`target.follow = $follow`) to use it in their action.
- `prompts` (optional): the ruleset's prompts for "who gets the order" (asked only when several could) and "which order". `{about}` is the target in the second one. Without them, a plain list.
- `must: true` (any action): as long as it's possible, nothing else is offered. `anyway: true`: offered even then.
- `order_note` (any action, optional): one line for whoever orders it, among what they're told before they speak: "{actor} shoots the closest enemy in sight, whoever that is" (`{actor}` is the one who carries it out). A formula that gives a text works too. It keeps them from promising something the rules don't do.
- `who` (any action, optional): a yes/no spec, who this action is ever for. The lists say "can give an order to: …", "nobody to give an order to right now: acts alone" for those only.
- The officer speaks, then the unit: two turns in one go. In the editor: **Actions** → the action → More settings.

## `prompts`: your own questions to a character

```json
"prompts": {
  "who_next": {
    "name": "Who goes next",
    "parts": { "stats": false, "surroundings": false },
    "text": "You command the {side}. Decide who goes next.\n\n{options}",
    "each": {
      "values": { "fire": { "type": "can", "action": "volley" } },
      "lines": ["{description}", "{actor.models} models left", "could fire at: {fire}"]
    },
    "result": "{who} chooses {choice}. {why}"
  }
}
```

A character's model gets this prompt and answers with one of the options and a short reason. Three things use one: a phase's `chooser` (who goes next), an order (see *Orders*), and the `ask_character` step (`"prompt": "id"`, where `{question}` is the step's text). Edited in **Prompts**, with a preview of the whole prompt for the game as it is.

- `parts`: the usual pieces of the prompt, all in unless `false`. System side: `system`, `character_instructions`, `rules`, `mode`, `phase`. User side: `scene`, `scene_state`, `description` (the sheet's text), `stats` (the sheet's numbers), `memories`, `surroundings`, `gm` (what you typed). The scene is cut to what fits.
- `text`: what is asked. `{options}` is the list (added at the end if you leave it out); also `{who}`, `{side}`, `{round}`, `{phase}`, `{question}`.
- `each`: what is said about each option, when it's a character. `values`: name → value spec, worked out with that character as the actor (and the one who decides as the target). `lines`: templates, with `{name}` for a value, `{actor.stat}`, `{description}`, and `{note}` (who would order them, or why they can't go yet). When the option is an action (`"actions": true`): `{action}` (its name), `{about}` (its description), `{targets}` (whom, where, and its `target_info`), and `doing` (its id) to use in `values`. A line whose value is empty or 0 is left out. `ordered`: lines about each unit the option could give an order to (that unit is the actor), under the option's own. The `can` spec and the `board` questions `reachable` and `new_targets` are made for this.
- `result`: the line written in the scene (`{who}`, `{choice}`, `{why}`).
- `why: false`: only the choice is asked, no reason.
- `waiting`: the heading above the options that are listed but can't be picked (default "Not possible right now:"). `"waiting": false`: they aren't told about those at all (you still see them in the panel).
- `{last_action}` in `text`: the last roll line of the scene and its effects, if the character saw it.

The id `comment` is special: it's what the **Comment** button (and `/comment [@Name] [direction]`) asks the selected character. The answer is a line of speech, not a choice, so `each` and `result` aren't used. It isn't a turn: no action, no roll, and whoever's go it was still has it. Without a `comment` prompt, a built-in one is used.

A character's reply ends where it starts writing a result or a dice line of its own ("(Durg — Attack → Jane: …)", "🎲 …"): that part is cut, whatever the prompt.

The id `after_roll` is special too: with the option `speak_after`, it's what a character is asked once the dice are thrown. `{action}` is the action, who it really hit and who ordered it, `{results}` what the rules told them, one line each. Also a line of speech. Without it, a built-in one is used.

## The battle map in rules

```json
"battlemap": { "speed": 6, "traits": { "cover": { "name": "Cover" } }, "capture": { "range": 1, "trait": "follower" } }
```

- `traits`: more traits for map objects, next to the built-in `impassable`, `blocks_sight`, `difficult`, `dangerous`. They do nothing by themselves; rules ask for them with `board`.
- `capture`: objects of kind *objective* are held by a side. After each action or move, a side with someone within `range` squares (who has `trait`, when given) takes it; with two sides there nobody holds it; with nobody there it stays as it was. `"when"` (optional): `"turn"` (default) looks only at where everyone stands once the whole go is over; `"move"` looks each time a move ends, so a unit whose action has several moves (a march, then a free dash) or that makes another run takes an objective it stopped at and keeps it when it goes on. Passing by without stopping never counts. `"says": {"take": "you'd take {objects}", "contest": "you'd only contest {objects}: {foes} is there too"}` (optional): said with each goal about where that move would leave them, when it's the case.
- The `board` spec asks the map something. `from` is `"actor"` unless you say otherwise, `to` is `"target"`; both take a role or a name.

| `ask` | gives |
|---|---|
| `distance` | squares between the two (1 = next to each other) |
| `sees` | yes/no |
| `closest` | yes/no: `to` is the closest foe in sight |
| `inside` | the share (0 to 1) of `from`'s bodies standing in objects with `trait` |
| `behind` | the share of `from`'s bodies with an object with `trait` between them and `to`, no more than `within` (3) squares from them |
| `owned` | how many objectives the side holds (`side`: a group; else the actor's, or the side being scored) |
| `standing` | how many of the side are still on the map (with `trait`, when given) |
| `reachable` | a text, for prompts: the objects of `kind` (or with `trait`; `foes` and `friends` are kinds too, and several can be given: `"foes, objective"`) that `from` can get `within` (1) squares of, moving up to `distance`: "Objective 5 (7 squares away, held by the enemy, WARNING: crosses South bog (dangerous))". Optional: `beyond` (only what's further than that), `most` (at most so many of each kind, nearest first), `held: false` (not those its side already holds), `contested: false` / `true` (objectives: only where no foe stands / where some do) |
| `new_targets` | a text, for prompts: the foes that would become the closest in sight, `within` range, after a move of up to `distance`, and aren't already; same warning |

Without a battle map, `board` gives `default`, else a harmless answer (distance 0, sees yes, the rest 0).

Formulas can be given a role as an input: in a formula with the input `who`, `{who}.models` is that character's stat, `has("{who}", …)` checks them, and `"{{who}.name}"` is their name in a text.

## You play too

The **What they can do** panel shows the active character's actions right now, with targets, distances and choices: the same list a reasoning character gets, and why the others aren't possible. **Do it** takes their turn without the LLM (hooks, turn order and undo work as usual). **Let X act** leaves the turn to them, so each side can be yours or the AI's, turn by turn. `/act <who> <action> [@target] [param=value]` does the same.

## Specs: how an action resolves

A spec is a JSON tree. Literals (`3`, `"text"`, `true`) are allowed anywhere. Strings may contain `{placeholders}`: a param name, a variable, `actor`, `target`, `outcome`, or a path like `actor.cliches.{cliche}.level`.

| type | fields | returns |
|---|---|---|
| `constant` | `value` | the value |
| `text` | `template` | rendered string |
| `param` | `name` | the param (asks the GM if needed) |
| `get` | `path`, optional `default` | value at `actor.…` / `target.…` / `vars.…` / `ground.…` (and `self.…` inside a modifier). Missing (e.g. an NPC with no sheet) → `default`, else the GM is asked |
| `set_var` / `var` | `name`, `value` | store / read a variable |
| `dice_roll` | `formula` **or** `count`, `sides`, `modifier`; `label` | the total (recorded in the roll line) |
| `dice_pool` | `count`, `at_least`, `sides` (6), optional `beyond`, `ones`, `label` | how many dice show `at_least` or more; a 1 always fails. `at_least` above the sides (7+ on a d6): with `beyond`, a die on its highest face is rolled again and needs `beyond`; without it nothing succeeds. `ones`: a variable that gets the number of unmodified 1s |
| `repeat` | `steps`, `until`, optional `max` (20) | does the steps at least once, then again until `until` is true |
| `board` | `ask`, and see *The battle map in rules* | number or yes/no |
| `walk` | `distance`, and `how` (`"toward X"`, `"away from X"`, `"north"`, `"to 12,9"`) or `charge` (who it may touch); `who` (actor), `trait` (dangerous) | squares moved. Sets the variables `moved`, `contact` (a charge reached its target), `met` (they got where they wanted to go, or did what the goal says), `toward` (with a goal about a foe, like "get Durg in range": that foe; else empty) and `crossed` (how many objects with `trait` it went through) |
| `flee` | `distance`, `who` (actor), `from` (target), `trait` | runs straight away, through anyone, at least that far and until it's clear. Sets `moved`, `crossed`, `crossed_groups` (groups run through) and `edge` (it hit the map's edge or something impassable) |
| `activate` | `target`, `order` (optional) | they act next (an `alternate` phase: in the same go; the actor itself: once more). With an `order`, they do exactly that (see *Orders*) |
| `tell` | `text`, `who` (actor) | nothing happens in the game: that character is told this, in plain words, for what they say after the dice (option `speak_after`). As text: `@tell(text: "You shoot and hurt nobody.")`. Only about what matters to them: what they managed, who fell, what went wrong |
| `ask_character` | `who` (actor; a role or a name), `text`, `choices: ["Follow", "Stay"]` or `{"goals": […], "distance": 6, "also": ["Stay here"]}` (see *Goals*), or `{"moves": true, "also": ["Stay here"]}` (everywhere they can go on the battle map, as it is at that moment; you can also click a square), `prompt` (a custom prompt's id, optional), `for` (the goals are those of that character instead: an officer choosing where a unit goes) | the label they pick (ready for `walk`'s `how`), also written under the roll line. Their group's *Played by* says who answers (else whoever plays the turn): you're asked, or that character's model picks (or chance, if they don't reason) |
| `can` | `action`, `who` (actor), `on` (anyone) | a text: who they could use that action on right now ("Durg (3 squares north)"), "yes" for an action without a target, empty when it isn't possible. `on` (a name, or `target`): only about that one, so empty means they can't use it on them |
| `stop` | `label` (optional) | the action ends here, even from inside a formula; what it did so far counts, and `label` becomes its outcome |
| `board` `objectives` | `contested` (yes: those contested instead), `charge` (who), `distance`, `gone` (who) | a text, by the `capture` rule: the objectives `from` would take where it stands. `charge`: as if it had charged that one first (a name, `target`, or `closest`), going at most `distance`. `gone`: as if that one weren't there any more. So a charge can say what winning means: contested now with `charge: target`, taken with `charge: target, gone: target` |
| `board` `targets` | `distance` | a text: the foes in sight and within `distance`, closest first: "Durg (7 squares away), Jane (9 squares away)" |
| `retarget` | `prefer` (a name, optional); `any` (yes/no) and `range`: the preferred one is taken even when it isn't the closest, if it's in sight and in range | the target becomes the closest foe in sight, e.g. after a move (of several equally close ones, the preferred one); gives the name, or an empty text |
| `math` | `op`: add, sub, mul, div, floor_div, mod, min, max, abs; `args: [...]` | number |
| `condition` | `op`: `>=` `>` `<=` `<` `==` `!=`; `left`, `right` | bool |
| `logic` | `op`: and, or, not; `args` | bool |
| `if` | `condition`, `then`, `else` | branch result |
| `sequence` | `steps: [...]` | last step |
| `ask_dm` | `prompt`, `kind` (number/text/bool), `default`, `choices`, `label` | the GM's answer |
| `table` | `table`, `key`, optional `column`, `default` | row or cell |
| `formula` | `name`, `args: {input: value}` | the result of one of the ruleset's formulas |
| `modifier_total` | `target` (actor/target/`self`/a variable holding one), `key` | sum of that key over the target's conditions and traits; the breakdown is added under the roll line. NPC with no sheet → 0 |
| `has` | `target`, `kind` (condition/trait/item/equipped), `name` | bool. `item`: carries it (name or id). `equipped`: has a working item in the slot named `name`. For an NPC with no sheet, the GM is asked |
| `item_stat` | `target`, `slot`, `stat`, optional `default` | the stat of the item equipped in that slot, scaled by durability. Specials: `condition` (%), `durability`, `state`, `name`. Nothing there or broken → `default` (else 0) |
| `wear` | `target`, `slot`, `amount` | lowers that item's durability (state and breaking follow) |
| `disarm` | `target`, `slot`, `to` (ground/actor/bag) | takes the item out of the slot: on the ground, to the actor, or unequipped |
| `equip` | `target`, `item` | readies one of their items (name or id); whatever was in that slot goes to the bag |
| `pick_up` | `target`, `item`, `equip` (default true) | takes an item from the ground |
| `leave_table` | `target` | that character leaves the scene once the action is done: their sheet moves off the table (to `Characters/`). Undo brings them back. No sheet → reported for the GM |
| `modify` | `target` (actor/target), `path`, `op` (add/sub/set), `value`, `min`, `max` | new value. Applied to the sheet; with no sheet it's reported for the GM to track |
| `add_condition` / `remove_condition` | `target`, `condition` | — |
| `outcome` | `label`, optional `text` | sets the result shown in the roll line |
| `log` | `text` | adds a line under the roll line |

Effects apply **automatically** once the whole action resolves. `/undo` reverts the roll line and every sheet change. `try again` replays the turn, offering your earlier answers as defaults.

These spec names mirror the node editor's `toSpec()` output, so packs can later be exported from the editor instead of written by hand.
