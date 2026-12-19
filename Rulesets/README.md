# Programming rules for LAMATRON

A guide for writing a ruleset, by hand or with the editor, for a person or an AI assistant.
`FORMAT.md` (next to this file) is the full reference: every field, every step type. This file shows how to use them, in order, with an example that has been loaded and rolled in the game.

---

## 1. The one rule

**A ruleset is data, never code.** LAMATRON has no game-specific Python. A new game system is a new folder in `Rulesets/`:

```
Rulesets/<id>/
  ruleset.json   everything the game calculates: stats, actions, conditions, phases…
  rules.md       the rules in plain words, read by the characters' model when they decide what to do
```

If a rule seems to need a change to the Python files, it is a missing feature of the format. Write that down and ask for it; don't patch a `.py` file for one game.

- **id:** lowercase letters, digits, `-` and `_` (`mini6`, `d100s`). It is the folder name and the key under which stats are stored in character sheets.
- **Freeform** is not a folder: it's built into LAMATRON (play without a ruleset, the GM decides). It is the default, can't be edited or deleted, and `freeform` is not a free id. To build on it, use **New ruleset…** and start from a copy.
- **Ids inside the ruleset** (stats, actions, conditions, formulas) are lowercase with `_`: `max_hp`, `catch_breath`. The `name` fields are what people read.

## 2. Two ways to write it

| | The editor (**Edit rules** in the web UI) | `ruleset.json` by hand |
|---|---|---|
| For | most work, and the person running the game | big changes, copying between rulesets, an AI assistant working on files |
| Checks | as you type; problems are listed at the bottom, and Save refuses broken ones | only when loaded: open it in the editor, or `/ruleset <id>`, and read the problems it prints |
| Logic | **text** (section 4) in quick-edit cards and formula fields, blocks in the action pages | JSON **specs** (`FORMAT.md`, *Specs*) |

Both produce the same JSON. The text syntax in section 4 is just another way of writing specs, and the editor converts in both directions, so a rule can be written as text and saved as JSON.

Start a new ruleset from the editor: **New ruleset…** then OK to copy the open one, or Cancel to start empty. Copying a ruleset that is close to the game you want is the fastest start.

## 3. Build order (worked example: *Mini d6*)

Work in this order: each step uses what the earlier ones defined. The example is a tiny system. Every character has Might, Agility and Wits, checks are 2d6 + a stat, and a character at 0 hp is down.

### Step 1: `rules.md` first

Write the rules as you would explain them at the table. The characters' model reads this, together with each action's `description`, to choose what to do. It never sees the JSON.

```markdown
Mini d6 is a small, fast game. Every character has three stats, usually 1 to 4: **Might** (strength,
fighting), **Agility** (speed, dodging) and **Wits** (thinking, healing).

- **Checks:** roll 2d6 and add the stat. Meet the GM's difficulty to succeed: easy 6, hard 9, heroic 12.
- **Fighting:** roll 2d6 + Might against 7 + the target's Agility. A hit does 1d6 damage, minus the target's armor.
- **At 0 hp** a character is down and out of the fight until a friend patches them up.
```

In the editor's **Rules text** page, writing `[Might]` creates the stat and asks what it is (`2`, `number`, `con modifier + 10`…). That is the quickest way to do step 2.

### Step 2: the sheet (what a character has)

The characters are entities of a kind of yours; that kind's `stats` are the character sheet (**Entities** page):

```json
"entities": { "character": { "name": "Character", "for": "characters", "stats": {
  "might":   { "type": "number", "default": 2, "name": "Might" },
  "agility": { "type": "number", "default": 2, "name": "Agility" },
  "wits":    { "type": "number", "default": 2, "name": "Wits" },
  "hp":      { "type": "number", "default": 10, "name": "HP" },
  "max_hp":  { "type": "number", "default": 10, "name": "Max HP" },
  "armor":   { "type": "number", "default": 0, "name": "Armor" },
  "conditions": { "type": "list", "default": [] }
} } }
```

Items and things on the battle map are entities too, with kinds of their own (`"for": "items"`, `"for": "map"`): their stats, starting traits and rules are written the same way. Older files keep the sheet in `"sheet": {"fields": …}`; it still loads.

- Values live in each character's frontmatter, under the ruleset id (`mini6: {might: 3, …}`). A character gets the defaults the first time the ruleset is used.
- A stat worked out from others is `"type": "derived"` (`FORMAT.md`, *Stats typed in the rules text*). It is never stored, so it can never be out of date.

### Step 3: conditions and traits (things a character *is*)

```json
"conditions": {
  "down":   { "description": "Out of the fight until healed." },
  "shaken": { "description": "Hands trembling.", "modifiers": [ { "type": "stat", "stat": "attack", "value": -2 } ] }
}
```

Conditions come and go (`/cond Durg +shaken`); traits are permanent. Each holds a list of **modifiers**, added on its card with *+ add a modifier*: change a stat, add to or replace the description, how a stat reads, hide a stat, how it is shown, group entity. A *Change a stat* modifier is a named bonus:

- named like a stat (`might -1`): that stat changes everywhere it's read;
- any other name (`attack -2`): counted where an action adds it up with `bonus("actor", "attack")`, or added to a value of that name the action works out (`attack = …`).

Everything a card does is in one list on it, *What it does*, with one *+ add…* menu. A condition or trait can also run its own steps when they get it, at the start or end of each round, or when it goes (`"on"` in FORMAT.md).

A card can also **react** while an action resolves: "In Charge, when its charge roll is known, if whoever acts has it: roll again". Put the rule on the weapon, trait or condition it belongs to, not an "if they have X" inside the action. The moments (rolls, values, outcomes, start, end) are found in the action by themselves; the action's page lists who reacts there under *Reacting here*, where you drag to set the order. See "Reactions" in FORMAT.md.

A card can also pick **which prompt** its words go in ("Add to the description": *in the prompt*), and give them a line of their own there; on the **Prompts** page each prompt is one list of parts (what goes in, the question, what is said about each option, what is written in the scene), only those in use, with *+ add…* for the others; *In order, with the cards' lines* lists the prompt's own text and the cards' lines, to drag. "Use another prompt" switches someone's turns to another prompt (turned into a sheep, they get the sheep prompt). Stats have a *What it does* list too ("You are strong" only when strength is 5 or more), and so do the traits and kinds of things on the battle map: their line in *Around you* ("you could take it this turn"), whether they block walking or sight, cost double movement or can be held, and what happens when someone moves in, out, or starts their turn inside.

A trait can also **need a setting where it's given** (`asks`): the Objective trait asks "how is it captured?" (by standing in it, or next to it) and says on its own card what each choice does; whoever gets the trait (a building, a statue, a character) sets it right there, and the ruleset check reports one left unset.

The roll line shows what applied: `Durg attack: shaken -2`.

### Step 4: formulas (maths used more than once)

```json
"formulas": { "check": { "description": "2d6 + a stat", "inputs": ["score"],
                         "body": <the text: roll(2d6, "roll") + score> } }
```

Actions call it as `check(actor.might ?? 0)`. A formula with several inputs is called with names: `clamp(value: x, low: 5, high: 95)`. Changing the formula changes every action that uses it.

### Step 5: actions (what characters can do)

Each action has a short `description` for the model, who it can target, its parameters, and how it resolves:

```json
"check": {
  "name": "Check",
  "description": "Try something risky with Might, Agility or Wits. 2d6 + the stat against the GM's difficulty.",
  "target": "none",
  "params": {
    "stat": { "source": "llm", "type": "text", "description": "Which stat you use", "choices": ["might", "agility", "wits"] },
    "dc":   { "source": "dm", "type": "number", "label": "DC", "prompt": "Difficulty for {actor}? (easy 6, hard 9, heroic 12)", "default": 8 }
  },
  "requires": <not has("actor", "condition", "down")>,
  "requires_text": "not being down",
  "resolve": <the text below>
}
```

```
total = check(actor.{stat} ?? 0)
if total >= $dc:
  outcome "Success"
else:
  outcome "Failure"
```

**Parameters:** who supplies each value.

| `source` | who gives the value |
|---|---|
| `llm` | the character's model picks it (give `choices`: a list, `{"keys_of": "actor.cliches"}` or `{"list_at": "…"}`) |
| `dm` | you are asked, only if the resolve actually needs it |
| `sheet` | read from the sheet (`"path": "actor.weapon"`); you are asked only when it's missing |

**Attack**: a target, damage and a condition.

```json
"target": "required", "aim": "foes", "range": 1, "tags": ["aggressive", "melee"],
"requires": <not has("actor", "condition", "down")>, "requires_text": "not being down"
```

```
hit = check(actor.might ?? 0) + bonus("actor", "attack")
if hit >= 7 + target.agility ?? 0:
  dmg = max(0, roll(1d6, "damage") - target.armor ?? 0)
  target.hp -= dmg, min 0
  outcome "Hit for {dmg}"
  if target.hp ?? 1 <= 0:
    add condition "down" to target
    log "{target} goes down"
else:
  outcome "Miss"
```

**Patch Up** helps friends, and only the hurt ones:

```json
"target": "required", "aim": "friends",
"target_weight": <target.max_hp ?? 10 - target.hp ?? 10>,
"target_info": "{target.hp}/{target.max_hp} hp",
"weight": <5>
```

```
amount = roll(1d6, "heal") + actor.wits ?? 0
target.hp += amount, max target.max_hp ?? 10
remove condition "down" from target
outcome "+{amount} hp"
```

- `target_weight` at 0 or less removes that target, so unhurt friends aren't offered.
- `target_info` shows each target's hp to the characters who reason.
- `weight` matters only for characters that roll on their action table instead of reasoning.

What the game prints for these three actions:

```
🎲 Durg — Check (might): roll 2d6 [2, 5] = 7 · DC 8 → **Success**
🎲 Durg — Attack → Grik: roll 2d6 [4, 6] = 10 · damage 1d6 [5] = 5 → **Hit for 5**
   Grik goes down
   Durg attack: shaken -2
🎲 Grik — Attack → Durg → **Not possible**
   Attack needs not being down
🎲 Durg — Patch Up → Grik: heal 1d6 [1] = 1 → **+3 hp**
   Grik: hp 0 → 3
   Grik: −down
```

### Step 6 and later: only if the game needs them

The full-size example is `Rulesets/turnip28`: a wargame with units, sides taking turns, terrain and objectives.

| Need | Where (`FORMAT.md` section, editor page) |
|---|---|
| Kinds of entity (character, terrain, item…) with their stats, starting traits and rules | `entities`, **Entities** |
| Groups of characters (party, mobs, bosses), friend or foe, allied groups | `categories` with `allies`, **Entities** (bottom of the page) |
| Compare all actions (target, range, weight, tags) | **Actions at a glance** |
| Equipment | `slots`, `items`, **Items** (wear: a `durability` stat on the item kind, and your own rules) |
| Lookup tables (hit location, loot) | `tables`, **Tables**; read with `@table(…)` |
| Something rolled at every turn start | a phase's `turn_start` moment (`events`), **Phases** |
| Rounds, initiative, day/night, "at the end of the day…" | `phases`, **Phases** |
| Places and the world with their own stats (alert, control, terrain) | `place_sheet`, `world_sheet`, **Places & world** |
| Units, swarms: several bodies sharing one sheet | a trait with `group` (*Group entities*), **Traits** |
| Many dice at once, "count the 5+" | `dice_pool` (*Specs*) |
| Sides that take turns, officers first, a winner | a phase's `turns` (`"type": "sides"`, `stages`), with the steps `set_rounds`, `end_if_lost` and `declare_winner` in its `events`, **Phases** |
| The scene summarised after each round, or after a phase | the `checkpoint` step in a phase's `events`, **Phases** |
| A commander who decides who goes next | `decider` and `decider_prompt` in a phase's `turns`, `prompts`, **Phases** and **Prompts** |
| A commander who also decides what a unit does (fire or hold) | `decider_actions` in a phase's `turns`, **Phases** |
| What the **Comment** button asks | a prompt with the id `comment`, **Prompts** |
| Moves that make sense (take this, get in range, get behind cover) | `battlemap.goals` with `applies_to`, and a parameter with `{"goals": true}`, **Dynamic context** |
| Warn someone who's in a foe's line of fire | `battlemap.warnings`, **Dynamic context** |
| How *Around you* reads (friend/foe words, distances) | `battlemap.around` (steps), and `around` lines on the traits and kinds of map things, **Dynamic context** |
| Objectives: terrain, a building, a statue, even a character (a VIP) | a trait with *Can be held* (`holdable`, its `within` read from the trait's own setting), the capture rule in `battlemap.capture`, **Traits** |
| A condition that stops some actions (no shooting in powder smoke) | *Forbids actions* on the condition (`forbids`), **Conditions** |
| Equipment only some can use (Snobs: pistols), stats that follow the weapon | item `who` / `who_text`, a calculated stat reading `item_stat` with `target: "self"`, profile `items`, **Items** |
| A phase with its own turn prompt (only talk, no map, the armies listed, a line on the last round) | phase `prompt`, prompt `blocks`, `phase.last_round`, `@list(…)`, **Phases** and **Prompts** |
| Your own question to a character's model | `prompts` (parts of the prompt, text, facts about each option), **Prompts** |
| Terrain, distance, sight, objectives, charges, retreats | `battlemap`, `board`, `walk`, `flee` (*The battle map in rules*) |
| A rule some tables play differently ("ask or automatic") | `house_rules`, read as `rules.name`, **Options** |
| Ready-made units and battles | `profiles`, `battles` (Raw JSON) |
| Factions, sides, parties with their own sheet, actions and cards (a cult) | a kind with *Each one is a group* (`is_group`), *Factions, rosters and choosing*, **Entities** |
| Building a regiment, a deck, a character: picks and rules they must keep | a list stat, *Choose* (`choose`), *Must hold*, a phase where the factions play (`plays`), *End this phase now* |
| Units that come onto the table from a list (deployment, reinforcements, returning dead) | *Bring them in* (`bring_in`) |
| "Commanded by", "belongs to" | a `link` stat |
| Which characters reason and which roll | `options.fast_decisions`, `weight`, `tags`, **Options** |

## 4. The text syntax (cheat sheet)

Used in action quick-edit cards (click an action's name on a roll card, or type `[action: Attack]` in the message box), formula fields, phase and place steps, *Only available when*, weights. Blocks are indented by **2 spaces**; `#` starts a comment.

**Values**

| Text | Means |
|---|---|
| `actor.hp`, `target.armor`, `actor.cliches.{cliche}.level` | a stat of the actor or target (`{param}` fills in a parameter) |
| `actor.hp ?? 0` | with a default when there is no value, e.g. an NPC without a sheet. **Without `??`, the GM is asked.** `??` binds tightest, so `a ?? 0 + 1` is `(a ?? 0) + 1` |
| `place.alert`, `target_place.x`, `world.control`, `place.here.others` | map places and the world (see *Places & world*) |
| `rules.charge_reroll` | a house rule's current choice (a text) |
| `$dc` | a parameter |
| `total` | a value set earlier in this action |
| `roll(2d6)`, `roll(2d6, "label")`, `roll(dice)` | dice; the label names it in the roll line; `dice` can hold `"1d8+2"` from a sheet |
| `+ - * /`, `//` (divide, rounded down), `%` | maths |
| `min(a, b)`, `max(a, b)`, `abs(x)` | |
| `check(x)`, `clamp(value: x, low: 5, high: 95)` | one of the ruleset's formulas |
| `bonus("actor", "attack")` | everything the actor's conditions, traits and equipped items add to `attack` |
| `has("target", "condition", "down")` | also `"trait"`, `"item"`, `"equipped"` (a slot name); `has("place", "trait", "cleared")` for map places |
| `tagged("ranged")` | the action has that tag; only in a goal or warning's *Matches when* |
| `== != < <= > >=`, `and`, `or`, `not` | yes/no |
| `"Hit for {dmg}"` | text; `{…}` fills in values, parameters, `{actor}`, `{target}` |

**Statements (in a resolve or a step)**

| Text | Does |
|---|---|
| `dmg = roll(1d6) - 1` | remembers a value |
| `target.hp -= dmg, min 0` | changes a stat (`+=`, `-=`, `=`), optionally kept within `min` / `max` |
| `add condition "down" to target`, `remove condition "down" from actor` | conditions (on `place`: a place trait) |
| `outcome "Hit"`, `outcome "Hit", "It bleeds"` | the result shown in the roll line |
| `log "{target} goes down"` | a line under the roll line |
| `story "{actor} charges at {target}"` | what happened in plain words: all characters read of the roll with *Story only* |
| `if …:` / `elif …:` / `else:` | branches |
| `repeat until a != b, max 20:` | the lines under it, at least once, then until it's true |
| `hits = @dice_pool(count: actor.models, at_least: 5, label: "shots")` | rolls many dice, counts the successes |
| `@walk(how: $to, distance: 6)`, `@walk(charge: "target", distance: 12)`, `@flee(who: "target", from: "actor", distance: 6)` | moves on the battle map; then read `moved`, `contact`, `crossed`, `edge` |
| `@board(ask: "distance")`, `@board(ask: "inside", from: "target", trait: "cover")` | asks the battle map (a value) |
| `@activate(target: "target")` | they act next |
| ``pick = @ask_character(who: "actor", text: "Follow?", choices: `["Follow", "Stay"]`)`` | a character chooses during the action: you, or their model; then `if pick == "Follow":` (a list goes between backquotes) |
| ``where = @ask_character(text: "Where to?", choices: `{"moves": true, "also": ["Stay here"]}`)`` | a free move chosen in the middle of an action; then `@walk(how: where, distance: 6)` |
| `@can(action: "volley")`, `@board(ask: "reachable", trait: "objective", distance: 12)` | texts for a prompt's values: who they could shoot, what they could reach |
| `@disarm(target: "target", slot: "weapon")` | any other step type from `FORMAT.md` (`@table`, `@item_stat`, `@equip`, `@disarm`, `@leave_table`, `@modify(…)`…) |

## 5. Testing

1. **Load it:** open it in the editor; the problems are listed at the bottom. In game, `/ruleset <id>` switches to it, and it stays the one used at the next start.
2. **Roll one action:** an action page's **Test roll**, or at the table `/check Durg attack @Grik`, `/check Durg check stat=might dc=8`.
3. **See what's on offer:** `/actions Durg` lists what Durg can do right now, to whom, and the action table's chances.
4. **Set up a situation:** `/set Grik hp 0`, `/mod Grik hp -3`, `/cond Durg +shaken`, `/trait …`; for places, `/mod place alert +1`. A name with spaces goes in quotes: `/mod "Goblin 2" hp -3` (`{who}` in a step's line needs none).
   For a wargame: `/battle <id>` sets one up, `/unit <profile> <group>` adds a unit, and the **What they can do** panel (or `/act Durg attack @Grik`) plays a whole turn without the LLM.
5. **Undo:** `/undo` takes back the roll line and every change it made.
6. **Read the prompt:** the prompt viewer shows exactly what the characters read: rules text, actions offered, targets.

Test the edges: a character with no sheet (the `??` defaults), a target that is down, a condition's modifier, a roll that exactly meets the difficulty.

## 6. Pitfalls

- **A unit can die in the middle of its own action.** Costs paid before the main effect (hunger, recoil) can take the last one: follow them with `if actor.models <= 0:` and `@stop(label: "Nothing left")`, or it goes on acting.
- **Say what happened to the one it happened to.** With the option `speak_after` (Dice before words), put a `tell` in each action and formula where something worth saying happens: "You blunder the order", "You shoot and hurt nobody", "3 of you fall". One short fact per line, no dice, no rules words: the model repeats what it's given.
- **Orders**: let the officer decide everything (which unit, what it does, whether they go along) with `orders_for` and `activate … order`; the unit then costs one call (its words). See *Orders* in FORMAT.md. `must` keeps officers from forgetting; a line in the phase's turn block (`block`, a *Say* under a condition) tells one with nobody to order what to do about it.
- **Characters only know what they read.** Without the option `results_in_scene` they don't see who fell. Without `info` they march out of range: tell them what's in reach.
- **"Where to?" is the wrong question.** A small model asked for a direction picks one at random, often toward its own side. Offer goals instead.
- **End with a phase, not with nothing.** After the last phase characters act freely again. A next phase (*Then start a phase* when the phase ends) that allows no action (`"allow": ["#aftermath"]`) lets them talk only.
- **A bonus move isn't a new turn.** Ask for it inside the action (`ask_character` with `moves`, then `walk`). `activate` on the actor gives them a whole second go.
- **Missing defaults ask the GM.** Every stat read on a target that might be an NPC without a sheet needs `?? default`, unless being asked is what you want.
- **`target_weight` lets the actor target itself.** Use it for actions that can (healing); leave it off attacks, or combine it with `aim: "foes"` and groups.
- **`requires` hides the action.** Write `requires_text` too: it's shown when the action is forced anyway ("Attack needs not being down").
- **The model only knows `rules.md` and the descriptions.** If a rule isn't written there, characters won't plan for it. If `rules.md` disagrees with the JSON, the JSON is what happens.
- **Renaming an id:** the editor follows a renamed condition, trait or formula into the actions and formulas that use it. Anything else, and the character sheets, keeps the old name: search for it.
- **Labels:** `roll(2d6, "2d6")` prints `2d6 2d6`; name what the roll is for (`"damage"`, `"dodge ≤{to_dodge}"`).
- **Formulas that do things:** a formula can have several steps and change stats; its answer is its last line. Values it sets stay inside it, so `crossed` or `contact` must be read in the same place as the `walk`.
- **Simultaneous blows:** work out both sides' wounds first, then apply them, or the dead won't hit back.
- **Long scenes:** give phases that write a lot a *New checkpoint* step (in `round_end`, or `phase_end`). The part that ends is summarised, so the next prompts stay short and nobody loses the thread.
- **Long battles with an LLM:** every unit on the map makes the prompt longer. Past the critical threshold (Settings → Context and summaries) even the start of the current checkpoint gets summarised. If a turn stops with "The prompts alone take … tokens", shorten `rules.md` or the sheets, or use a model with a longer context.
- **Dividing:** `/` can give fractions; use `//` to round down, as tabletop rules usually do.

## 7. For an AI assistant editing a ruleset

1. Read `FORMAT.md` and this file, then the ruleset's `rules.md` and `ruleset.json`.
2. Change only the ruleset folder (unless asked otherwise). Never add game-specific Python.
3. Keep ids stable. Add, don't rename, unless asked.
4. Write logic as specs exactly as in `FORMAT.md`. Every step and value type, with its parameters and allowed choices, is listed in `catalog.py` (and in FORMAT.md's *The catalog* table, written from it). When unsure what a spec looks like, write it in the text syntax in the editor and read the JSON in **Raw JSON**.
5. Keep `rules.md` and each action's `description` in line with what the JSON does.
6. Check before handing back: the JSON parses, the editor (or `/ruleset <id>`) lists no problems, and each changed action has been rolled with `/check` in a situation that reaches every branch.
