# LAMATRON ruleset pack — format v1

A ruleset is a folder in `Rulesets/`:

```
Rulesets/<id>/
  ruleset.json   ← everything mechanical (this document)
  rules.md       ← plain-language rules, given to LLM players when they decide what to do
```

Pick the active one in-game with `/ruleset <id>` (or the menu); it's remembered in `session.json` for the next start. `ACTIVE_RULESET` in `config.py` is only used when `session.json` names none.
**Freeform** (`/ruleset freeform`) is built in: play without a ruleset, with one *Ask for a roll* action where the GM picks the dice. It has no folder, it's the default, it can't be edited or deleted, and it's what the game uses when a ruleset is missing or broken. `freeform` can't be used as the id of a ruleset.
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
  "entities":   { ... },
  "conditions": { ... },
  "traits":     { ... },
  "items":      { ... },
  "formulas":   { ... },
  "actions":    { ... },
  "phases":     { ... },
  "prompts":    { ... }
}
```

## How a ruleset reads: one block per thing

Everything is written once, as one block of lines that says how it works, and shown wherever it matters:

- **Entities** (characters, items, things on the map) have a kind, stats, traits and conditions. The kinds are yours (`entities`); the engine names none.
- **A card** (trait, condition, item, kind) is one list, *What it does*: modifiers (change a stat, add to a prompt, allow or forbid actions, block sight, can be held…), moments (when they get it, each round, when someone moves into it…), reactions (it steps in while an action resolves: a reroll, a save) and the settings it needs where it's given (the Objective trait: "how is it captured?"). Put a rule on the card it belongs to, not an "if they have X" inside an action.
- **Actions, formulas, goals, warnings, *Around you*, phases** are steps from one catalog (*The catalog*, at the end), each with its parameters.
- **Prompts** are lists of parts; cards add their lines to the prompt they choose.

Older ways of writing some of these still load and play the same; they are listed at the end, under *Older forms*.

## `entities`: the kinds of thing in the game

Every thing in the game is an entity: characters, items, things on the battle map, places. The ruleset names the **kinds** (the engine names none) on the editor's **Entities** page:

```json
"entities": {
  "character": { "name": "Character", "for": "characters", "stats": { "panic": { "type": "number", "default": 0 } } },
  "terrain":   { "name": "Terrain", "for": "map", "turns": false, "traits": ["blocks_sight"],
                 "modifiers": [ ... ], "on": { "round_start": [ ... ] }, "reactions": [ ... ] }
}
```

- **`for`**: where entities of this kind are kept: `characters`, `items` or `map`. The first kind for a place is the one things there are when they don't say; the map and items can have several kinds (terrain, objective…), characters one (its stats are the character sheet).
- **An entity names its kind** with `kind`: a character's stats (`kind: terrain`), an object on the battle map (`"kind": "terrain"`).
- **A kind is a card every entity of it has**: its `modifiers`, `on` (moments) and `reactions` work like a trait's, and `has(actor, trait, <kind id>)` is true for them. It isn't named in prompts or on cards unless a *How it is shown* modifier says so.
- **`traits`**: the traits every entity of the kind has, on top of their own.
- **`turns`**: `false` keeps entities of that kind out of turn order (a talking statue that never acts on its own).
- **`stats`**: what their sheet holds, written like the older `sheet.fields` below. The characters' kind holds the characters' stats; a ruleset without one keeps them in `sheet.fields`.
- A kind's id can't be the id of a trait or condition.

### Factions, rosters and choosing

**A faction is an entity.** A kind with `"is_group": true` (*Each one is a group* on the Entities page) is a group entity: a side, a regiment, a party, a guild. It has its own sheet (its kind's `stats`), traits, conditions and actions, and it sits in a group (`category`) like a character.

- **Its members inherit its cards**: everyone of that group has the faction's traits and conditions on top of their own (not its kind). A cult is a trait on the faction: its modifiers and reactions reach every member. A modifier can still say who it is for with *Only when* (`self` = the member reading it): `{ "type": "stat", "stat": "wounds", "value": 1, "if": has(self, trait, snob) }`.
- **Members read it as `side`**: `side.roster`, `side.toadies`, `has(side, trait, …)`. Changes to `side` are saved.
- **It can play.** A phase's `"plays"`: `"characters"` (default), `"groups"` (only factions take turns: a muster, a campaign turn) or `"everyone"`. Its actions are written like anyone's and offered on its turn; who answers for it is the usual setting (the player, the LLM, the GM).
- It is never on the battle map, and *list* / *Around you* don't name it.

**A link stat** (`"type": "link"`) holds another entity's name: `commander`, `owner`, `belongs_to`. A path goes through it: `actor.commander.panic`; a list can keep those linked to someone (`linked: commander`, `linked_to: actor`: "my followers").

**A list stat** (`"type": "list"`) holds entries: `{ "profile": "fodder", "name": "…", "items": [...] }` or any values. Read with *In a list* (`in_list`: how many fit, a total, the names, the entries; each entry read as `entry.<stat>`, its profile's stats and traits filled in), change with *Add to a list* / *Remove from a list*. Rosters, inventories, decks, a shop's stock.

**Must hold** (a modifier on any card): a rule about whoever has it, and what to say when it fails.

```json
{ "type": "must_hold", "when": "before_play", "says": "A regiment has one Toff.",
  "if": { "type": "condition", "op": "<=", "right": 1, "left": { "type": "in_list", "list": "actor.roster", "give": "count",
          "if": { "type": "condition", "op": "contains", "left": { "type": "get", "path": "entry.traits" }, "right": "toff" } } } }
```

`when`: `before_play` (building: a roster, a character) or `always`. *Their rules hold* (`rules_hold`, `who`: a role or `groups` for every faction) is yes when they all pass: “at the end of each turn, if every faction's rules hold, end this phase now” (`end_phase`). Write limits as “at most” (they hold while building, so *Choose* can leave out picks that would break them) and the finished shape as one rule with `==`.

**Choose** (`choose`): someone picks one option from `profiles`, `items`, `traits`, `conditions`, `entities` or any list, filtered by `if` (read as `option.<stat>`). With `add_to` the pick goes into that list, and options that would break a rule that holds now are left out; the question says what's still missing. Who decides: `answers` here, else the ruleset's `"answers"`: `gm` (the player / GM), `full` or `reasoning` (the LLM), `table` (with `table`). `save_as`: `{pick}` is its name, `{pick_entry.…}` the entry.

**Bring them in** (`bring_in`): each entry of a list becomes someone at the table, in the list owner's group, on the battle map: inside an object with that name, trait or effect (`where`), else next to someone (`near`), else with their group. An entry named after someone out of play brings them back with their profile's stats.

## Character sheets: where stats are kept, and stats read from text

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

**What the prompt says about a stat.** Characters read their stats before they choose and speak (*Current stats*). A field's `"prompt"` changes that; your own views (sheet, table, `/sheet`) always show every number:

- `"prompt": false`: not sent (movement, range: the actions already work them out).
- `"prompt": [{"if": spec, "text": "You are strong"}, {"if": spec, "text": "You are weak"}, {"text": "…"}]`: in words. The bands are checked in order and the first that fits is said; one without `if` fits always; none fits: nothing. The number isn't sent. `text` takes `{actor.…}`.
- `"prompt": spec`: a calculation that gives a text (`if(actor.panic >= 4, "You're close to breaking", "")`; empty: nothing).

The words come after the numbers, one sentence each. Calculated (`derived`) fields take it too. On the **Entities** page: click the stat on its kind, then *How they read it*.

**Traits and conditions that change the sheet.** While a character has one, its modifiers (see `conditions`, `traits` below) can change what they read about themselves: `describe` (added to their description), `replace_description` (instead of it; the first one on the sheet wins), `reads` (how a stat reads meanwhile, like a field's `prompt` above; the first trait or condition to say so wins, before the field's own), `hide` (a stat left out) and `shown` (how the trait or condition itself is listed).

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

- `"allies": ["red_reserve"]` on a kind: those kinds are on its side. It works both ways, and allies of allies are allies too: together they make one **side**. Allies are friends everywhere: an action's `aim`, the targets marked friend or foe, warnings, goals, and objectives, which a whole side holds. In the editor: the **Allies** checkboxes on each kind (Character sheet). Without `allies`, each kind is its own side.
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

Conditions come and go during play (`/cond`). Traits are permanent features of a character (`/trait`). Each carries one list of typed **modifiers**: what it changes while someone has it. The types are declared in `catalog.py` (`MODIFIERS`); in the editor, *+ add a modifier* offers them, each with its own fields.

```json
"conditions": {
  "shaken": { "description": "Rattled.", "modifiers": [
      { "type": "stat", "stat": "panic", "value": 1 },
      { "type": "stat", "stat": "damage", "value": -1, "if": { "type": "condition", "op": ">", "left": { "type": "get", "path": "self.panic" }, "right": 2 } },
      { "type": "describe", "text": "Your hands shake." },
      { "type": "reads", "stat": "panic", "as": [{ "text": "You are close to breaking" }] },
      { "type": "hide", "stat": "weapon" },
      { "type": "shown", "prompt": "description", "card": "hidden", "log": "hidden" } ],
    "on": { "round_start": [ { "type": "remove_condition", "target": "actor", "condition": "shaken" } ] } }
},
"traits": { "coherency": { "description": "A unit.", "modifiers": [ { "type": "group", "count": "models", "link": 1 } ] } },
"tables": { "loot": { "rows": { "goblin": { "gold": 3, "item": "rusty knife" } } } }
```

| Modifier | Fields | |
|---|---|---|
| `stat` | `stat`, `value` (a number or a spec), `percent` (true: a percentage), `if` (optional) | changes a stat or a worked-out value by name (below) |
| `describe` / `replace_description` | `text`, `prompt` (`"*"` every prompt, the default; `"turn"` the usual turn prompt; or one of your `prompts`), `where` (`description`, `stats` or `line`, describe only), `if` (optional) | added to their description (or, with `where: "stats"`, as a line with their stats; with `where: "line"`, as a line of its own in that prompt, ordered with the prompt's own text, see `prompts`) / instead of it, in that prompt only. Items and stats too |
| `use_prompt` | `prompt` (one of your `prompts`), `if` (optional) | their turns are built with that prompt instead of the usual one (or the phase's): turned into a sheep, they get the sheep prompt and its blocks. Cards can still add lines to it. The first card that says so wins. Items and stats too |
| `set` | `name`, `value`, `if` (optional) | a value of their own: rules read it as `actor.<name>` (`target.`, `{who}.`); it wins over a sheet stat of that name (a weapon's `range` 0). Conditions, traits and items; the first card that sets it wins |
| `allows` | `actions` (a list of action ids) | those actions are only for whoever has a card that allows them (a Stump Gun allows Bombard). Added to the action's own requirement |
| `forbids` | `actions` (a list of action ids) | whoever has it can't use those actions (Immovable forbids March). Added to the action's own requirement. (The older `actions` modifier, with `grants` and `forbids`, still loads) |
| `reads` | `stat`, `as` (bands, a calculation, or `false`) | how that stat reads in their prompt |
| `hide` | `stat` | that stat left out of their prompt |
| `shown` | `prompt` (`name`, `description`, `text` with `text`, `hidden`), `card` (`shown`/`hidden`), `log` (`shown`/`hidden`: left out of the roll lines, for bookkeeping) | how the condition or trait itself appears |
| `group` (traits) | see *Group entities* | several bodies, one sheet |
| `out` (traits, conditions, kinds) | `when` (a spec on the actor, e.g. `actor.models <= 0`) | out of play while it holds: off the battle map, out of turn order, nobody's target (a group entity is also out at 0 bodies). turnip28 puts it on the Character kind, so a Snob at 0 models leaves like a unit |
| `around` (traits, kinds) | `text`, `if` (optional) | see *The battle map in rules*: words added to an object's line in *Around you* |
| `impassable`, `blocks_sight`, `difficult`, `holdable` (traits, kinds) | — | what a map object with it does: nobody walks or stands there; nobody sees through it; each square costs 2; sides take and hold it (see *The battle map in rules*) |

**Stats work like cards.** A sheet field can have a `modifiers` list too, for everyone: `"strength": {"type": "number", "modifiers": [{"type": "describe", "text": "You are strong.", "if": "actor.strength >= 5"}]}` says it only to the strong. Only `describe`, `replace_description` and `use_prompt` go there. In a prompt's order a stat is `stat:<field>`.

- **Their own steps:** `"on": {"gained": [...], "round_start": [...], "round_end": [...], "removed": [...]}` runs steps like an action's, with whoever has it as the actor: when they get it, at the start or end of each round of a phase, when it goes. On a map object's trait or kind, `enter`, `leave` and `stay` run for the character who moves in, moves out, or starts their turn inside it (that character is the actor). `out` runs when they go out of play (see the *Out of play when* modifier), once the action that did it is over; `{story}` is that action's story lines (else its roll line), `{line}` its roll line, `{by}` who acted. Their changes are applied; they reach the scene when they roll dice or tell a *Story line*.
- Older files wrote the same as separate keys (`"modifiers": {"name": value}`, `"prompt"`, `"group"`, `"show_on_card"`, `"in_log"`). They still load; the editor saves them the new way.
- A modifier's value or `if` is a number or a spec. Inside it, `self` is whoever carries the condition or trait (`self.con`).
- Stat modifiers apply **by name, automatically**:
  - named like a number stat (`strength: -2`): that stat changes wherever it's read (`actor.strength`, calculated stats, the party panel, prompts);
  - named like a value an action works out (`total_damage: 2`, from a `total_damage = …` line / `set_var`): added when it's worked out, for the character acting;
  - unless the ruleset adds that name up itself somewhere with `modifier_total` (`bonus(…)`): then it counts only there. A `modifier_total` with a `{placeholder}` key (like `{ability}`) makes every stat-named modifier manual.
- The roll line lists what was applied (`Jane strength 14: bleeding -2`).
- A modifier can be a **percentage** (`"percent": true`), typed `+20%` in the quick-edit cards. Flat amounts are added first, then all percentages together: (10 + 3) × 1.2. Whole numbers stay whole (rounded to the nearest). Percentages don't count in `bonus()`, which adds up flat amounts only.
- When a ruleset defines `traits`, sheets get a `traits: []` list next to `conditions`.
- `"min"` / `"max"` on a number stat (**Never below / Never above** in the editor): every change keeps it inside, whatever step or rule makes it. turnip28: panic 0 to 6.
- One objective at a time: when a unit's move brings it within reach of two or more objectives, it takes the closest one only (a contest still makes each of them nobody's).
- `"in_log": false` on a sheet field (or `log: "hidden"` in a condition's `shown`): its changes are left out of the roll lines (bookkeeping such as "acted"). They still happen.
- `card: "hidden"` in `shown` keeps it off the character's card at the table. It still applies and stays on the full sheet.

### Group entities: several bodies, one sheet

A trait with a `group` modifier makes whoever has it a **group entity**: one character (one sheet, one turn) that is several bodies on the battle map, like a unit of soldiers, a swarm or a pack.

```json
"traits": { "coherency": { "description": "A unit that stays together.", "modifiers": [
  { "type": "shown", "card": "hidden" },
  { "type": "group", "count": "models", "link": 1, "spread": 8, "gap": 1, "foe_gap": 1, "blocks_sight": true } ] } }
```

| `group` modifier | |
|---|---|
| `count` (needed) | the number stat that says how many bodies there are. Lower it and bodies go from the outside in, never splitting the group; raise it and new ones appear next to the others. At 0 the character is out: off the map, not a target, no turn |
| `link` | each body stays within this many squares of another (1 = next to it), all in one piece |
| `spread` | and within this many squares of every other body |
| `gap` | doesn't end a move this close to another group that has a `gap` too |
| `foe_gap` | nor to a foe, and can't walk through that zone; only a charge (`walk` with `charge`) can |
| `blocks_sight` | its bodies hide what's behind them |
| `casualties` | which bodies go when the count drops during an action: `"outermost"` (default), `"closest"` (to the enemy) or `"owner"` (the owner picks: you click them on the battle map; for a group played by the AI the outermost go). Never splits the group. Changes made outside an action (`/mod`) take the outermost |

Distances, reach and sight go from the nearest body to the nearest body. Moves keep the group together: every body has the whole distance to spend, and the shape is kept where there's room. On the battle map, drag moves the whole group and **Alt + drag** one body (refused if that splits the group). The bodies are kept in `Scenes/Active/battlemaps.json`. In the editor: *+ add a modifier* → *Group entity* on the trait's card. A lone officer can have a `group` with only a `count`: it then leaves the battle at 0 too.

## `slots` and `items`: equipment

```json
"slots": { "weapon": { "name": "Weapon" }, "armor": { "name": "Armor" } },
"items": {
  "chainmail": { "name": "Chainmail", "slot": "armor", "stats": { "armor": 4 }, "modifiers": [ ... ] }
}
```

- **Characters carry copies** under `items` in their stats, keyed by name: `Chainmail: {item: chainmail, equipped: true}`. Any catalog field can be overridden on the copy (`stats`, `slot`…). An entry with no `item` is a one-off item.
- **No built-in wear.** Items have no durability of their own any more: a ruleset that wants it gives its item kind a `durability` stat (see `entities`) and the rules that lower it. Older files' `durability`, `scale` and `states` are kept and ignored.
- **Who can use it:** `"who"`, a yes/no formula over the one carrying it (`{"type": "has", "target": "actor", "kind": "trait", "name": "snob"}`), and `"who_text"`, said when someone else gets it ("only Snobs carry them"). A sheet that carries an item its owner can't use isn't saved, the **Give** list only offers what they can use, and the *Ready an item* step refuses it. A calculated stat can read an item with `item_stat` and `"target": "self"` (e.g. `weapon` = the `kind` stat of what's in the weapon slot), so everything that reads the stat follows when the item changes.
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

With `"shared_variables": true` the formula also sees the variables of whoever uses it (what it sets stays inside); turnip28's `move_facts` works that way, reading what a goal's planned move found.

Inside `body`, each input is a variable (`{"type": "var", "name": "score"}`). A body can also read stats (`actor.level`), add up modifiers and use other formulas. In an action:

```json
{ "type": "formula", "name": "modifier", "args": { "score": { "type": "get", "path": "actor.{ability}" } } }
```

### Lines the engine writes, written by your formulas

A few lines of the decide prompt are put together by the engine. When the ruleset has a formula with one of these names, that formula writes the line instead. Mark it `"shared_variables": true`: its pieces are variables, and `{default}` is the line the engine would have written.

| Formula | The line | Pieces |
|---|---|---|
| `action_line` | one action in "Actions available right now" | `{id}`, `{name}`, `{description}`, `{target}` (required / optional / none), `{targets}`, `{same_as}` (an action above with the same targets), `{right_now}` (the action's `info`) |
| `target_line` | one target in "targets now" | `{name}`, `{relation}` (friend / foe / yourself), `{where}` (distance and direction), `{info}` (the action's `target_info`); `actor.` and `target.` are readable |
| `target_rule` | "Your target must be one of: …" | `{targets}` |
| `route_words` | what's said about going round bad ground, after a goal's facts | `{case}`: `standing` (already in it), `no_way`, `no_way_this_time`, `longer` (with `{squares}`), `can`, `folded` (the way round asked on its own, with `{facts}`: what would come of it) |

An empty result leaves the piece out. A formula that fails falls back to the engine's line.

**The closest target** is one rule everywhere: the `retarget` step, the board's `closest_foe` and `{you_are_closest}` in a list of foes all pick the closest foe in sight, or the one wanted when it's as close (or, with "any", a foe in sight within range).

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

- `automatic: true`: never offered to LLM players; the game rolls it itself (e.g. from a phase's `turn_start` moment). The GM can still force it with `/check`.
- `nearest` (optional, actions with a target on a battle map; or `target_is("nearest")` in `requires`): `true`, or a yes/no spec over the actor: only the closest of the possible targets in sight is offered (all of them when equally close).
- `range` (optional, actions with a target; or `target.distance <= …` in `requires`): squares, a number or a value spec over the actor (`actor.reach`). On a battle map (the **Battle** view, one grid per map place), only targets that many squares away or closer are offered (1 = next to you; a diagonal counts as one square). Weights and target weights can read `target.distance`. Top-level `"battlemap"` also takes `traits` and `capture` (see *The battle map in rules*). `"battlemap": {"speed": 6}` is how many squares a move goes: a number for everyone, the name of a stat (`"speed": "move"`: each character's own `move`) or a formula over the actor (`actor.move + 2`). With a number, a sheet's own `speed` stat wins; on a battle map characters get a built-in `move` action (toward / away from someone or something on the map, or a direction), and the action table a "Move toward" row (toward a foe not next to you yet, tagged `move`, weight `"weights": {"move": 10}`). Characters who reason see an *Around you* list with distances and directions. Each battle map can be squares or hexes (flat-top or pointy-top, the grid picker in the **Battle** view): on hexes, `range`, `speed` and distances count hexes, and objects can have any shape (**Paint its hexes**).
- `"options": {"results_in_scene": true}` (default off): characters read each roll's result in plain words ("Red Whelps: 2 wound(s), 1 down, 3 left"), in the scene, the summaries and their memories. Off, they only read what was said, and you narrate the results.
- `"options": {"story_results": true}` (default off; "Story only" in the editor): characters read each roll as its `story` lines only, joined (without any: its outcome, "Red Whelps loses"). No dice, no numbers. The rolls since a character's last turn (in this checkpoint) are told to them in *The GM says*, as *What just happened: …*; older ones stay in the scene, and summaries keep them all. The scene file and your roll cards keep everything. It takes the place of `results_in_scene`.
- `"options": {"speak_after": true}` (default off; "Dice before words" in the editor): the dice are thrown **before** the character speaks. They're then told in plain words what happened, and tell it. What they're told are the action's `tell` steps (see *Specs*); without any, the roll line in plain words. The question is the prompt `after_roll` (see `prompts`). Off: they announce what they attempt, then the dice are thrown. A line that needs no roll is spoken as usual.
- `options` (optional, top level): switches for the whole ruleset, e.g. `"options": {"fast_decisions": true, "world_map": false, "battle_map": false}`. `fast_decisions` (default **off**): off, every character reasons before acting; on, and once at least one AI package exists, characters, groups or folders set to roll skip reasoning and roll on their action table. `world_map` (default on) off: the map is ignored (kept on disk) and the scene's *Where* is plain text. `battle_map` (default on) off: no battle map, distances or moves. Edit them on the **Options** page of the ruleset editor. The ruleset you last used is remembered in `session.json` and loaded at the next start.
- `phases` (optional, top level): the game's rhythm, e.g. combat rounds or a day that ends with income. Edit them on the **Phases** page of the ruleset editor; start one from the phase bar at the table, or `/phase <name>` (`/phase end`, `next`, `round`, `skip`). Each phase: In the editor each phase is its name, *How it's played*, and one block, *How it works*: *While it lasts* (mode, turn prompt, actions, whether everyone has to act, comment first), *Turns* (the turn order, with its stages, who decides and who is offered first), then the moments and *Each turn's prompt adds*. The block reads and writes the keys below; the file doesn't change shape.
  - `name`, `description` (how the phase is played: the characters read it while it lasts), `mode` (optional: switch to roleplay / exploration / combat / group while it lasts; the earlier mode comes back after), `prompt` (optional: the id of a prompt, see `prompts`, that builds the turns while it lasts; in the editor *Turn prompt*).
  - `turns`: how the turns go, one entry of the turn-order menu, with its parameters (`catalog.TURNS`; the editor's *Turn order*):
    `{"type": "free"}` (you pick who acts, as without phases);
    `{"type": "initiative", "value": spec, "reroll": "true"}` (highest first, worked out for each character; `reroll`: again every round);
    `{"type": "groups", "groups": [group ids]}` (group by group, table order within one);
    `{"type": "sides", "sides": [group ids, or a list of groups for one side], "allies": "true", "first": "roll" | "same" | a group, "stages": [{"name", "if": spec, "through": action id}], "pick": spec, "decider": spec, "decider_prompt": prompt id, "decider_actions": "true"}`: one character of a side acts, then one of the next side. `allies`: allied groups (see `allies` under `categories`) play as one side. `stages`: everyone a stage fits acts before the next stage; the side that finishes a stage first starts the next one; `through`: someone who can go alone **or have someone else act** with that action (an officer's order). `pick`: the highest of the side is proposed first. `decider_prompt`: each time a side's go comes, the highest of the side by `decider` (0: never) decides **who goes next** with that prompt (one call, no speech); their reason becomes the orders of the one who goes; `decider_actions`: they also decide **what** that one does.
    With an order, the next character becomes active after each turn; after the last one the round ends. Each new round writes a line in the scene ("— The battle, round 2 of 4 —").
  - `events`: `{moment: [steps]}`, moments `phase_start`, `round_start`, `turn_start`, `turn_end`, `round_end`, `phase_end`. The steps are the catalog's, as in an action (*+ add a step*), inside the undo step. At `turn_start` / `turn_end` the actor is whoever's turn it is; at the others nobody, unless you use **For each**. Conditions can read the phase: `phase.round`, `phase.last_round`, `phase.turn`, `phase.last_turn`. The *Phase* group of steps works only here:
    - `{"type": "for_each", "of": "characters" | "places", "group": id, "if": spec, "steps": [...]}`: at the top of an event, its steps once for each character in the scene (each the actor in turn), or each map place (the place they read and change).
    - `{"type": "set_rounds", "value": spec}` (*Lasts … rounds*, at `phase_start`): the phase ends after that many rounds. The value can be worked out (a formula, an if); it's kept as `phase.rounds`, so the round header ("round 1 of 4") and `phase.last_round` follow it. Without one, the phase lasts until you end it.
    - `{"type": "next_phase", "phase": id or spec}` (*Then start a phase*, at `phase_end`): the phase that starts when this one ends, also when you end it from the phase bar. A spec can choose (`{"type": "if", …, "then": "pursuit", "else": "retreat"}`); an id or a phase's name. Without one, nothing starts after.
    - `{"type": "write", "text": "…"}`: a line of narration in the scene, in italics.
    - `{"type": "checkpoint"}`: a new **checkpoint** (the part that ends is summarised, the characters keep their memories of it, prompts stay short). At most one per undo step: a second one does nothing.
    - `{"type": "declare_winner", "score": spec}`: each side's score (the spec reads that side, e.g. `@board(ask: "owned")`), then who wins or a draw. The first one found is also shown as *score so far*.
    - `{"type": "end_if_lost", "lost": spec, "checkpoint": "false"}`: when only one side is left that hasn't lost, it wins and the phase ends (by default the win opens a new checkpoint).
    - `{"type": "spawn", "what": "Prison mobs", "count": spec}` (from a roll table or copies of a sheet, into the place) and `{"type": "use_action", "action": id, "against": group}` (the actor performs that action).
    Example, sides with four rounds and a winner: `"phase_start": [{"type": "set_rounds", "value": 4}]`, `"round_end": [{"type": "checkpoint"}, {"type": "if", "condition": {"type": "get", "path": "phase.last_round"}, "then": {"type": "declare_winner", "score": {"type": "board", "ask": "owned"}}}]`, `"turn_end": [{"type": "end_if_lost", "lost": …}]`, `"phase_end": [{"type": "checkpoint"}, {"type": "next_phase", "phase": "aftermath"}]`.
  - `rounds` and `next` as fields (older files) still work; the editor offers *Turn into steps*.
  - `block`: steps worked out for whoever's turn it is; each **Say** is a line added, in brackets, to what the GM says (guidance such as "nobody to order: move to someone you can order"). Not written in the scene. In the editor: *Each turn's prompt adds*, in *How it works*.
  - `actions`: `{"allow": []}` (no actions at all: they just talk), `{"allow": [...]}` (only these) and/or `{"deny": [...]}` (never these, even if allowed): action ids, `#tag`, or the built-ins `move`, `go`, `ask_gm`, and two more. In the editor: *Actions* in *While it lasts* (only these / never these; type a name, a `#tag` or a built-in; "nothing" for no actions at all):
    - `just_talk` (deny it): on their go a character has to pick an action; *none* isn't offered. Give everyone something they can always do (a "Hold"). A choice that can't be used is never replaced by a guess: it's written to `Logs/unusable_answers.md` and asked again, up to *Tries per decision* times.
    - `comment` (allow it): whoever decides can first say something about the last action (prompt `comment`), once a turn, then they choose. It doesn't limit the other actions: `{"allow": ["comment"]}` allows everything.
  The running phase is kept in `Scenes/Active/phase.json`.
- `place_sheet` and `world_sheet` (optional, top level): map places and the world as sheets, used only for the map. Edit them on the **Places & world** page.
  - `fields`: `{"alert": {"type": "number" | "text" | "bool", "default": 0, "shown": true}}` (`shown`: written in the characters' prompts). Every place has the place fields; the world has the world fields. Values are kept per game in `Scenes/Active/map_state.json`, and set by hand on the map.
  - `place_sheet.traits`: `{"cleared": {"name": "Cleared", "description": "...", "shown": true}}`, tags a place can have. On a hexcrawl world map (the grid picker in the **Map** view: free places, or hexes flat-top / pointy-top), they are the terrain too: **Paint terrain** gives hexes a trait, every hex next door is a way out (characters read its direction and its shown traits, e.g. "north-east → Hex 6,2, Forest"), an empty hex becomes a place ("Hex 6,2") when someone goes there or it gets painted or named, and characters also read how many hexes away the named places are.
  - Formulas read `place.<stat>` (where the character acting is; in a step, the place the step is about), `target_place.<stat>`, `world.<stat>`, `has("place", "trait", "cleared")`, and who stands in the place: `place.here.all`, `place.here.party`, `place.here.others`, `place.here.<group>`. Actions change them like sheets: `place.alert += 1`, `world.control -= 5`, `add condition "cleared" to place` (a place trait). So do the commands `/mod place alert +1`, `/set place:Cellblock_1 waves 3`, `/trait place +cleared`, `/mod world control -5`, and `/spawn <table or sheet> <count or dice> [at <place>]`.
  - `place_sheet.party`: groups that make the party (none: everyone but characters spawned by steps, who stay in their place when the scene moves on). `place_sheet.down`: a formula (on `actor`) for characters who no longer count as standing, e.g. `has("actor", "condition", "downed")`.
  - `place_sheet.events`: steps about one place, checked after each thing that happens at the table: `enter` (the first of the party comes in), `leave` (the last one goes), `turn` (after each character's turn there), and `when`: `[{"name": "Wave down", "if": formula, "steps": [...]}]`, run when the formula turns true while the party is there (not on coming in). An undo never makes a place event fire again.
- `aim` (optional, actions with a target; or `target_is(…)` in `requires`): `"foes"`, `"friends"` or `"any"` (default), or a list of kinds (`["red_reserve"]`: only characters of those kinds). Characters on the same side (the same kind, or allied kinds) are friends — everyone is their own friend — and the others foes; targets that don't fit are left out, for the action table and for characters who reason (who see each target marked friend or foe). No kinds = everyone is "any". In the editor: an action's **Targets & range** tab, which also shows who a character at the table could target right now; **Actions at a glance** compares every action's target, range, weight and tags, and the action list can be filtered by tag.
- `info` (optional): a live fact about the action, a value spec that gives a text. Characters who reason read it after the description ("right now: …"), and it shows in the **What they can do** panel. Use it for what the description can't say: what's in reach, the odds. Empty text = nothing shown. Example: `"info": {"type": "formula", "name": "objectives_near", "args": {"far": 12}}`.
- `target_weight` (optional, actions with a target): a value spec over the actor and the target; none = 1. A target whose weight is 0 or less isn't a target of this action right now (Heal: `target.max_hp - target.hp` leaves out the unhurt). The actor itself can be a target only of actions that have a `target_weight`. Characters who reason get each action's targets sorted by it, most wanted first; the action table rolls the target with it. `target_info` (optional): what characters who reason see about each target, with stats in braces: `"{target.hp}/{target.max_hp} hp"` → *targets now: Rex (2/10 hp), Jane (7/10 hp)*. An action that needs a target and has none left isn't offered. In the editor: the **Targets** tab.
- `weight` (optional): a value spec over the actor, used for characters that don't reason. Instead of the decide call, the game rolls twice: first the action, among those **available right now** (`requires` holds, a target is left if one is needed), weighted by `weight`; then its target, weighted by `target_weight`. A weight of 0 or less leaves the action out. No weight = the ruleset's `"weights": {"default": 10}`; just talking has `"weights": {"talk": 10}`. Arguments the player would pick are picked at random among their choices (an action whose argument has no choices and no default is left out). The LLM still speaks the line. In the editor: the **Weight** tab. `/actions <who>` shows what's available and both tables with their chances.
- `tags` (optional): words like `["aggressive", "melee"]` that **AI packages** (notes in `AI packages/`, shared by every game) use to make actions likelier or rarer for characters that don't reason: a Brute has `aggressive: 3`, a Mage `melee: 0.1`. Top-level `"strength"` (a value spec over `target`, e.g. `target.hp * target.level`) is what packages that prefer the strongest or weakest target compare. A character's package comes from its frontmatter (`ai: Brute`), else its kind (`"ai": "Brute"` on the category), else its folder (`Characters/folders.json`). In the editor: the action's **Weight** tab.
- `requires` (optional): a yes/no spec; the action can only be used when it's true. It can look at the actor and the target. LLM players are only offered the action when it works on someone at the table, with the list of those targets. If it's used anyway, the roll card says **Not possible** (with `requires_text`) and nothing happens. In the editor: the **Only available when** tab.
- **Who and how far, in `requires`.** An action with a target says who it is aimed at, and its range, as conditions of its `requires`, each one of the plain *and* list: `target_is("foes")` (`"friends"`, themselves too; `"nearest"`: only the closest of the possible targets in sight; a kind's id, or several joined with *or*: only characters of those kinds) and `target.distance <= …` (a number of squares or a calculation over the actor, like `actor.range`). The game lifts them out at load as the action's aim, range and nearest, which the battle map, goals and warnings read, and the rest stays the requirement. Example: `"requires": {"type": "logic", "op": "and", "args": [{"type": "target_is", "what": "foes"}, {"type": "condition", "op": "<=", "left": {"type": "get", "path": "target.distance"}, "right": {"type": "get", "path": "actor.range"}}, …]}`. The older keys below (`aim`, `range`, `nearest`) still work.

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

A house rule can also be a whole rule written on cards and switched on or off. turnip28's *Last words*: the Character kind's `out` moment says, `if rules.last_words == "on"`: keep `{story}` in the stat *Last scene*, tell "{actor} died", give the trait *Dead*. Dead's `gained` moment is **Acts next** (`"again": "yes"`: even though they're out of play), and its *Use another prompt* is `last_words` ("You died. The scene: {scene}. Describe your last moments and words."). Their last turn has no actions, so no decision is asked: they just speak.

## `profiles` and `battles`: ready-made units and set-ups

```json
"profiles": { "fodder": { "name": "Fodder", "description": "…", "stats": { "models": 12, "move": 6 }, "traits": ["coherency"], "items": ["black_powder"] } },
"battles": { "long_march": { "name": "A Long March", "description": "…", "w": 48, "h": 48, "phase": "opening",
  "objects": [ { "name": "Bog", "kind": "terrain", "x": 4, "y": 33, "w": 9, "h": 9, "traits": ["dangerous"], "note": "…" } ],
  "units": [ { "profile": "fodder", "group": "red", "name": "Red Fodder", "at": [24, 42], "items": ["missile"] } ] } }
```

- `items` (profile or unit): item ids the unit carries, each one equipped in its slot. A battle's unit with `items` gets those instead of its profile's, also when it comes back from an earlier battle.

- `/battle <id>` (or ⚔ on the phase bar): makes a sheet at the table for each unit, draws this scene's battle map, has everyone else step out of the scene and starts the `phase`. One undo step. `/battle end` puts the units aside and brings the others back. Only sheets made from a profile are touched.
- **Your own troops come back.** A unit you renamed, described or gave a picture stays that unit: `/battle <id>` again takes the sheets that are at the table, then those put aside (`Characters/_Troops/<ruleset>`), and only makes the ready-made unit when one is missing. A sheet fits a place in `units` by the place it had last time (`battle`, `battle_unit` in its frontmatter), else by name, else by profile and group. Units you added with `/unit` come along, near the middle of their side.
- What goes back to its starting value: conditions, and every stat the rules change in play (found by itself: what a `modify` / `change` step or a `/mod` / `/set` line writes to). The rest of the sheet stays as you edited it. `"keep": true` or `false` on a sheet field decides otherwise. The starting value is the profile's, then the unit's `set`, then the sheet's own `start` line in its frontmatter: `start: models=14 panic=1`.
- `/unit <profile> <group> [name] [stat=value …]` adds one unit, e.g. `/unit brutes red "Mud Guard" models=4`.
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

### Goals built from steps

The fields above (`to`, `how`, `within`, `held`, `far`, `once`, `max`, `if`, `story`) still work. A goal can instead be built from steps, with nothing fixed in the engine:

```json
"take": {
  "text": "take {goal}",
  "candidates": { "type": "list", "of": "objects", "kind": "objective", "sort": "distance", "max": 3,
                  "if": { "type": "condition", "op": "!=", "left": { "type": "var", "name": "owner" }, "right": "ours" } },
  "offer_if": { "type": "has", "target": "actor", "kind": "trait", "name": "follower" },
  "steps": [
    { "type": "plan_move", "how": "reach", "to": "{goal}", "distance": "{distance}" },
    { "type": "if", "condition": { "type": "condition", "op": "==", "left": { "type": "var", "name": "need" }, "right": "" },
      "then": { "type": "skip" } },
    { "type": "set_var", "name": "story", "value": "moves{through} and takes {goal}" },
    { "type": "formula", "name": "move_facts" }
  ],
  "applies_to": { "tags": [["move"]] }
}
```

- `candidates`: a `list` (its names are used): what the goal can be about, in that order. `max` keeps that many (whatever the character's orders name is offered too). Left out: the goal is about the one moving ("hold your ground"). In the list's `if`, the listed one is the actor and the one moving the target.
- `offer_if`: worked out once, for the one moving; false: the goal isn't offered.
- `steps`: run for each candidate while the options are listed, looking ahead (nobody moves). `{goal}` is the candidate (the target, when it's a character); `{distance}`, `{sure}`, `{most}`, `{range}` (`""`: none) and `{any_target}` come from the move's parameter. `plan_move` plans the move and sets `moved`, `met`, `need`, `need_text`, `through`, `crossed_bad`…; `skip` drops the candidate; every `say` is part of the text after the option, joined with "; ". `there` runs steps on the board as it would be after the move; `say_warnings` adds the warnings.
- When the option is picked, the steps run again inside the action (so they can change sheets: add a condition, set a stat), the planned move is made, and the variable `story` tells it (`{through}`: the bad ground crossed).
- Going round bad ground (`battlemap.avoid`) runs the steps a second time with `avoid` on.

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
- `story` (optional): how the move is told in the story lines (third person): `{"met": "moves{through} and takes {goal}", "short": "heads{through} for {goal}, but isn't there yet"}` (`short`: not there yet; one text: both). `{through}` is " through South bog" when it crossed bad ground. After the move, `walk` sets `doing` to it, for an action's `story` step: `"{actor} {doing}"`.
- `far: true`: also offered when it's too far for this time, as a step that way. `held: false`: not the ones their side already holds. `contested` (objectives, by the `capture` rule): `false`: only where no foe stands, `true`: only where some do. Two goals then keep the names honest: "take {goal}" and "contest {goal}" (a model believes the name of an option more than the note under it). `once: true`: not when it's already so for one of them (already in some officer's range). `max` (3): at most so many, nearest first; whatever their orders name is always offered.

**Which moves offer a goal** (*Offered on* in the editor). A goal can say which actions it's for, with `applies_to` (the same as for warnings, below):

```json
"take":  { "text": "take {goal}", …, "applies_to": { "tags": [["move"]] } },
"shoot": { "text": "get {goal} in range", …, "applies_to": { "tags": [["move", "ranged"]], "except": ["vanguard"] } }
```

- `tags`: a list of tag sets. An action matches when it has **all** the tags of one set; several sets mean any of them.
- `when` (optional): your own yes/no condition, in the formula syntax, with `tagged("ranged")` for the action's tags and `actor` for whoever would use it: `tagged("ranged") and not tagged("heal")`. With `tags` too, both must fit.
- `actions`: these actions too, whatever their tags. `except`: never these.
- A parameter with `"goals": true` offers **every goal that applies** to its action, in the order of the goals; `"goals_except": ["ruin"]` leaves some out. A list (`"goals": ["shoot", "take"]`) still works and ignores `applies_to`.

The parameter's `choices`: `goals` (in this order, or `true`, see above), `distance` (what to count on), `sure` and `most` (at least, at best, when the distance is rolled: "only with a lucky roll"), `range` (how far they shoot afterwards; leave it out when they don't), `foe_info` (a text formula over the actor and, as the target, the foe they'd shoot from there, with everyone standing as after the move: whether it shoots back, for instance), `any_target` (a yes/no: they may shoot a foe that isn't the closest, like sharpshooters; the goals then list everyone they could shoot from there. To let them choose after the move: `ask_character` with `"choices": {"targets": distance, "prefer": name, "info": text formula about each}`, the foes in sight and within that distance; with one of them, or when the preferred one is among them, nothing is asked), `only_if` (`{goal id: formula}`, true or false over the actor and, as the target, the one the goal is about: in this action only, that goal is offered when it's true; e.g. no "close in on" someone they're sure to reach with a charge), `needs_target: true` (with `range`: only the moves after which the closest foe in sight is in range; when there's none, the action isn't offered at all). `ask_character` takes the same, with `also`.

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

**Being a target.** `"battlemap": {"warnings": {…}}` warns characters about the foes that could go for them. Each warning says who is warned and which of a foe's actions make it a threat:

```json
"warnings": { "closest_target": {
  "name":   "Snob in the line of fire",
  "warned": { "type": "has", "target": "actor", "kind": "trait", "name": "snob" },
  "applies_to": { "tags": [["ranged", "attack"], ["melee", "attack"]] },
  "any":    { "type": "has", "target": "actor", "kind": "trait", "name": "sharpshooters" },
  "now":    "You are the closest target of {foes}.",
  "new":    "would make you the closest target of {foes}",
  "still":  "you'd still be the closest target of {foes}",
  "safe":   "this move would put you in safety"
} }
```

- `warned` (yes/no, about the actor): who is warned; left out: everyone.
- `applies_to`: the foe's actions that count (`tags`, `when`, `actions`, `except`, as for goals). A foe is a threat when it has such an action that it could use on them: the action's `aim` allows it, its *Only available when* holds (a gun still reloading doesn't count) and they're within its `range` (no range: any distance). A ranged heal isn't an attack, so it doesn't count.
- `reach` (optional): how far a foe can go for someone, worked out with **that foe as the actor**; it replaces the actions' ranges. `any` (optional, same actor): that foe picks whoever it likes in reach, not only the closest (sharpshooters).
- A foe goes for the closest one it sees (several when equally close). Someone out of its sight or reach isn't a target.
- `now` (and `now_any`, for the foes with `any` when they aren't its closest) is told on their go, before they choose anything. `new`, `still`, `new_any`, `still_any` and `safe` go with each goal, about where that move would leave them. A text left out isn't said. `{foes}` is their names.
- Several warnings can be in force; each one is said on its own. The older `"threats": {"who", "reach", …}` still loads, as one warning.

**Warnings built from steps.** The fields above still work. A warning can instead be steps, with nothing fixed in the engine:

```json
"closest_target": {
  "name": "Snob in the line of fire",
  "warned": { "type": "has", "target": "actor", "kind": "trait", "name": "snob" },
  "before": [ { "type": "set_var", "name": "closest", "value": { "type": "list", "of": "foes", "sort": "map", "last_sep": " and ",
                                                                   "if": { "type": "formula", "name": "goes_for_you" } } },
              { "type": "if", "condition": { "type": "condition", "op": "!=", "left": { "type": "var", "name": "closest" }, "right": "" },
                "then": { "type": "say", "text": "Danger: you are the closest target of {closest}." } } ],
  "after": [ … ]
}
```

- `warned`: who gets it (the actor: the one warned).
- `before`: run on their go, before they choose; every `say` is told to them.
- `after`: run for each move they're offered, where they stand now; inside `there` the map is as it would be after the move. Every `say` is added to what the move would come to (wherever `say_warnings` is, in turnip28's `move_facts`).
- Useful pieces: a `list` of foes gives `{sees_you}`, `{you_are_closest}` and `{distance}` for each; `threat_reach` is how far a foe can go for someone with the actions that fit; the comparison `contains` tells whether a name was in an earlier list (`"as": "names"`); `"sort": "map"` keeps the battle map's order.
- The `board` ask `threats` only counts warnings written the older way.
- In formulas: `@board(ask: "threats")` is the names of the foes whose closest target they are (with `any: true`: those who can pick them anyway), empty when there are none.

**Around you, built from steps.** `"battlemap": {"around": {"title": "Around you (…)", "short_title": "…", "empty": "nothing else is on the map", "steps": [ … ]}}` replaces the built-in list (and its `words`). The steps run for each character (the actor); every `say` line is one line of the list (a text with several lines gives several). The editor's *Write it as steps* starts from today's list: a `list` of everything in sight, nearest first, each line written by the formulas `around_character` and `around_object` (which see the list's variables: `shared_variables`). A list on the battle map gives each one `{where}` ("3 squares north-east", "its edge is next to you (south)"), and map objects `{size}`, `{trait_names}`, `{owner_name}`, `{note}`, `{you_are_in}` and `{card_notes}`.

**What map things add.** A trait (such as *objective*), or a kind of map object (an entity), can have `around` in its `modifiers` (older files: a map trait in `"battlemap": {"traits": {…}}`, which the editor moves to the Traits and Entities pages): `{"type": "around", "text": "you could take it this turn", "if": "distance <= actor.move"}`. For every object with that trait or of that kind, its text is added to the object's `{card_notes}` (several joined with "; "), for whoever reads the list (`actor`); its `if` reads the object's `{distance}`, `{would_take}`, `{contested}` and the rest of the list's variables. The decide prompt leaves out objects that goals already talk about, but keeps those a card added to. On the **Dynamic context** page: *What map things add to Around you*.

You can still click a square, or use `toward X`. Goals, warnings and the wording are edited on the **Dynamic context** page, which also previews what a character at the table would read with your changes; and on the action's parameter (*a reason to move*). The pages of an action and of a trait say which warnings and goals concern them.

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

## The turn prompts: which parts go in

Each turn a character gets two prompts: deciding what to do, and speaking. `"prompt_parts"` (top level) leaves parts out of both: `{"memories": false, "rules": false}`. Parts: `system`, `character_instructions`, `rules`, `mode`, `phase`, `scene`, `scene_state`, `description`, `stats`, `memories`, `surroundings` (*Around you*), and `happened` (with `story_results`: what happened since their last turn, in *The GM says*). What you type always goes in. On the **Prompts** page: *Every turn*. The **Dynamic context** page previews the decide prompt.

## `prompts`: your own questions to a character

**What goes in, in order.** Cards can add a line of their own to a prompt (`describe` with `where: "line"` and its `prompt`). A prompt's `"order"` lists, top to bottom, `"self"` (its own text: its blocks, or the question of a prompt of your own) and the cards, as `condition:<id>`, `trait:<id>`, `item:<id>` or `stat:<field>`: `"order": ["condition:sheeped", "self"]`. The usual turn prompt's is the top-level `"turn_order"` (its own text there is what the GM says, warnings and hints). A card it doesn't list comes after `"self"`, in sheet order. On the **Prompts** page: drag them in *What goes in, in order*.

A prompt a phase uses for its turns (the phase's `prompt`) needs only `name`, `parts` (any of the turn parts above, `happened` included) and `blocks`: `[{"if": spec, "values": {name: spec}, "text": "…"}]`. On each turn of that phase, each block whose `if` holds (none: always) is added to *The GM says*, for the one whose turn it is (`actor`). Its `values` are worked out first and read as `{name}`; a block that shows an empty value is left out. For example, the last round of a parley:

```json
"parley": {"name": "The parley", "parts": {"surroundings": false, "stats": false},
  "blocks": [{"text": "Their army: {theirs}.", "values": {"theirs": {"type": "list", "of": "foes", "text": "{name} ({description})"}}},
             {"if": {"type": "get", "path": "phase.last_round"}, "text": "Nobody gives way: make it plain there will be battle today."}]}
```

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
"battlemap": { "speed": 6, "capture": { "range": 1, "trait": "follower", "condition": "held" } }
"traits":   { "bog": { "name": "Bog", "modifiers": [ { "type": "difficult" } ], "on": { "enter": [ … ] } } }
"traits":   { "objective": { "name": "Objective",
                "asks": [ { "name": "captured", "label": "How is it captured?",
                            "choices": [ ["inside", "by standing in it"], ["next_to", "by standing next to it"] ] } ],
                "modifiers": [ { "type": "holdable", "within": { "type": "if",
                    "condition": { "type": "condition", "op": "==", "left": { "type": "var", "name": "captured" }, "right": "inside" },
                    "then": 0, "else": 1 } } ] } }
"entities": { "terrain": { "name": "Terrain", "for": "map", "turns": false } }
"battles":  { "long_march": { "objects": [ { "name": "Old statue", "kind": "terrain", "traits": ["objective"],
                                             "trait_values": { "objective": { "captured": "next_to" } } } ] } }
```

- **Things on the map are entities.** Each has a `kind` (an entity of the ruleset, for `map`), `traits` (ordinary traits), `conditions` and `stats`. What it does comes from its kind's and traits' cards, written like any card:
  - modifiers `impassable` (nobody walks or stands there), `blocks_sight`, `difficult` (each square costs 2), `holdable` (sides take and hold it; `within`: how many squares away someone must stand to take it, 0 meaning inside it, default the capture `range`), `around` (words added to its line in *Around you*);
  - moments `enter`, `leave` and `stay` (at the start of the turn of someone inside): steps with that character as the actor.
  - A trait with no card named `impassable`, `blocks_sight` or `difficult` still does that (older files), and a ruleset with no `holdable` card treats kind *objective* as holdable. A trait with nothing on its card does nothing by itself; rules ask for it with `board`.
  - **A card can need a setting where it's given** (`asks`, on traits and entities): each has a `name`, a `label` and `choices` (`[value, words]` pairs). Whatever gets the card sets it right there, in `trait_values` (`{"objective": {"captured": "inside"}}`): a thing on the map (its side panel shows "Objective: [by standing in it ▾]"), a character (*Give a trait*) or an entity kind (*They start with the traits*; its things inherit the setting). The card's own modifiers read the value as a variable of that name, so the card both asks and says what each choice does. A setting that's missing is a problem the ruleset check reports. (An older `default` on the question still counts as an answer.)
  - **Characters can be held too** (a VIP): a character whose traits or kind have `holdable` is taken like an objective by a side standing within its `within`. Who holds them is their condition (the capture `condition`, `held`), with the side in `condition_values` (`{"held": {"by": "blue"}}`); they count toward the objectives a side holds.
  - A `kind` filter (in `list`, goals' "to") matches a thing's kind **or** one of its traits, so `"kind": "objective"` finds any building, statue or post that has the trait *objective*.
  - Older files' `effects` (commands per moment) still run; an object of kind `objective` from an older file still counts as holdable.
- `capture`: objects that can be held (`holdable`) are held by a side (allied kinds hold them together). After each action or move, a side with someone within `range` squares (who has `trait`, when given) takes it; with two sides there nobody holds it (who holds it is its `condition`, default `held`, stored with the side: `{"id": "held", "by": "red"}`); with nobody there it stays as it was. `"when"` (optional): `"turn"` (default) looks only at where everyone stands once the whole go is over; `"move"` looks each time a move ends, so a unit whose action has several moves (a march, then a free dash) or that makes another run takes an objective it stopped at and keeps it when it goes on. Passing by without stopping never counts. `"says": {"take": "you'd take {objects}", "contest": "you'd only contest {objects}: {foes} is there too"}` (optional): said with each goal about where that move would leave them, when it's the case.
- The `board` spec asks the map something. `from` is `"actor"` unless you say otherwise (`"there"`: where the last `plan_move` would leave the actor), `to` is `"target"`; both take a role or a name.

| `ask` | gives |
|---|---|
| `distance` | squares between the two (1 = next to each other) |
| `sees` | yes/no |
| `closest` | yes/no: `to` is the closest foe in sight |
| `inside` | the share (0 to 1) of `from`'s bodies standing in objects with `trait` |
| `behind` | the share of `from`'s bodies with an object with `trait` between them and `to`, no more than `within` (3) squares from them |
| `owned` | how many objectives the side holds (`side`: a group; else the actor's, or the side being scored) |
| `standing` | how many of the side are still on the map (with `trait`, when given) |
| `reachable` | a text, for prompts: the objects of `kind` (or with `trait`; `foes` and `friends` are kinds too, and several can be given: `"foes, objective"`) that `from` can get `within` squares of (unsaid: a thing that can be held, as close as taking it needs, from its *Can be held* setting; anything else 1), moving up to `distance`: "Objective 5 (7 squares away, held by the enemy, WARNING: crosses South bog (dangerous))". Optional: `beyond` (only what's further than that), `most` (at most so many of each kind, nearest first), `held: false` (not those its side already holds), `contested: false` / `true` (objectives: only where no foe stands / where some do) |
| `new_targets` | a text, for prompts: the foes that would become the closest in sight, `within` range, after a move of up to `distance`, and aren't already; same warning |
| `held` | who holds the object `to`, seen from `from`: `"ours"`, `"theirs"`, or empty (nobody) |
| `contested` | yes/no: foes of `from` stand on the objective `to` (by the `capture` rule) |
| `direction` | the compass word from `from` to `to` ("south-east"); empty when they touch |

Without a battle map, `board` gives `default`, else a harmless answer (distance 0, sees yes, the rest 0).

Formulas can be given a role as an input: in a formula with the input `who`, `{who}.models` is that character's stat, `has("{who}", …)` checks them, and `"{{who}.name}"` is their name in a text.

## You play too

The **What they can do** panel shows the active character's actions right now, with targets, distances and choices: the same list a reasoning character gets, and why the others aren't possible. **Do it** takes their turn without the LLM (hooks, turn order and undo work as usual). **Let X act** leaves the turn to them, so each side can be yours or the AI's, turn by turn. `/act <who> <action> [@target] [param=value]` does the same.

## Reactions: a card that steps in while an action resolves

A condition, trait or item can carry `"reactions"`: rules that run *inside* an action or a formula, at a moment the engine already knows. Nothing is placed by hand in the action: the moments are its rolls (by label), its remembered values (by name), its outcomes, its start and its end.

```json
"close_combat": { "reactions": [
  { "to": "charge", "at": {"roll": "charge"},
    "if": {"type": "condition", "op": "<", "left": {"type": "var", "name": "roll"}, "right": {"type": "var", "name": "needed"}},
    "steps": [ {"type": "reroll"} ] }
]}
```

| Key | Meaning |
|---|---|
| `to` | an action id or a formula name |
| `at` | `"start"`, `"end"`, `{"roll": label}`, `{"value": name}`, `{"outcome": label}` or `{"outcome": "*"}` (any outcome) |
| `whose` | who must have the card: `"actor"` (default), `"target"`, `"nearby"`, or in a formula `"{input}"`, the one that input names (shoot's `"{who}"`) |
| `within`, `who` | `nearby` only: the range in squares (required) and who may react: `ally_of_actor`, `ally_of_target`, `foe_of_actor`, `anyone` |
| `if` | only when this is true. At a roll, `roll` is its total; `reactor` is the one reacting |
| `answers` | who answers its “Ask a character”: `full` (their model, full prompt), `reasoning` (their model if they reason, else the first answer), `gm`, `table` (with `answer_table`, a roll table). Default: the ruleset's top-level `"reaction_answers"`, else `reasoning` |
| `steps` | run right there; they read and change the action's values |

Two steps only work in a reaction: **Roll again** (`reroll`, the roll once more, the new result counts) and **Cancel the action** (`cancel`, it stops there and doesn't count).

When several cards react at the same moment they run in the action's `"reaction_order": {"roll:charge": ["close_combat", "coherency"]}`, then in sheet order. The editor's “Reacting here” list on the action's page sets it by dragging. A moment reached again while its reactions run (a rerolled roll) doesn't call them again. When goals or option lines only look ahead, a reroll isn't rolled.

## Older forms (they still load)

Files written before the current forms keep loading and playing the same. The editor shows most of them with a button to turn them into the current form. Write new rules the current way.

### A phase without `turns`

Without `turns`, a phase reads the fields below; the editor shows it as before, with **Switch to the new form** (its `hooks` are kept and still run, before the events' steps).
    - `order`: `alternate` (sides take turns, see below), `free` (you pick who acts, as without phases), `initiative` (`initiative`: a formula worked out for each character in the scene, highest first, e.g. `actor.dex + roll(1d20)`; `reroll: true` works it out again each round) or `groups` (`groups`: group ids, in order; table order within a group). With an order, the next character becomes active after each turn; after the last one the round ends. Next skips a turn.
    - `order: "alternate"`: one character of a side acts, then one of the next side, each once a round. `groups`: the sides. `sides` says how allied kinds (see `allies` under `categories`) play here: `"groups"` (default): each kind takes its own turns; `"allies"`: allied kinds play as one side. You can also group kinds by hand: a list inside `groups` is one side (`"groups": [["red", "red_reserve"], "blue"]`). In the editor: *How allied groups play*. `first`: who starts, a group, `"roll"` (a roll-off, the default) or `"same"` (as in the phase before). `stages`: `[{"name": "Officers", "if": spec}, {"name": "The rest"}]`, everyone a stage fits acts before the next stage, and the side that finishes a stage first starts the next one. `pick`: a value spec, the highest of the side is proposed first (you can click another of that side). An action can make someone act next, inside the same go, with the `activate` step.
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
    - `prompt` (optional): the id of a prompt (see `prompts`) that builds the turns while the phase lasts: its `parts` go in or stay out (over `prompt_parts`), and its `blocks` are added to *The GM says*. In the editor: *Turn prompt*.
    - `actions`: `{"allow": []}` (no actions at all: they just talk), `{"allow": [...]}` (only these) or `{"deny": [...]}` (all but these): action ids, `#tag`, or the built-ins `move`, `go`, `ask_gm`. Actions that aren't allowed are offered neither to reasoning characters nor on the action table.
    - `hooks`: `phase_start`, `round_start`, `turn_start`, `turn_end`, `round_end`, `phase_end`, each a list of steps run in order, inside the undo step:
      `{"type": "do", "lines": ["/mod {who} gold +2d6", "Text written to the scene."]}` (commands `/mod` `/set` `/cond` `/trait` `/r`),
      `{"type": "action", "action": "charm_check", "against": "main"}` (rolls an action, like `turn_start` at the top level),
      `{"type": "ask_gm", "text": "Anyone changes equipment?", "choices": [{"label": "Yes", "lines": [...]}]}` (no choices: your answer is written to the scene),
      `{"type": "ask_character", "text": "Rest or keep watch?", "choices": [{"label": "Rest", "lines": ["/mod {who} stamina +5"]}, {"label": "Keep watch"}]}` (the character's model picks, with the decision model).
      Turn hooks are for the character whose turn it is; phase and round hooks run once, or `"who": "each"` for each character in the scene. Optional `"kinds": [group]` and `"if": formula` (e.g. `actor.gold < 10`). In lines: `{who}`, `{round}`, `{phase}`.
    The running phase is kept in `Scenes/Active/phase.json`.
    Steps can also be `{"type": "change", "on": "place" | "world" | "who", "path": "alert", "op": "add" | "sub" | "set", "value": formula}`, `{"type": "trait", "on": "place" | "world" | "who", "trait": "cleared", "add": true}` (on `who`: a condition) and `{"type": "spawn", "what": "Prison mobs", "count": formula}` (copies from a roll table, whose entries name sheets, or of a sheet, into the place; `{place.table}` reads a place stat). Phase and round steps can run `"who": "each_place"`: once for each map place (their `if` reads `place.*`).

### `turn_start` at the top level

Use a phase's `turn_start` moment instead (**Phases** page): it runs any steps, including `action`. Files with this top-level list keep loading and playing, but the editor no longer has a page for it.

```json
"turn_start": [ { "kinds": ["mob"], "action": "charm_check", "against": "main" } ]
```

When the turn of a character of one of `kinds` starts (no `kinds` = everyone), the game resolves `action` (skipped silently when its `requires` isn't met) with them as the actor, before the LLM decides what to do. `against` is a kind: the target is the first character of that kind at the table, and the roll is skipped if there's none. The roll line goes into the scene, and undo / try again cover it. Typical use: the action gives or removes a condition (`friendly`), and other actions check it in `requires`.

### `battlemap.words`

**Wording.** `"battlemap": {"words": {"friend": "ally", "around_line": "{name} ({label}): {where}"}}` changes how the *Around you* list and what a move would come to read, one line at a time. Words in braces are filled in by the game. Each word left out keeps its default (`wording.py` lists them all).

### Other older keys

- `sheet.fields` (instead of the characters' kind's `stats`), `rounds` and `next` on a phase (instead of the *Lasts … rounds* and *Then start a phase* steps), `"threats"` (one warning, instead of `battlemap.warnings`), map traits in `battlemap.traits` (instead of the Traits and Entities pages), `effects` on map objects (commands per moment, instead of the cards' moments), objects of kind `objective` (instead of the trait *objective*), a question's `default` (instead of a setting given where the trait is), the combined `actions` modifier (instead of *Allows* and *Forbids*), and `aim` / `range` on actions (instead of conditions in `requires`).

## Specs: how an action resolves

A spec is a JSON tree. Literals (`3`, `"text"`, `true`) are allowed anywhere. Strings may contain `{placeholders}`: a param name, a variable, `actor`, `target`, `outcome`, or a path like `actor.cliches.{cliche}.level`.

| type | fields | returns |
|---|---|---|
| `constant` | `value` | the value |
| `text` | `template` | rendered string |
| `list` | `of` (`"any"`, `"friends"`, `"foes"`, `"objects"`: the map's objects, `"everything"`, or a list of group ids); for objects `kind` and `trait`; `seen` (yes: only those in sight); `if`; `from` (actor; `"there"`: where the last `plan_move` would leave them); `sort` (`"order"` or `"distance"`: nearest first); `max`; `text`, `sep`, `others`; `as` (`"names"`: a list of names instead of a text) | the characters (and objects) that fit, each written with `text`. Each exposes `{name}`, `{description}`, `{group}`, `{relation}`, `{kind}`, `{traits}`, `{note}`, `{owner}` (ours / theirs / empty), and on a battle map `{distance}`, `{direction}` (south-east), `{where}` ("6 squares south", "next to you") and `{nearest_foe}` |
| `param` | `name` | the param (asks the GM if needed) |
| `get` | `path`, optional `default` | value at `actor.…` / `target.…` / `vars.…` / `ground.…` (and `self.…` inside a modifier), or the running phase: `phase.id`, `phase.name`, `phase.round`, `phase.rounds`, `phase.last_round`, `phase.turn`, `phase.turns` (this round's turns, counted so far / in all; 0 in a free order), `phase.last_turn` (missing when no phase runs). Missing (e.g. an NPC with no sheet) → `default`, else the GM is asked |
| `set_var` / `var` | `name`, `value` | store / read a variable |
| `dice_roll` | `formula` **or** `count`, `sides`, `modifier`; `label` | the total (recorded in the roll line) |
| `dice_pool` | `count`, `at_least`, `sides` (6), optional `beyond`, `ones`, `label` | how many dice show `at_least` or more; a 1 always fails. `at_least` above the sides (7+ on a d6): with `beyond` (unsaid: the ruleset's `"dice": {"improbable": N}`, set under **Options → Dice**), a die on its highest face is rolled again and needs that; without either nothing succeeds. turnip28 says `"dice": {"improbable": 4}` once: a 6, then 4+. `ones`: a variable that gets the number of unmodified 1s |
| `repeat` | `steps`, `until`, optional `max` (20) | does the steps at least once, then again until `until` is true |
| `board` | `ask`, and see *The battle map in rules* | number or yes/no |
| `walk` | `distance`, and `how` (`"toward X"`, `"away from X"`, `"north"`, `"to 12,9"`) or `charge` (who it may touch); `who` (actor), `trait` (dangerous) | squares moved. Sets the variables `moved`, `doing` (the move told: its goal's `story`, else "moves[ through …]"; "" when it didn't move), `through` (" through South bog" or ""), `contact` (a charge reached its target), `met` (they got where they wanted to go, or did what the goal says), `toward` (with a goal about a foe, like "get Durg in range": that foe; else empty) and `crossed` (how many objects with `trait` it went through) |
| `flee` | `distance`, `who` (actor), `from` (target), `trait` | runs straight away, through anyone, at least that far and until it's clear. Sets `moved`, `crossed`, `crossed_groups` (groups run through) and `edge` (it hit the map's edge or something impassable) |
| `activate` | `target`, `order` (optional) | they act next (an `alternate` phase: in the same go; the actor itself: once more). With an `order`, they do exactly that (see *Orders*) |
| `tell` | `text`, `who` (actor) | nothing happens in the game: that character is told this, in plain words, for what they say after the dice (option `speak_after`). As text: `@tell(text: "You shoot and hurt nobody.")`. Only about what matters to them: what they managed, who fell, what went wrong |
| `say` | `text` | nothing happens in the game: a line for the prompt block being built (a goal's option, a warning, Around you). Placeholders work |
| `could_use` | `on`, `who` (actor), `actions` (a condition read with each action as the one being worked out, so `tagged` works; left out: all) | a text: the names of the fitting actions they could use on `on` right now, joined with commas; empty when none |
| `plan_move` | `to`, `distance`, `how` (`reach`, `aim`, `cover`, `inside`, `away`, `stay`), `within` (1), `avoid` (yes: never through bad ground), `preview` (yes: only plan it), `who` (actor) | the squares moved: the best move for that reason, as a goal makes it. Sets `moved`, `met` (yes: the reason is fulfilled), `through` (" through South bog"), `there` (the square they end on). Looking ahead (a goal's option line, or `preview`) nobody moves; `board` and `list` with `from: "there"` then measure from where they would end |
| `ask_character` | `who` (actor; a role or a name), `text`, `choices: ["Follow", "Stay"]` or `{"goals": […], "distance": 6, "also": ["Stay here"]}` (see *Goals*), or `{"moves": true, "also": ["Stay here"]}` (everywhere they can go on the battle map, as it is at that moment; you can also click a square), `prompt` (a custom prompt's id, optional), `for` (the goals are those of that character instead: an officer choosing where a unit goes) | the label they pick (ready for `walk`'s `how`), also written under the roll line. Their group's *Played by* says who answers (else whoever plays the turn): you're asked, or that character's model picks (or chance, if they don't reason) |
| `can` | `action`, `who` (actor), `on` (anyone) | a text: who they could use that action on right now ("Durg (3 squares north)"), "yes" for an action without a target, empty when it isn't possible. `on` (a name, or `target`): only about that one, so empty means they can't use it on them |
| `stop` | `label` (optional) | the action ends here, even from inside a formula; what it did so far counts, and `label` becomes its outcome |
| `board` `objectives` | `contested` (yes: those contested instead), `charge` (who), `distance`, `gone` (who) | a text, by the `capture` rule: the objectives `from` would take where it stands. `charge`: as if it had charged that one first (a name, `target`, or `closest`), going at most `distance`. `gone`: as if that one weren't there any more. So a charge can say what winning means: contested now with `charge: target`, taken with `charge: target, gone: target` |
| `board` `targets` | `distance` | a text: the foes in sight and within `distance`, closest first: "Durg (7 squares away), Jane (9 squares away)" |
| `retarget` | `prefer` (a name, optional); `any` (yes/no) and `range`: the preferred one is taken even when it isn't the closest, if it's in sight and in range | the target becomes the closest foe in sight, e.g. after a move (of several equally close ones, the preferred one); gives the name, or an empty text |
| `math` | `op`: add, sub, mul, div, floor_div, mod, min, max, abs; `args: [...]` | number |
| `condition` | `op`: `>=` `>` `<=` `<` `==` `!=`; `left`, `right` | bool |
| `logic` | `op`: and, or, not; `args` | bool |
| `tagged` | `tag` | bool: the action has that tag (in `applies_to`'s `when`; text: `tagged("ranged")`) |
| `if` | `condition`, `then`, `else` | branch result |
| `sequence` | `steps: [...]` | last step |
| `ask_dm` | `prompt`, `kind` (number/text/bool), `default`, `choices`, `label` | the GM's answer |
| `table` | `table`, `key`, optional `column`, `default` | row or cell |
| `formula` | `name`, `args: {input: value}` | the result of one of the ruleset's formulas |
| `modifier_total` | `target` (actor/target/`self`/a variable holding one), `key` | sum of that key over the target's conditions and traits; the breakdown is added under the roll line. NPC with no sheet → 0 |
| `has` | `target`, `kind` (condition/trait/item/equipped), `name` | bool. `item`: carries it (name or id). `equipped`: has a working item in the slot named `name`. For an NPC with no sheet, the GM is asked |
| `item_stat` | `target`, `slot`, `stat`, optional `default` | the stat the item equipped in that slot gives (its `stats`), or `name`. Nothing there or broken → `default` (else 0) |
| `disarm` | `target`, `slot`, `to` (ground/actor/bag) | takes the item out of the slot: on the ground, to the actor, or unequipped |
| `equip` | `target`, `item` | readies one of their items (name or id); whatever was in that slot goes to the bag |
| `pick_up` | `target`, `item`, `equip` (default true) | takes an item from the ground |
| `leave_table` | `target` | that character leaves the scene once the action is done: their sheet moves off the table (to `Characters/`). Undo brings them back. No sheet → reported for the GM |
| `modify` | `target` (actor/target), `path`, `op` (add/sub/set), `value`, `min`, `max` | new value. Applied to the sheet; with no sheet it's reported for the GM to track |
| `add_condition` / `remove_condition` | `target`, `condition` | — |
| `outcome` | `label`, optional `text` | sets the result shown in the roll line |
| `log` | `text` | adds a line under the roll line |
| `story` | `text` | a line of what happened, in plain words, for everyone (third person: `"{actor} charges at {target}"`). Written under the roll (📖). With `"options": {"story_results": true}` it's all characters read of the roll |

Effects apply **automatically** once the whole action resolves. `/undo` reverts the roll line and every sheet change. `try again` replays the turn, offering your earlier answers as defaults.

These spec names mirror the node editor's `toSpec()` output, so packs can later be exported from the editor instead of written by hand.

## The catalog: every step and value at a glance

The engine declares every step and value once, in `catalog.py`: its group, its parameters and what they may be. The editor builds "+ add a step", its forms and its sentences from it, and the validator checks required parameters (no `?`) and fixed choices. This table is written from it (`python catalog.py --markdown`); the details of each are in *Specs* above.

<!-- catalog:start -->
| Type | Group | Use | What it does | Parameters |
|---|---|---|---|---|
| `sequence` | flow | step | Do in order: Runs the steps one after another. | `steps`? |
| `if` | flow | both | If: Checks a comparison, then does one thing or the other. | `condition`, `then`?, `else`? |
| `set_var` | flow | step | Remember: Keeps a value under a name, to use it later (e.g. a roll). | `name`, `value`? |
| `ask_dm` | flow | both | Ask the GM: Asks you during play, e.g. a difficulty. | `prompt`?, `kind`? (number / text / bool), `default`?, `label`? |
| `repeat` | flow | step | Repeat: Does its steps at least once, then again until this is true. | `steps`?, `until`?, `max`? |
| `activate` | flow | step | Acts next: Someone takes their turn right after this one (an order given). With an order, they do exactly that. | `target`?, `order`?, `again`? (no / yes) |
| `stop` | flow | step | Stop here: The action ends here; what it did so far counts. For when nobody is left to go on. Also works inside a formula. | `label`? |
| `skip` | flow | step | Don't offer it: In a goal's steps: this candidate isn't offered. Anywhere else it does nothing. |  |
| `ask_character` | flow | value | Ask a character: Someone chooses during the action: you, when you play the turn; their model, when the AI does. The answer is the text of the choice. Change the list of choices in the quick-edit card or Raw JSON. | `who`?, `for`?, `text`?, `prompt`? |
| `outcome` | telling | step | Result: The result written on the roll card (Success, Hit…). | `label`?, `text`? |
| `log` | telling | step | Add a line: An extra line under the roll card. | `text`? |
| `tell` | telling | step | Tell them: What happened, in plain words, for one character. With the option "Dice before words" they read it, then tell it their own way. It isn't written in the roll line. | `who`?, `text` |
| `say` | telling | step | Say: A line for the prompt block being built (a goal's option, a warning, Around you). Placeholders work. | `text` |
| `say_warnings` | telling | step | Say the warnings: Says the battle-map warnings (see "warnings") that standing here would bring, compared with where they stand now. |  |
| `story` | telling | step | Story line: A line of what happened, in plain words, for the characters' story. With "Story only" this is all they read of the dice. | `text` |
| `modify` | sheets | step | Change a stat: Changes a value on a sheet. Applied automatically; Undo reverts it. | `target`?, `path`?, `op`? (add / sub / set), `value`?, `min`?, `max`? |
| `add_condition` | sheets | step | Add a condition: Puts a condition on someone. | `target`?, `condition` |
| `add_trait` | sheets | step | Give a trait: Gives someone a trait (Dead, Veteran). | `target`?, `trait` |
| `remove_trait` | sheets | step | Take a trait away: Takes a trait off someone. | `target`?, `trait` |
| `remove_condition` | sheets | step | Remove a condition: Takes a condition off someone. | `target`?, `condition` |
| `disarm` | sheets | step | Disarm: Takes the item out of someone's slot. | `target`?, `slot`?, `to`? (ground / actor / bag) |
| `equip` | sheets | step | Ready an item: Someone readies one of their own items (by name or catalog id). Whatever was in that slot goes back in the bag. | `target`?, `item`? |
| `leave_table` | sheets | step | Take off the table: Someone leaves the scene (a mob flees): their sheet goes off the table once the action is done. Undo brings them back. | `target`? |
| `pick_up` | sheets | step | Pick up: Someone takes an item lying on the ground. | `target`?, `item`?, `equip`? (true / false) |
| `walk` | moves | step | Move on the battle map: Someone walks up to this many squares. Afterwards: moved, contact, crossed (terrain with the trait) can be read. | `who`?, `how`?, `charge`?, `distance`?, `trait`? |
| `flee` | moves | step | Run away on the battle map: Someone runs straight away from another, through anyone. Afterwards: moved, crossed, crossed_groups, edge can be read. | `who`?, `from`?, `distance`?, `trait`? |
| `plan_move` | moves | both | Move with a purpose: The best move toward a reason, like a goal: reach it, aim at it, take cover from it, get inside it, get away, or stay. Sets {moved}, {met} (yes when the reason is fulfilled), {through} (" through South bog") and {there}. Looking ahead (a goal's option line, or "only plan it") nobody moves, and "from there" measures from where they would end. Also sets {how}, {need} and {need_text} (squares to get there: "6 squares"), {moved_text}, {crossed_bad} and {bad_trait}. In a goal, "avoid" defaults to the option being offered "going round". | `who`?, `how`? (reach / aim / cover / inside / away / stay), `to`, `distance`, `within`?, `avoid`?, `whole`?, `preview`? |
| `there` | moves | both | From where the move ends: The steps inside see the battle map as if the last planned move ("Move with a purpose") had been made: distances, sight, objectives. | `steps`? |
| `board` | battle map | value | Ask the battle map: Distance, sight, the closest foe, terrain, objectives held, who is still standing. Without a battle map: the default, or a harmless answer. | `ask`? (distance / sees / closest / inside / behind / owned / standing / reachable / new_targets / targets / threats / objectives / held / contested / direction / closest_foe), `from`?, `to`?, `trait`?, `kind`?, `beyond`?, `most`?, `charge`?, `gone`?, `contested`?, `held`?, `distance`?, `within`?, `default`?, `seen`?, `prefer`?, `any`?, `range`? |
| `could_use` | battle map | value | Actions they could use: The names of the actions that fit (a condition read with each action: "tagged" works) that they could use on someone right now, joined with commas. Nothing: empty. | `who`?, `on`, `actions`? |
| `threat_reach` | battle map | value | How far they can go for someone: The longest range of their actions that fit (a condition read with each action: "tagged" works; left out: all) and that they could use on that one (its requirements and who it is aimed at). An action with no range: 9999. None: 0. | `who`?, `on`?, `actions`? |
| `retarget` | battle map | value | Aim at the closest foe: The target becomes the closest foe in sight (empty when there is none). | `prefer`?, `any`?, `range`? |
| `has` | conditions | value | Has condition / trait / item: Yes or no: does someone have it right now? "Something equipped in" checks a slot (a broken item doesn't count). For characters without a sheet, you're asked. | `target`?, `kind`? (condition / trait / item / wears / equipped), `name`? |
| `condition` | conditions | value | Compare: True or false, for If. | `left`, `op`? (>= / > / <= / < / == / != / contains), `right` |
| `logic` | conditions | value | And / Or / Not: Combines comparisons. | `op`? (and / or / not), `args`? |
| `can` | conditions | value | Could do: Who someone could use an action on right now, as text ("Durg (3 squares north)"); "yes" for an action without a target; empty when it isn't possible. With "on": only about that one (empty: they can't). For prompts and conditions. | `who`?, `action`, `on`? |
| `tagged` | conditions | value | Action is tagged: Yes or no: does the action being worked out have this tag? | `tag` |
| `target_is` | conditions | value | The target is…: Yes or no: is the target a foe, a friend (themselves too), the nearest foe in sight, or one of a group? In Only available when, it picks who is offered as a target; with target.distance <= … it sets the range. | `what`? (foes / friends / nearest) |
| `dice_roll` | values | both | Roll dice: Rolls dice. Shown on the roll card. | `formula` or `count`/`sides`/`modifier`, `label`? |
| `param` | values | value | Parameter: A value of this action, picked by the player or asked to you. | `name` |
| `get` | values | value | Stat: A value from a character sheet. If the target has no sheet, you're asked. | `path`, `default`? |
| `var` | values | value | Remembered value: A value kept with Remember, or one of a formula's inputs. | `name` |
| `modifier_total` | values | value | Total modifiers: Adds up a named modifier from someone's conditions and traits (e.g. damage_reduction). 0 if none. | `target`?, `key`? |
| `item_stat` | values | value | Item stat: A stat the item someone has equipped in a slot gives (its stats), or its name. | `target`?, `slot`?, `stat`?, `default`? |
| `formula` | values | both | Use a formula: Runs one of the ruleset's formulas (defined once under Formulas). | `name`?, `args`? |
| `with_target` | values | value | With someone else as the target: Works out a value (often a formula) as if that character were the target. | `target`, `value` |
| `math` | values | value | Calculate: Arithmetic on numbers. | `op`? (add / sub / mul / div / floor_div / min / max / mod / abs), `args`? |
| `table` | values | value | Look up in a table: Reads a row of one of your tables. | `table`?, `key`?, `column`? |
| `dice_pool` | values | both | Roll a dice pool: Rolls several dice and counts the successes: each die showing the number needed or more. A 1 always fails. "Beyond": when more than the highest face is needed (7+ on a d6), a die on its highest face is rolled again and needs this. | `count`?, `sides`?, `at_least`?, `beyond`?, `ones`?, `label`? |
| `text` | values | value | Text: Text with {placeholders}. | `template`? |
| `list` | values | value | List: Characters in play, and with "of: map objects" or "everything" the battle map's objects too, each written with the text and joined (or given as a list of names). Each one exposes {name}, {description}, {group}, {relation}, {kind}, {traits}, {note}, {owner} (ours / theirs), and on a battle map {distance}, {direction}, {where} (6 squares south) and {nearest_foe} (yes / no). Map objects also expose, by the capture rule, {would_take} (yes: standing here takes it), {contested} (foes are on it) and {contested_by} (the foes who stop you from taking it), and {hides_you} (it stands between you and the closest foe). The text can also be a calculation, worked out for each one. Characters on the map also expose {sees_you} (they can see the one asking) and {you_are_closest} (no foe of theirs that they see is closer than the one asking: they would go for them). | `of`? (any / friends / foes / objects / everything), `linked`?, `linked_to`?, `kind`?, `trait`?, `seen`?, `if`?, `from`?, `sort`? (order / distance / map), `max`?, `text`?, `sep`?, `last_sep`?, `as`? (text / names), `others`? |
| `for_each` | phase | step | For each: Only in a phase's events, at the top: does its steps once for each character in the scene (each one the actor in turn), each one of a group, or each map place (the place the steps read and change). | `of`? (characters / places), `group`?, `if`?, `steps`? |
| `write` | phase | step | Write in the scene: A line of narration in the scene (in italics), as it happens. Placeholders work: {actor.name}, {phase.round}. | `text` |
| `checkpoint` | phase | step | New checkpoint: The part of the scene that ends here gets summarised, and the characters keep their memories of it. At most one per undo step: a second one in the same step does nothing. |  |
| `set_rounds` | phase | step | Lasts … rounds: How many rounds the phase lasts: after that round it ends, and its next one starts. Any value: a number, a formula, an if. Usually in “When the phase starts”. Read it as phase.rounds and phase.last_round. Without one, the phase runs until you end it. | `value` |
| `end_phase` | phase | step | End this phase now: The phase ends at once and its next one starts (as when its last round ends). Inside an If: “at the end of each turn, if every faction's rules hold, end this phase now”. |  |
| `in_list` | values | value | In a list: Reads a list stat (a roster, an inventory…): give “count” (how many fit), “total” (the sum of a stat of those that fit), “names” or “entries”. Each entry is read as entry.<stat>, with its profile's stats, traits and items filled in (entry.traits). | `list`, `if`?, `give`? (count / total / names / entries), `field`? |
| `add_to_list` | lists | step | Add to a list: Adds an entry to a list stat: {"profile": "fodder", "name": "…"} or any stats. | `list`, `entry` |
| `remove_from_list` | lists | step | Remove from a list: Removes the entries of a list stat that fit. | `list`, `if` |
| `choose` | lists | both | Choose: Someone picks one option: profiles, items, traits, conditions, entities, or any list. Options are filtered by “only those where” (read as option.<stat>). With “add to”, the pick goes into that list, and options that would break its owner's “Must hold” rules for good are left out. Who decides: the ruleset's default (Options), or here: the player / GM, the LLM (full prompt or reasoning only), or a roll table. | `from`, `if`?, `question`?, `add_to`?, `answers`? ( / gm / full / reasoning / table), `table`?, `save_as`? |
| `bring_in` | lists | both | Bring them in: Each entry of a list (a roster) becomes someone at the table, in the list owner's group, placed on the battle map: inside an object with that name or trait, else next to someone, else with their group. Gives the names made. | `list`, `if`?, `where`?, `near`? |
| `rules_hold` | values | value | Their rules hold: Yes when every “Must hold” rule on the cards they hold passes. “groups”: every faction. | `who`?, `when`? ( / always / before_play) |
| `next_phase` | phase | step | Then start a phase: Which phase starts when this one ends, however it ends (its last round, a side has lost, or you end it from the phase bar). Put it in “When the phase ends”; inside an If to choose. The last one run counts; empty: no phase. | `phase`? |
| `declare_winner` | phase | step | Declare the winner: Works out the score of each side of the phase (the calculation reads that side: @board(ask: "owned")), then writes who wins, or a draw. Also shown as the score so far. | `score` |
| `end_if_lost` | phase | step | A side has lost: Checks each side of the phase: when only one side is left that hasn't lost, it wins, and the phase ends (its next one starts). | `lost`, `checkpoint`? (true / false) |
| `spawn` | phase | step | Spawn: Brings new characters into the place: from a roll table, or copies of a sheet. {place.x} and {world.x} work in the name. | `what`, `count`? |
| `use_action` | phase | step | Use an action: Someone performs one of the ruleset's actions now (its requirements must hold). Against: the first character of that group, or nobody. | `action`, `against`? |
| `reroll` | flow | step | Roll again: In a reaction: that roll once more, and the new result counts (the roll line shows both). At a roll's moment, the roll is the one just made; elsewhere, name it. Looking ahead (a goal's option line), nothing is rolled. | `roll`?, `into`? |
| `cancel` | flow | step | Cancel the action: In a reaction: the action stops here and its outcome says who cancelled it (a spell blocked, a shot parried). What it already did stays. | `label`? |
<!-- catalog:end -->
