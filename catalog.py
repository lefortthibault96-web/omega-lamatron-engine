"""The catalog: every step and value a ruleset can use, declared once.

Each entry says what the editor needs to offer it and what the validator checks:
  label     its name in the editor
  group     where "+ add a step" lists it (GROUPS, in that order)
  use       "step" (something that happens), "value" (something worked out) or "both"
  menu      its wording in "+ add a step", when it differs from the label
  noun      its wording when a value slot asks "what kind of value?"
  help      one line, shown when it is picked or hovered
  params    its parameters: name, kind (KINDS), label, and optionally choices,
            required, default (the default when it is left out), also (other
            spellings accepted but not offered) and show (how the
            editor's sentence shows it: quote, verb, spaces, who, value)
  default   what a new one looks like ("@first:conditions" = the ruleset's first condition)
  sentence  how the editor's sentence reads, for a step: {param} is a blank to click,
            [ ... ] is left out when a blank in it is empty, ((...)) is soft, **...** bold.
            A list of {"when": {param: value or "*"}, "text": ...} picks the first that fits.
  phrase    the same, for a value inside a sentence
  hidden    kept for old files, not offered
  container holds other steps, so "+ add a step" doesn't offer it
  where     where it may be used ("any" for now)

The engine reads SPEC_TYPES from here, the validator checks choices and required
parameters, the editor builds its menus and forms from it (GET /api/catalog), and
FORMAT.md's reference table is written from it (python catalog.py --markdown).
"""
import json

GROUPS = ["flow", "telling", "sheets", "moves", "battle map", "conditions", "values", "phase"]

# Parameter kinds: each has one widget in the editor.
KINDS = {
    "value": "a number, a text or a calculation", "value?": "the same, optional",
    "lit?": "a plain number or text, optional", "text": "text with {placeholders}",
    "choice": "one of a fixed set", "who": "a character: the actor, the target, a place, or a {variable}",
    "stmt": "a step", "stmts": "a list of steps", "values": "a list of values",
    "dice": "a dice formula (2d6+1) or a number of dice", "path": "a stat, from actor. or target.",
    "relpath": "a stat on the sheet", "var": "a remembered value", "param": "one of the action's parameters",
    "cond": "a condition", "hasname": "a condition, trait, item or slot", "modkey": "a modifier name",
    "slot": "an item slot", "itemstat": "a stat of an item", "table": "one of the ruleset's tables",
    "formulaname": "one of the ruleset's formulas", "formulaargs": "the formula's inputs",
    "action": "one of the ruleset's actions", "tag": "an action tag",
    "field": "a stat on the sheet", "number": "a plain number", "how": "how a stat reads: words, a calculation, or hidden",
    "groups": "groups, in order (several together: one side)", "stages": "the stages of a round",
    "prompt": "one of the ruleset's prompts", "phase": "one of the ruleset's phases, or a calculation that gives one", "promptpick": "every prompt, the usual turn prompt, or one of the ruleset's prompts", "first": "who starts: a roll-off, as before, or a group",
}

CATALOG = {'sequence': {'label': 'Do in order',
              'group': 'flow',
              'use': 'step',
              'help': 'Runs the steps one after another.',
              'params': [{'name': 'steps', 'kind': 'stmts'}],
              'default': {'type': 'sequence', 'steps': []},
              'container': True},
 'if': {'label': 'If',
        'group': 'flow',
        'use': 'both',
        'menu': 'If … otherwise …',
        'noun': 'one value or another',
        'help': 'Checks a comparison, then does one thing or the other.',
        'params': [{'name': 'condition', 'kind': 'value', 'label': 'this is true', 'required': True},
                   {'name': 'then', 'kind': 'stmt', 'label': 'then'},
                   {'name': 'else', 'kind': 'stmt', 'label': 'otherwise'}],
        'default': {'type': 'if',
                    'condition': {'type': 'condition',
                                  'op': '>=',
                                  'left': {'type': 'var', 'name': 'roll'},
                                  'right': 10},
                    'then': {'type': 'outcome', 'label': 'Success'},
                    'else': {'type': 'outcome', 'label': 'Failure'}}},
 'set_var': {'label': 'Remember',
             'group': 'flow',
             'use': 'step',
             'menu': 'Roll dice and remember the result',
             'help': 'Keeps a value under a name, to use it later (e.g. a roll).',
             'params': [{'name': 'name', 'kind': 'text', 'label': 'as', 'required': True, 'show': 'spaces'},
                        {'name': 'value', 'kind': 'value', 'label': 'the value'}],
             'default': {'type': 'set_var',
                         'name': 'roll',
                         'value': {'type': 'dice_roll', 'formula': '1d20', 'label': 'roll'}}},
 'ask_dm': {'label': 'Ask the GM',
            'group': 'flow',
            'use': 'both',
            'menu': 'Ask the GM something',
            'noun': 'an answer from the GM',
            'help': 'Asks you during play, e.g. a difficulty.',
            'params': [{'name': 'prompt', 'kind': 'text', 'label': 'question'},
                       {'name': 'kind',
                        'kind': 'choice',
                        'label': 'answer is a',
                        'choices': [['number', 'number'], ['text', 'text'], ['bool', 'yes/no']],
                        'default': 'number'},
                       {'name': 'default', 'kind': 'lit?', 'label': 'default'},
                       {'name': 'label', 'kind': 'text', 'label': 'label on the card'}],
            'default': {'type': 'ask_dm', 'prompt': 'Difficulty?', 'kind': 'number', 'default': 10},
            'sentence': 'Ask the GM “{prompt}”',
            'phrase': "the GM's answer to “{prompt}”[ ((default {default}))]"},
 'repeat': {'label': 'Repeat',
            'group': 'flow',
            'use': 'step',
            'help': 'Does its steps at least once, then again until this is true.',
            'params': [{'name': 'steps', 'kind': 'stmts'},
                       {'name': 'until', 'kind': 'value', 'label': 'until'},
                       {'name': 'max', 'kind': 'value?', 'label': 'at most (20)'}],
            'default': {'type': 'repeat',
                        'steps': [],
                        'until': {'type': 'condition', 'op': '>=', 'left': 0, 'right': 0},
                        'max': 20}},
 'activate': {'label': 'Acts next',
              'group': 'flow',
              'use': 'step',
              'help': 'Someone takes their turn right after this one (an order given). With an order, they do '
                      'exactly that.',
              'params': [{'name': 'target', 'kind': 'who', 'label': 'who', 'default': 'actor'},
                         {'name': 'order', 'kind': 'value?', 'label': 'the order (a parameter)'}],
              'default': {'type': 'activate', 'target': 'target'},
              'sentence': [{'when': {'order': '*'}, 'text': '{target} acts next, and does as ordered'},
                           {'text': '{target} acts next'}]},
 'stop': {'label': 'Stop here',
          'group': 'flow',
          'use': 'step',
          'help': 'The action ends here; what it did so far counts. For when nobody is left to go on. Also works '
                  'inside a formula.',
          'params': [{'name': 'label', 'kind': 'text', 'label': 'outcome (optional)'}],
          'default': {'type': 'stop'},
          'sentence': 'the action **stops here**[: {label}]'},
 'skip': {'label': "Don't offer it",
          'group': 'flow',
          'use': 'step',
          'help': "In a goal's steps: this candidate isn't offered. Anywhere else it does nothing.",
          'params': [],
          'default': {'type': 'skip'},
          'sentence': "don't offer it"},
 'ask_character': {'label': 'Ask a character',
                   'group': 'flow',
                   'use': 'value',
                   'help': 'Someone chooses during the action: you, when you play the turn; their model, when the AI '
                           'does. The answer is the text of the choice. Change the list of choices in the quick-edit '
                           'card or Raw JSON.',
                   'params': [{'name': 'who', 'kind': 'text', 'label': 'who (actor)'},
                              {'name': 'for', 'kind': 'text', 'label': 'about the move of (same)'},
                              {'name': 'text', 'kind': 'text', 'label': 'question'},
                              {'name': 'prompt', 'kind': 'text', 'label': 'with the prompt (optional)'}],
                   'default': {'type': 'ask_character',
                               'who': 'actor',
                               'text': 'Press on?',
                               'choices': ['Yes', 'No']}},
 'outcome': {'label': 'Result',
             'group': 'telling',
             'use': 'step',
             'menu': 'Set the result',
             'help': 'The result written on the roll card (Success, Hit…).',
             'params': [{'name': 'label', 'kind': 'text', 'label': 'result', 'show': 'quote'},
                        {'name': 'text', 'kind': 'text', 'label': 'extra line (optional)', 'show': 'quote'}],
             'default': {'type': 'outcome', 'label': 'Success'},
             'sentence': 'The result is {label}[, with the line {text}]'},
 'log': {'label': 'Add a line',
         'group': 'telling',
         'use': 'step',
         'menu': 'Add a line to the roll card',
         'help': 'An extra line under the roll card.',
         'params': [{'name': 'text', 'kind': 'text', 'label': 'text', 'show': 'quote'}],
         'default': {'type': 'log', 'text': ''},
         'sentence': 'Add the line {text} to the roll card'},
 'tell': {'label': 'Tell them',
          'group': 'telling',
          'use': 'step',
          'help': 'What happened, in plain words, for one character. With the option "Dice before words" they read '
                  "it, then tell it their own way. It isn't written in the roll line.",
          'params': [{'name': 'who', 'kind': 'value?', 'label': 'who (actor)', 'show': 'who', 'default': 'actor'},
                     {'name': 'text', 'kind': 'text', 'label': 'what they learn', 'required': True}],
          'default': {'type': 'tell', 'text': 'You …'},
          'sentence': 'tell {who}: {text}'},
 'say': {'label': 'Say',
         'group': 'telling',
         'use': 'step',
         'help': "A line for the prompt block being built (a goal's option, a warning, Around you). Placeholders "
                 'work.',
         'params': [{'name': 'text', 'kind': 'text', 'label': 'the line', 'required': True}],
         'default': {'type': 'say', 'text': '…'},
         'sentence': 'say "{text}"'},
 'say_warnings': {'label': 'Say the warnings',
                  'group': 'telling',
                  'use': 'step',
                  'help': 'Says the battle-map warnings (see "warnings") that standing here would bring, compared '
                          'with where they stand now.',
                  'params': [],
                  'default': {'type': 'say_warnings'},
                  'sentence': 'say the warnings that apply here'},
 'story': {'label': 'Story line',
           'group': 'telling',
           'use': 'step',
           'help': 'A line of what happened, in plain words, for the characters\' story. With "Story only" this is '
                   'all they read of the dice.',
           'params': [{'name': 'text', 'kind': 'text', 'label': 'what happened', 'required': True, 'show': 'quote'}],
           'default': {'type': 'story', 'text': '{actor} …'},
           'sentence': 'Story: {text}'},
 'modify': {'label': 'Change a stat',
            'group': 'sheets',
            'use': 'step',
            'help': 'Changes a value on a sheet. Applied automatically; Undo reverts it.',
            'params': [{'name': 'target', 'kind': 'who', 'label': 'on', 'default': 'actor'},
                       {'name': 'path', 'kind': 'relpath', 'label': 'stat'},
                       {'name': 'op',
                        'kind': 'choice',
                        'label': 'how',
                        'choices': [['add', 'add'], ['sub', 'subtract'], ['set', 'set to']],
                        'show': 'verb',
                        'default': 'add'},
                       {'name': 'value', 'kind': 'value', 'label': 'amount'},
                       {'name': 'min', 'kind': 'value?', 'label': 'never below'},
                       {'name': 'max', 'kind': 'value?', 'label': 'never above'}],
            'default': {'type': 'modify', 'target': 'actor', 'path': '', 'op': 'sub', 'value': 1, 'min': 0},
            'sentence': [{'when': {'op': 'set'},
                          'text': "{op:Set} {target}'s {path} to {value}[, never below {min}][, never above {max}]"},
                         {'when': {'op': 'add'},
                          'text': "{op:Add} {value} to {target}'s {path}[, never below {min}][, never above {max}]"},
                         {'text': "{op:Take} {value} from {target}'s {path}[, never below {min}][, never above "
                                  '{max}]'}]},
 'add_condition': {'label': 'Add a condition',
                   'group': 'sheets',
                   'use': 'step',
                   'menu': 'Give someone a condition',
                   'help': 'Puts a condition on someone.',
                   'params': [{'name': 'target', 'kind': 'who', 'label': 'on', 'default': 'actor'},
                              {'name': 'condition', 'kind': 'cond', 'label': 'condition', 'required': True}],
                   'default': {'type': 'add_condition', 'target': 'target', 'condition': '@first:conditions'},
                   'sentence': 'Give {target} the condition {condition}'},
 'remove_condition': {'label': 'Remove a condition',
                      'group': 'sheets',
                      'use': 'step',
                      'help': 'Takes a condition off someone.',
                      'params': [{'name': 'target', 'kind': 'who', 'label': 'on', 'default': 'actor'},
                                 {'name': 'condition', 'kind': 'cond', 'label': 'condition', 'required': True}],
                      'default': {'type': 'remove_condition', 'target': 'target', 'condition': '@first:conditions'},
                      'sentence': 'Remove the condition {condition} from {target}'},
 'wear': {'label': 'Wear an item',
          'group': 'sheets',
          'use': 'step',
          'menu': 'Wear down an item',
          'help': "Lowers the durability of the item in a slot. Its state (dented…) follows; at 0 it's broken.",
          'params': [{'name': 'target', 'kind': 'who', 'label': 'item of', 'default': 'actor'},
                     {'name': 'slot', 'kind': 'slot', 'label': 'slot'},
                     {'name': 'amount', 'kind': 'value', 'label': 'by'}],
          'default': {'type': 'wear', 'target': 'target', 'slot': '@first:slots|armor', 'amount': 1},
          'sentence': "Wear down {target}'s {slot} by {amount}"},
 'disarm': {'label': 'Disarm',
            'group': 'sheets',
            'use': 'step',
            'menu': 'Disarm someone',
            'help': "Takes the item out of someone's slot.",
            'params': [{'name': 'target', 'kind': 'who', 'label': 'disarm', 'default': 'actor'},
                       {'name': 'slot', 'kind': 'slot', 'label': 'slot'},
                       {'name': 'to',
                        'kind': 'choice',
                        'label': 'the item',
                        'choices': [['ground', 'falls on the ground'],
                                    ['actor', 'goes to the character acting'],
                                    ['bag', 'goes back in their bag']],
                        'default': 'ground'}],
            'default': {'type': 'disarm', 'target': 'target', 'slot': 'weapon', 'to': 'ground'},
            'sentence': "Disarm {target}'s {slot}: the item {to}"},
 'equip': {'label': 'Ready an item',
           'group': 'sheets',
           'use': 'step',
           'help': 'Someone readies one of their own items (by name or catalog id). Whatever was in that slot goes '
                   'back in the bag.',
           'params': [{'name': 'target', 'kind': 'who', 'label': 'who', 'default': 'actor'},
                      {'name': 'item', 'kind': 'value', 'label': 'item'}],
           'default': {'type': 'equip', 'target': 'actor', 'item': {'type': 'param', 'name': '@first:params'}},
           'sentence': '{target} readies {item}'},
 'leave_table': {'label': 'Take off the table',
                 'group': 'sheets',
                 'use': 'step',
                 'menu': 'Take someone off the table',
                 'help': 'Someone leaves the scene (a mob flees): their sheet goes off the table once the action is '
                         'done. Undo brings them back.',
                 'params': [{'name': 'target', 'kind': 'who', 'label': 'who', 'default': 'actor'}],
                 'default': {'type': 'leave_table', 'target': 'target'},
                 'sentence': '{target} leaves the scene ((off the table))'},
 'pick_up': {'label': 'Pick up',
             'group': 'sheets',
             'use': 'step',
             'menu': 'Pick up an item',
             'help': 'Someone takes an item lying on the ground.',
             'params': [{'name': 'target', 'kind': 'who', 'label': 'who', 'default': 'actor'},
                        {'name': 'item', 'kind': 'value', 'label': 'item'},
                        {'name': 'equip',
                         'kind': 'choice',
                         'label': 'then',
                         'choices': [['true', 'ready it'], ['false', 'put it in the bag']],
                         'default': 'true'}],
             'default': {'type': 'pick_up',
                         'target': 'actor',
                         'item': {'type': 'param', 'name': '@first:params'},
                         'equip': True},
             'sentence': '{target} picks up {item} and {equip}'},
 'walk': {'label': 'Move on the battle map',
          'group': 'moves',
          'use': 'step',
          'help': 'Someone walks up to this many squares. Afterwards: moved, contact, crossed (terrain with the '
                  'trait) can be read.',
          'params': [{'name': 'who', 'kind': 'text', 'label': 'who (actor)', 'show': 'who', 'default': 'actor'},
                     {'name': 'how', 'kind': 'value?', 'label': 'where to'},
                     {'name': 'charge', 'kind': 'text', 'label': 'or charge', 'show': 'who'},
                     {'name': 'distance', 'kind': 'value', 'label': 'up to'},
                     {'name': 'trait', 'kind': 'text', 'label': 'count terrain with (dangerous)'}],
          'default': {'type': 'walk', 'how': 'toward {target}', 'distance': 6},
          'sentence': [{'when': {'charge': '*'}, 'text': '{who} charges {charge}, up to {distance} squares'},
                       {'text': '{who} moves {how}, up to {distance} squares'}]},
 'flee': {'label': 'Run away on the battle map',
          'group': 'moves',
          'use': 'step',
          'help': 'Someone runs straight away from another, through anyone. Afterwards: moved, crossed, '
                  'crossed_groups, edge can be read.',
          'params': [{'name': 'who', 'kind': 'text', 'label': 'who (actor)', 'show': 'who', 'default': 'actor'},
                     {'name': 'from', 'kind': 'text', 'label': 'from (target)', 'show': 'who', 'default': 'target'},
                     {'name': 'distance', 'kind': 'value', 'label': 'at least'},
                     {'name': 'trait', 'kind': 'text', 'label': 'count terrain with (dangerous)'}],
          'default': {'type': 'flee', 'who': 'target', 'from': 'actor', 'distance': 6},
          'sentence': '{who} runs {distance} squares away from {from}'},
 'plan_move': {'label': 'Move with a purpose',
               'group': 'moves',
               'use': 'both',
               'menu': 'Move with a purpose (or plan it)',
               'help': 'The best move toward a reason, like a goal: reach it, aim at it, take cover from it, get '
                       'inside it, get away, or stay. Sets {moved}, {met} (yes when the reason is fulfilled), '
                       '{through} (" through South bog") and {there}. Looking ahead (a goal\'s option line, or "only '
                       'plan it") nobody moves, and "from there" measures from where they would end. Also sets '
                       '{how}, {need} and {need_text} (squares to get there: "6 squares"), {moved_text}, '
                       '{crossed_bad} and {bad_trait}. In a goal, "avoid" defaults to the option being offered '
                       '"going round".',
               'params': [{'name': 'who',
                           'kind': 'value?',
                           'label': 'who (actor)',
                           'show': 'who',
                           'default': 'actor'},
                          {'name': 'how',
                           'kind': 'choice',
                           'label': 'to',
                           'choices': [['reach', 'reach'],
                                       ['aim', 'aim at'],
                                       ['cover', 'take cover from'],
                                       ['inside', 'get inside'],
                                       ['away', 'get away from'],
                                       ['stay', 'stay by']],
                           'default': 'reach'},
                          {'name': 'to', 'kind': 'value', 'label': 'what', 'show': 'who', 'required': True},
                          {'name': 'distance', 'kind': 'value', 'label': 'up to', 'required': True},
                          {'name': 'within', 'kind': 'value?', 'label': 'close enough at (1)'},
                          {'name': 'avoid', 'kind': 'value?', 'label': 'never through bad ground (yes)'},
                          {'name': 'whole', 'kind': 'value?', 'label': 'aim: every body in range when it can (yes)'},
                          {'name': 'preview', 'kind': 'value?', 'label': 'only plan it (yes)'}],
               'default': {'type': 'plan_move', 'how': 'reach', 'to': 'target', 'distance': 6},
               'sentence': 'move {who} up to {distance} squares to {how} {to}[ ((close enough at {within}))][ ((only '
                           'planned: {preview}))]',
               'phrase': 'the squares {who} moves to {how} {to}'},
 'there': {'label': 'From where the move ends',
           'group': 'moves',
           'use': 'both',
           'container': True,
           'help': 'The steps inside see the battle map as if the last planned move ("Move with a purpose") had been '
                   'made: distances, sight, objectives.',
           'params': [{'name': 'steps', 'kind': 'stmts', 'label': 'steps'}],
           'default': {'type': 'there', 'steps': []},
           'sentence': 'standing where the move ends:'},
 'board': {'label': 'Ask the battle map',
           'group': 'battle map',
           'use': 'value',
           'help': 'Distance, sight, the closest foe, terrain, objectives held, who is still standing. Without a '
                   'battle map: the default, or a harmless answer.',
           'params': [{'name': 'ask',
                       'kind': 'choice',
                       'choices': [['distance', 'the distance'],
                                   ['sees', 'can they see (yes/no)'],
                                   ['closest', 'is it the closest foe in sight (yes/no)'],
                                   ['inside', 'share of its bodies inside terrain'],
                                   ['behind', 'share of its bodies behind terrain'],
                                   ['owned', 'objectives its side holds'],
                                   ['standing', 'how many of its side are standing'],
                                   ['reachable', 'objects it can get to (text)'],
                                   ['new_targets', 'foes it could aim at after moving (text)'],
                                   ['targets', 'foes in sight and within the distance (text)'],
                                   ['threats', 'foes whose closest target it is (text)'],
                                   ['objectives', 'objectives it would take or contest (text)'],
                                   ['held', 'who holds that object (ours / theirs / nobody)'],
                                   ['contested', 'are foes of theirs on that object (yes/no)'],
                                   ['direction', 'the compass direction (text)'],
                                   ['closest_foe', 'the closest foe (name)']],
                       'default': 'distance'},
                      {'name': 'from', 'kind': 'text', 'label': 'from (actor; "there": after the planned move)'},
                      {'name': 'to', 'kind': 'text', 'label': 'to (target)'},
                      {'name': 'trait', 'kind': 'text', 'label': 'trait'},
                      {'name': 'kind', 'kind': 'text', 'label': 'reachable: objects of kind, foes, friends'},
                      {'name': 'beyond', 'kind': 'value?', 'label': 'reachable: further than'},
                      {'name': 'most', 'kind': 'value?', 'label': 'reachable: at most, of each kind'},
                      {'name': 'charge', 'kind': 'text', 'label': 'objectives: after charging (target)'},
                      {'name': 'gone', 'kind': 'text', 'label': 'objectives: as if gone (target)'},
                      {'name': 'contested',
                       'kind': 'value?',
                       'label': 'objectives, reachable: those contested (yes / no)'},
                      {'name': 'held', 'kind': 'value?', 'label': 'reachable: their own objects too (yes)'},
                      {'name': 'distance', 'kind': 'value?', 'label': 'moving up to'},
                      {'name': 'within', 'kind': 'value?', 'label': 'no further than'},
                      {'name': 'default', 'kind': 'value?', 'label': 'without a map'},
                      {'name': 'seen', 'kind': 'value?', 'label': 'closest foe: in sight only (yes)'},
                      {'name': 'prefer', 'kind': 'text', 'label': 'closest foe: this one when it is as close'},
                      {'name': 'any',
                       'kind': 'value?',
                       'label': 'closest foe: or when it can be picked (in sight, within range)'},
                      {'name': 'range', 'kind': 'value?', 'label': 'closest foe: the range for picking'}],
           'default': {'type': 'board', 'ask': 'distance'}},
 'could_use': {'label': 'Actions they could use',
               'group': 'battle map',
               'use': 'value',
               'noun': 'the actions they could use on someone',
               'help': 'The names of the actions that fit (a condition read with each action: "tagged" works) that '
                       'they could use on someone right now, joined with commas. Nothing: empty.',
               'params': [{'name': 'who',
                           'kind': 'value?',
                           'label': 'who (actor)',
                           'show': 'who',
                           'default': 'actor'},
                          {'name': 'on', 'kind': 'value', 'label': 'on', 'show': 'who', 'required': True},
                          {'name': 'actions', 'kind': 'value?', 'label': 'actions that fit (all)'}],
               'default': {'type': 'could_use', 'on': 'target'},
               'phrase': 'the actions {who} could use on {on}[ that fit {actions}]'},
 'threat_reach': {'label': 'How far they can go for someone',
                  'group': 'battle map',
                  'use': 'value',
                  'noun': 'how far a foe can go for someone',
                  'help': 'The longest range of their actions that fit (a condition read with each action: "tagged" '
                          'works; left out: all) and that they could use on that one (its requirements and who it is '
                          'aimed at). An action with no range: 9999. None: 0.',
                  'params': [{'name': 'who',
                              'kind': 'value?',
                              'label': 'who (target)',
                              'show': 'who',
                              'default': 'target'},
                             {'name': 'on',
                              'kind': 'value?',
                              'label': 'on (actor)',
                              'show': 'who',
                              'default': 'actor'},
                             {'name': 'actions', 'kind': 'value?', 'label': 'with the actions that fit (all)'}],
                  'default': {'type': 'threat_reach', 'who': 'target', 'on': 'actor'},
                  'phrase': 'how far {who} can go for {on}[ with actions that fit {actions}]'},
 'retarget': {'label': 'Aim at the closest foe',
              'group': 'battle map',
              'use': 'value',
              'help': 'The target becomes the closest foe in sight (empty when there is none).',
              'params': [{'name': 'prefer', 'kind': 'value?', 'label': 'if several are equally close'},
                         {'name': 'any', 'kind': 'value?', 'label': 'may pick it even if not the closest'},
                         {'name': 'range', 'kind': 'value?', 'label': '…within'}],
              'default': {'type': 'retarget'},
              'phrase': 'the closest foe in sight, as the new target'},
 'has': {'label': 'Has condition / trait / item',
         'group': 'conditions',
         'use': 'value',
         'noun': 'whether someone has something',
         'help': 'Yes or no: does someone have it right now? "Something equipped in" checks a slot (a broken item '
                 "doesn't count). For characters without a sheet, you're asked.",
         'params': [{'name': 'target', 'kind': 'who', 'label': 'does', 'default': 'actor'},
                    {'name': 'kind',
                     'kind': 'choice',
                     'label': 'have',
                     'choices': [['condition', 'the condition'],
                                 ['trait', 'the trait'],
                                 ['item', 'the item (name or id)'],
                                 ['wears', 'the item equipped (name or id)'],
                                 ['equipped', 'something equipped in']],
                     'show': 'value',
                     'default': 'condition'},
                    {'name': 'name', 'kind': 'hasname', 'label': 'named'}],
         'default': {'type': 'has', 'target': 'target', 'kind': 'condition', 'name': '@first:conditions'},
         'phrase': [{'when': {'kind': 'wears'}, 'text': '{target} has {name} equipped'},
                    {'when': {'kind': 'equipped'}, 'text': '{target} has something working in {name}'},
                    {'text': '{target} has the {kind} {name}'}]},
 'condition': {'label': 'Compare',
               'group': 'conditions',
               'use': 'value',
               'noun': 'a comparison',
               'help': 'True or false, for If.',
               'params': [{'name': 'left', 'kind': 'value', 'required': True},
                          {'name': 'op',
                           'kind': 'choice',
                           'choices': [['>=', '≥'],
                                       ['>', '>'],
                                       ['<=', '≤'],
                                       ['<', '<'],
                                       ['==', 'equals'],
                                       ['!=', 'is not'],
                                       ['contains', 'contains (a list, or a text)']],
                           'default': '>=',
                           'also': ['gte', 'gt', 'lte', 'lt', 'eq', 'neq']},
                          {'name': 'right', 'kind': 'value', 'required': True}],
               'default': {'type': 'condition', 'op': '>=', 'left': 0, 'right': 10}},
 'logic': {'label': 'And / Or / Not',
           'group': 'conditions',
           'use': 'value',
           'noun': 'and / or / not',
           'help': 'Combines comparisons.',
           'params': [{'name': 'op',
                       'kind': 'choice',
                       'choices': [['and', 'all are true'], ['or', 'any is true'], ['not', 'not']],
                       'default': 'and'},
                      {'name': 'args', 'kind': 'values'}],
           'default': {'type': 'logic',
                       'op': 'and',
                       'args': [{'type': 'condition', 'op': '>=', 'left': 0, 'right': 0}]}},
 'can': {'label': 'Could do',
         'group': 'conditions',
         'use': 'value',
         'help': 'Who someone could use an action on right now, as text ("Durg (3 squares north)"); "yes" for an '
                 'action without a target; empty when it isn\'t possible. With "on": only about that one (empty: '
                 "they can't). For prompts and conditions.",
         'params': [{'name': 'who', 'kind': 'text', 'label': 'who (actor)', 'show': 'who', 'default': 'actor'},
                    {'name': 'action', 'kind': 'action', 'label': 'action id', 'required': True},
                    {'name': 'on', 'kind': 'text', 'label': 'on whom (anyone)'}],
         'default': {'type': 'can'},
         'phrase': 'who {who} could use {action} on'},
 'tagged': {'label': 'Action is tagged',
            'group': 'conditions',
            'use': 'value',
            'noun': 'whether the action has a tag',
            'help': 'Yes or no: does the action being worked out have this tag?',
            'params': [{'name': 'tag', 'kind': 'tag', 'label': 'tag', 'required': True}],
            'default': {'type': 'tagged', 'tag': 'move'},
            'phrase': 'the action is tagged {tag}'},
 'target_is': {'label': 'The target is…',
               'group': 'conditions',
               'use': 'value',
               'noun': 'who the action is aimed at',
               'help': 'Yes or no: is the target a foe, a friend (themselves too), the nearest foe in sight, or one '
                       'of a group? In Only available when, it picks who is offered as a target; with '
                       'target.distance <= … it sets the range.',
               'params': [{'name': 'what',
                           'kind': 'choice',
                           'label': 'the target is',
                           'choices': [['foes', 'a foe'],
                                       ['friends', 'a friend (or themselves)'],
                                       ['nearest', 'the nearest foe in sight']],
                           'default': 'foes'}],
               'default': {'type': 'target_is', 'what': 'foes'},
               'phrase': 'the target is {what}'},
 'dice_roll': {'label': 'Roll dice',
               'group': 'values',
               'use': 'both',
               'menu': 'Just roll dice',
               'noun': 'a dice roll',
               'help': 'Rolls dice. Shown on the roll card.',
               'params': [{'name': '$dice', 'kind': 'dice'},
                          {'name': 'label', 'kind': 'text', 'label': 'label on the card'}],
               'default': {'type': 'dice_roll', 'formula': '1d20', 'label': 'roll'}},
 'param': {'label': 'Parameter',
           'group': 'values',
           'use': 'value',
           'noun': "one of the action's parameters",
           'help': 'A value of this action, picked by the player or asked to you.',
           'params': [{'name': 'name', 'kind': 'param', 'required': True}],
           'default': {'type': 'param', 'name': '@first:params'},
           'phrase': 'the {name}'},
 'get': {'label': 'Stat',
         'group': 'values',
         'use': 'value',
         'noun': 'a stat on a sheet',
         'help': "A value from a character sheet. If the target has no sheet, you're asked.",
         'params': [{'name': 'path', 'kind': 'path', 'required': True},
                    {'name': 'default', 'kind': 'value?', 'label': 'if missing'}],
         'default': {'type': 'get', 'path': 'actor.'}},
 'var': {'label': 'Remembered value',
         'group': 'values',
         'use': 'value',
         'noun': 'a remembered value',
         'help': "A value kept with Remember, or one of a formula's inputs.",
         'params': [{'name': 'name', 'kind': 'var', 'required': True, 'show': 'spaces'}],
         'default': {'type': 'var', 'name': 'roll'},
         'phrase': '{name}'},
 'modifier_total': {'label': 'Total modifiers',
                    'group': 'values',
                    'use': 'value',
                    'noun': 'the total of a modifier',
                    'help': "Adds up a named modifier from someone's conditions and traits (e.g. damage_reduction). "
                            '0 if none.',
                    'params': [{'name': 'target', 'kind': 'who', 'label': 'of', 'default': 'actor'},
                               {'name': 'key', 'kind': 'modkey', 'label': 'named'}],
                    'default': {'type': 'modifier_total', 'target': 'target', 'key': 'damage_reduction'},
                    'phrase': 'all {key} modifiers of {target}'},
 'item_stat': {'label': 'Item stat',
               'group': 'values',
               'use': 'value',
               'noun': 'a stat of an equipped item',
               'help': 'A stat of the item someone has equipped in a slot, as it is now: numbers shrink as it wears '
                       'down, and a broken item gives nothing. Special stats: condition (durability %), durability, '
                       'state, name.',
               'params': [{'name': 'target', 'kind': 'who', 'label': 'of', 'default': 'actor'},
                          {'name': 'slot', 'kind': 'slot', 'label': 'slot'},
                          {'name': 'stat', 'kind': 'itemstat', 'label': 'stat'},
                          {'name': 'default', 'kind': 'value?', 'label': 'if nothing there'}],
               'default': {'type': 'item_stat',
                           'target': 'actor',
                           'slot': '@first:slots|weapon',
                           'stat': 'condition',
                           'default': 0},
               'phrase': "the {stat} of {target}'s {slot}[ ((or {default} if none))]"},
 'formula': {'label': 'Use a formula',
             'group': 'values',
             'use': 'both',
             'noun': 'a formula',
             'help': "Runs one of the ruleset's formulas (defined once under Formulas).",
             'params': [{'name': 'name', 'kind': 'formulaname', 'label': 'formula'},
                        {'name': 'args', 'kind': 'formulaargs'}],
             'default': {'type': 'formula', 'name': '@first:formulas', 'args': {}}},
 'with_target': {'label': 'With someone else as the target',
                 'group': 'values',
                 'use': 'value',
                 'noun': 'a value with someone else as the target',
                 'help': 'Works out a value (often a formula) as if that character were the target.',
                 'params': [{'name': 'target',
                             'kind': 'value',
                             'label': 'the target',
                             'show': 'who',
                             'required': True},
                            {'name': 'value', 'kind': 'value', 'label': 'the value', 'required': True}],
                 'default': {'type': 'with_target', 'target': 'target', 'value': 0},
                 'phrase': '{value} with {target} as the target'},
 'math': {'label': 'Calculate',
          'group': 'values',
          'use': 'value',
          'noun': 'a calculation',
          'help': 'Arithmetic on numbers.',
          'params': [{'name': 'op',
                      'kind': 'choice',
                      'choices': [['add', 'add'],
                                  ['sub', 'subtract'],
                                  ['mul', 'multiply'],
                                  ['div', 'divide'],
                                  ['floor_div', 'divide, round down'],
                                  ['min', 'smallest of'],
                                  ['max', 'largest of'],
                                  ['mod', 'remainder'],
                                  ['abs', 'absolute value']],
                      'default': 'add'},
                     {'name': 'args', 'kind': 'values'}],
          'default': {'type': 'math', 'op': 'add', 'args': [0, 0]}},
 'table': {'label': 'Look up in a table',
           'group': 'values',
           'use': 'value',
           'noun': 'a row from a table',
           'help': 'Reads a row of one of your tables.',
           'params': [{'name': 'table', 'kind': 'table', 'label': 'table'},
                      {'name': 'key', 'kind': 'value', 'label': 'row'},
                      {'name': 'column', 'kind': 'text', 'label': 'column (optional)'}],
           'default': {'type': 'table', 'table': '@first:tables', 'key': '', 'column': ''},
           'phrase': '[{column} from ]the {table} table, row {key}'},
 'dice_pool': {'label': 'Roll a dice pool',
               'group': 'values',
               'use': 'both',
               'help': 'Rolls several dice and counts the successes: each die showing the number needed or more. A 1 '
                       'always fails. "Beyond": when more than the highest face is needed (7+ on a d6), a die on its '
                       'highest face is rolled again and needs this.',
               'params': [{'name': 'count', 'kind': 'value', 'label': 'how many dice'},
                          {'name': 'sides', 'kind': 'value?', 'label': 'sides (6)'},
                          {'name': 'at_least', 'kind': 'value', 'label': 'each needs'},
                          {'name': 'beyond', 'kind': 'value?', 'label': 'beyond the highest face'},
                          {'name': 'ones', 'kind': 'text', 'label': 'remember the 1s as'},
                          {'name': 'label', 'kind': 'text', 'label': 'label on the card'}],
               'default': {'type': 'dice_pool', 'count': 1, 'at_least': 4, 'label': 'hits'}},
 'text': {'label': 'Text',
          'group': 'values',
          'use': 'value',
          'noun': 'text with blanks',
          'help': 'Text with {placeholders}.',
          'params': [{'name': 'template', 'kind': 'text'}],
          'default': {'type': 'text', 'template': ''},
          'phrase': '“{template}”'},
 'list': {'label': 'List',
          'group': 'values',
          'use': 'value',
          'noun': 'a list of characters or map objects',
          'help': 'Characters in play, and with "of: map objects" or "everything" the battle map\'s objects too, '
                  'each written with the text and joined (or given as a list of names). Each one exposes {name}, '
                  '{description}, {group}, {relation}, {kind}, {traits}, {note}, {owner} (ours / theirs), and on a '
                  'battle map {distance}, {direction}, {where} (6 squares south) and {nearest_foe} (yes / no). Map '
                  'objects also expose, by the capture rule, {would_take} (yes: standing here takes it), {contested} '
                  '(foes are on it) and {contested_by} (the foes who stop you from taking it), and {hides_you} (it '
                  'stands between you and the closest foe). The text can also be a calculation, worked out for each '
                  'one. Characters on the map also expose {sees_you} (they can see the one asking) and '
                  '{you_are_closest} (no foe of theirs that they see is closer than the one asking: they would go '
                  'for them).',
          'params': [{'name': 'of',
                      'kind': 'choice',
                      'label': 'of',
                      'choices': [['any', 'everyone'],
                                  ['friends', 'their friends'],
                                  ['foes', 'their foes'],
                                  ['objects', 'map objects'],
                                  ['everything', 'characters and map objects']],
                      'default': 'any',
                      'list_ok': True},
                     {'name': 'kind', 'kind': 'text', 'label': 'map objects of kind'},
                     {'name': 'trait', 'kind': 'text', 'label': 'map objects with the trait'},
                     {'name': 'seen', 'kind': 'value?', 'label': 'only those in sight (yes)'},
                     {'name': 'if', 'kind': 'value?', 'label': 'only those who fit'},
                     {'name': 'from',
                      'kind': 'text',
                      'label': 'measured from (actor; "there": after the planned move)'},
                     {'name': 'sort',
                      'kind': 'choice',
                      'label': 'in the order',
                      'choices': [['order', 'of the scene'],
                                  ['distance', 'nearest first'],
                                  ['map', 'of the battle map']],
                      'default': 'order'},
                     {'name': 'max', 'kind': 'value?', 'label': 'at most'},
                     {'name': 'text', 'kind': 'text', 'label': 'each written as'},
                     {'name': 'sep', 'kind': 'text', 'label': 'joined with (, )'},
                     {'name': 'last_sep', 'kind': 'text', 'label': 'the last one joined with (" and ")'},
                     {'name': 'as',
                      'kind': 'choice',
                      'label': 'given as',
                      'choices': [['text', 'text'], ['names', 'a list of names']],
                      'default': 'text'},
                     {'name': 'others', 'kind': 'text', 'label': 'and the rest (optional)'}],
          'default': {'type': 'list', 'of': 'friends', 'text': '{name} ({description})'}},
 'constant': {'label': 'Fixed value',
              'group': 'values',
              'use': 'value',
              'hidden': True,
              'help': 'A fixed number or text (old files; a plain value does the same).',
              'params': [{'name': 'value', 'kind': 'lit?', 'label': 'value'}],
              'default': {'type': 'constant', 'value': 0},
              'phrase': '{value}'},
 'for_each': {'label': 'For each',
              'group': 'phase',
              'use': 'step',
              'phase_only': True,
              'help': "Only in a phase's events, at the top: does its steps once for each character in the scene "
                      '(each one the actor in turn), each one of a group, or each map place (the place the steps '
                      'read and change).',
              'params': [{'name': 'of',
                          'kind': 'choice',
                          'label': 'for each',
                          'default': 'characters',
                          'choices': [['characters', 'character in the scene'], ['places', 'map place']]},
                         {'name': 'group', 'kind': 'lit?', 'label': 'only of the group'},
                         {'name': 'if', 'kind': 'value?', 'label': 'only those who fit'},
                         {'name': 'steps', 'kind': 'stmts'}],
              'default': {'type': 'for_each', 'of': 'characters', 'steps': []},
              'sentence': 'for each [{group} ]{of}[ that fits {if}]'},
 'write': {'label': 'Write in the scene',
           'group': 'phase',
           'use': 'step',
           'phase_only': True,
           'help': 'A line of narration in the scene (in italics), as it happens. Placeholders work: {actor.name}, '
                   '{phase.round}.',
           'params': [{'name': 'text', 'kind': 'text', 'label': 'the line', 'required': True}],
           'default': {'type': 'write', 'text': '…'},
           'sentence': 'write "{text}"'},
 'checkpoint': {'label': 'New checkpoint',
                'group': 'phase',
                'use': 'step',
                'phase_only': True,
                'help': 'The part of the scene that ends here gets summarised, and the characters keep their '
                        'memories of it. At most one per undo step: a second one in the same step does nothing.',
                'params': [],
                'default': {'type': 'checkpoint'},
                'sentence': 'start a new checkpoint'},
 'set_rounds': {'label': 'Lasts … rounds',
                'group': 'phase',
                'use': 'step',
                'phase_only': True,
                'help': 'How many rounds the phase lasts: after that round it ends, and its next one starts. '
                        'Any value: a number, a formula, an if. Usually in “When the phase starts”. Read it as '
                        'phase.rounds and phase.last_round. Without one, the phase runs until you end it.',
                'params': [{'name': 'value', 'kind': 'value', 'label': 'rounds', 'required': True}],
                'default': {'type': 'set_rounds', 'value': 4},
                'sentence': 'this phase lasts {value} rounds'},
 'next_phase': {'label': 'Then start a phase',
                'group': 'phase',
                'use': 'step',
                'phase_only': True,
                'help': 'Which phase starts when this one ends, however it ends (its last round, a side has lost, '
                        'or you end it from the phase bar). Put it in “When the phase ends”; inside an If to choose. '
                        'The last one run counts; empty: no phase.',
                'params': [{'name': 'phase', 'kind': 'phase', 'label': 'the phase'}],
                'default': {'type': 'next_phase', 'phase': ''},
                'sentence': 'then start {phase}'},
 'declare_winner': {'label': 'Declare the winner',
                    'group': 'phase',
                    'use': 'step',
                    'phase_only': True,
                    'help': 'Works out the score of each side of the phase (the calculation reads that side: '
                            '@board(ask: "owned")), then writes who wins, or a draw. Also shown as the score so far.',
                    'params': [{'name': 'score', 'kind': 'value', 'label': "a side's score", 'required': True}],
                    'default': {'type': 'declare_winner', 'score': {'type': 'board', 'ask': 'owned'}},
                    'sentence': 'declare the winner, by {score}'},
 'end_if_lost': {'label': 'A side has lost',
                 'group': 'phase',
                 'use': 'step',
                 'phase_only': True,
                 'help': "Checks each side of the phase: when only one side is left that hasn't lost, it wins, and "
                         'the phase ends (its next one starts).',
                 'params': [{'name': 'lost', 'kind': 'value', 'label': 'a side has lost when', 'required': True},
                            {'name': 'checkpoint',
                             'kind': 'choice',
                             'label': 'the win opens a new checkpoint',
                             'default': 'true',
                             'choices': [['true', 'yes'], ['false', 'no']]}],
                 'default': {'type': 'end_if_lost',
                             'lost': {'type': 'condition',
                                      'op': '==',
                                      'left': {'type': 'board', 'ask': 'standing'},
                                      'right': 0}},
                 'sentence': 'a side has lost when {lost}: the other wins, the phase ends'},
 'spawn': {'label': 'Spawn',
           'group': 'phase',
           'use': 'step',
           'phase_only': True,
           'help': 'Brings new characters into the place: from a roll table, or copies of a sheet. {place.x} and '
                   '{world.x} work in the name.',
           'params': [{'name': 'what', 'kind': 'text', 'label': 'table or sheet', 'required': True},
                      {'name': 'count', 'kind': 'value', 'label': 'how many', 'default': 1}],
           'default': {'type': 'spawn', 'what': '', 'count': 1},
           'sentence': 'spawn {count} from {what}'},
 'use_action': {'label': 'Use an action',
                'group': 'phase',
                'use': 'step',
                'phase_only': True,
                'help': "Someone performs one of the ruleset's actions now (its requirements must hold). Against: "
                        'the first character of that group, or nobody.',
                'params': [{'name': 'action', 'kind': 'action', 'label': 'action', 'required': True},
                           {'name': 'against', 'kind': 'lit?', 'label': 'against someone of the group'}],
                'default': {'type': 'use_action', 'action': '@first:actions'},
                'sentence': 'the actor uses {action}[ against {against}]'},
 'reroll': {'label': 'Roll again',
            'group': 'flow',
            'use': 'step',
            'reaction_only': True,
            'help': 'In a reaction: that roll once more, and the new result counts (the roll line shows both). At a '
                    "roll's moment, the roll is the one just made; elsewhere, name it. Looking ahead (a goal's "
                    'option line), nothing is rolled.',
            'params': [{'name': 'roll', 'kind': 'lit?', 'label': 'the roll (empty: the one just made)'},
                       {'name': 'into', 'kind': 'var', 'label': 'and remember it as (optional)'}],
            'default': {'type': 'reroll'},
            'sentence': 'roll [{roll}|it] again[, remembered as {into}]'},
 'cancel': {'label': 'Cancel the action',
            'group': 'flow',
            'use': 'step',
            'reaction_only': True,
            'help': 'In a reaction: the action stops here and its outcome says who cancelled it (a spell blocked, a '
                    'shot parried). What it already did stays.',
            'params': [{'name': 'label', 'kind': 'text', 'label': 'outcome (empty: “Cancelled by …”)'}],
            'default': {'type': 'cancel'},
            'sentence': 'cancel the action[ (“{label}”)]'}}

# Modifiers: what a condition, trait or item changes while someone has it. Each card holds one
# list of them, "modifiers": [{"type": "stat", "stat": "panic", "value": 1}, ...]. Same fields as
# the steps above, plus "for": the cards that may use it.
MODIFIERS = {
    "stat": {
        "label": "Change a stat", "for": ["conditions", "traits", "items"],
        "help": "Adds to a number stat wherever it's read, or to a value an action works out (total_damage). "
                "The roll line says so. Only when: it counts only while that is true (self = whoever has it).",
        "params": [{"name": "stat", "kind": "modkey", "label": "stat or value", "required": True},
                   {"name": "value", "kind": "value", "label": "by", "required": True},
                   {"name": "percent", "kind": "choice", "label": "as", "choices": [["false", "an amount"], ["true", "a percentage"]], "default": "false"},
                   {"name": "if", "kind": "value?", "label": "only when"}],
        "default": {"type": "stat", "stat": "@first:numbers", "value": 1},
        "sentence": "[If {if}: ]{stat} {value}[ ((percent: {percent}))]",
    },
    "describe": {
        "label": "Add to the description", "for": ["conditions", "traits", "items", "stats"],
        "help": "A sentence added to what they read about themselves. {actor.name} and stats in braces work. "
                "\"its own line\" goes in the prompt as a line of its own, ordered with the prompt's text on the Prompts page.",
        "params": [{"name": "text", "kind": "text", "label": "text", "required": True},
                   {"name": "prompt", "kind": "promptpick", "label": "in the prompt", "default": "*"},
                   {"name": "where", "kind": "choice", "label": "where", "default": "description",
                    "choices": [["description", "with their description"], ["stats", "with their stats"],
                                ["line", "its own line"]]},
                   {"name": "if", "kind": "value?", "label": "only when"}],
        "default": {"type": "describe", "text": "You …"},
    },
    "replace_description": {
        "label": "Replace the description", "for": ["conditions", "traits"],
        "help": "What they read about themselves instead of their description (a disguise, a transformation). The first one on the sheet wins.",
        "params": [{"name": "text", "kind": "text", "label": "text", "required": True},
                   {"name": "prompt", "kind": "promptpick", "label": "in the prompt", "default": "*"},
                   {"name": "if", "kind": "value?", "label": "only when"}],
        "default": {"type": "replace_description", "text": "You …"},
    },
    "around": {
        "label": "Add to its line in Around you", "for": ["map traits"],
        "help": "Words added to the line of every map object with this trait (or of this kind) in Around you, "
                "for whoever reads it (actor). The object's {name}, {distance}, {would_take}, {contested} work, "
                "and the line's formula shows them as {card_notes}.",
        "params": [{"name": "text", "kind": "text", "label": "text", "required": True},
                   {"name": "if", "kind": "value?", "label": "only when"}],
        "default": {"type": "around", "text": "you could take it"},
    },
    "use_prompt": {
        "label": "Use another prompt", "for": ["conditions", "traits", "items", "stats"],
        "help": "Their turns are built with this prompt instead of the usual one (or the phase's): turned into a sheep, "
                "they get the sheep prompt. Cards can still add lines to it. The first card that says so wins.",
        "params": [{"name": "prompt", "kind": "prompt", "label": "prompt", "required": True},
                   {"name": "if", "kind": "value?", "label": "only when"}],
        "default": {"type": "use_prompt", "prompt": ""},
    },
    "reads": {
        "label": "How a stat reads", "for": ["conditions", "traits"],
        "help": "How a stat reads in their prompt while they have it: in words (bands), as a calculation, or not at all. The first card to say so wins, before the stat's own setting.",
        "params": [{"name": "stat", "kind": "field", "label": "stat", "required": True},
                   {"name": "as", "kind": "how", "label": "reads"}],
        "default": {"type": "reads", "stat": "@first:fields", "as": [{"text": "…"}]},
    },
    "hide": {
        "label": "Hide a stat", "for": ["conditions", "traits"],
        "help": "That stat isn't in their prompt while they have it (your views still show it).",
        "params": [{"name": "stat", "kind": "field", "label": "stat", "required": True}],
        "default": {"type": "hide", "stat": "@first:fields"},
    },
    "shown": {
        "label": "How it is shown", "for": ["conditions", "traits"],
        "help": "How this condition or trait itself appears: in the bearer's prompt (by its name, its description, your own text, or not at all), on the character card, and in the roll lines. It works the same either way.",
        "params": [{"name": "prompt", "kind": "choice", "label": "in their prompt", "default": "name",
                    "choices": [["name", "by its name"], ["description", "by its description"], ["text", "as this text"], ["hidden", "not at all"]]},
                   {"name": "text", "kind": "text", "label": "text (for “as this text”)"},
                   {"name": "card", "kind": "choice", "label": "on the character card", "default": "shown", "choices": [["shown", "shown"], ["hidden", "hidden"]]},
                   {"name": "log", "kind": "choice", "label": "in the roll lines", "default": "shown", "choices": [["shown", "shown"], ["hidden", "left out (bookkeeping)"]]}],
        "default": {"type": "shown", "prompt": "description"},
    },
    "set": {
        "label": "Set a value", "for": ["conditions", "traits", "items"],
        "help": "Gives whoever has it a value of their own: rules read it as actor.<name> (or target.<name>, {who}.<name>). "
                "It wins over a stat of the same name on the sheet (a weapon's range 0). The first card that sets it wins.",
        "params": [{"name": "name", "kind": "modkey", "label": "name", "required": True},
                   {"name": "value", "kind": "value", "label": "to", "required": True},
                   {"name": "if", "kind": "value?", "label": "only when"}],
        "default": {"type": "set", "name": "…", "value": True},
    },
    "allows": {
        "label": "Allows actions", "for": ["conditions", "traits", "items"],
        "help": "Those actions are only for whoever has a card that allows them (a Stump Gun allows Bombard). "
                "Their own requirements still apply.",
        "params": [{"name": "actions", "kind": "actionlist", "label": "actions", "required": True}],
        "default": {"type": "allows", "actions": []},
    },
    "forbids": {
        "label": "Forbids actions", "for": ["conditions", "traits", "items"],
        "help": "Whoever has it can't use those actions (Immovable forbids March).",
        "params": [{"name": "actions", "kind": "actionlist", "label": "actions", "required": True}],
        "default": {"type": "forbids", "actions": []},
    },
    "actions": {
        "hidden": True,
        "label": "Actions it allows or forbids", "for": ["conditions", "traits", "items"],
        "help": "Forbids: whoever has it can't use those actions. Grants: those actions are only for whoever has a card that grants them. "
                "Their own requirements still apply.",
        "params": [{"name": "grants", "kind": "actionlist", "label": "only with it"},
                   {"name": "forbids", "kind": "actionlist", "label": "never with it"}],
        "default": {"type": "actions", "forbids": []},
    },
    "group": {
        "label": "Group entity", "for": ["traits"],
        "help": "Whoever has it is several bodies on the battle map sharing one sheet (a unit, a swarm). The count stat says how many; at 0 they're out.",
        "params": [{"name": "count", "kind": "field", "label": "how many bodies (a stat)", "required": True},
                   {"name": "link", "kind": "number", "label": "next body within (squares)", "default": 1},
                   {"name": "spread", "kind": "number", "label": "all bodies within"},
                   {"name": "gap", "kind": "number", "label": "clear of other groups by"},
                   {"name": "foe_gap", "kind": "number", "label": "clear of foes by"},
                   {"name": "blocks_sight", "kind": "choice", "label": "blocks sight", "default": "false", "choices": [["false", "no"], ["true", "yes"]]},
                   {"name": "casualties", "kind": "choice", "label": "casualties", "default": "outermost",
                    "choices": [["outermost", "the outermost fall"], ["closest", "the closest to the enemy"], ["owner", "the owner picks"]]}],
        "default": {"type": "group", "count": "@first:numbers", "link": 1},
    },
}

# When something happens to whoever has a condition or trait: "on": {"gained": [steps], ...}.
# The steps run like an action's, with the bearer as the actor.
EVENTS = {"gained": "when they get it", "round_start": "at the start of each round",
          "round_end": "at the end of each round", "removed": "when it goes"}


# How the turns of a phase go: one of these, with its parameters ("turns": {"type": ..., ...}).
# The engine works out whose turn it is; the parameters say how.
TURNS = {
    "free": {
        "label": "Any order", "help": "Nobody's turn in particular: you pick who acts, as outside a phase.",
        "params": [], "default": {"type": "free"},
    },
    "initiative": {
        "label": "By initiative", "help": "Everyone acts once per round, highest first (ties: table order).",
        "params": [{"name": "value", "kind": "value", "label": "initiative", "required": True},
                   {"name": "reroll", "kind": "choice", "label": "worked out again", "default": "false",
                    "choices": [["false", "once, when the phase starts"], ["true", "every round"]]}],
        "default": {"type": "initiative", "value": {"type": "dice_roll", "formula": "1d20"}},
    },
    "groups": {
        "label": "Group by group", "help": "Everyone of the first group, then the next (within a group: table order). Groups not listed come last.",
        "params": [{"name": "groups", "kind": "groups", "label": "groups, in order", "required": True}],
        "default": {"type": "groups", "groups": []},
    },
    "sides": {
        "label": "Sides take turns",
        "help": "One character of a side acts, then one of the next side. Stages: everyone a stage fits acts before the next stage; "
                "the side that finishes a stage first starts the next. Someone of a side can decide who goes (a prompt).",
        "params": [{"name": "sides", "kind": "groups", "label": "the sides", "required": True},
                   {"name": "allies", "kind": "choice", "label": "allied groups", "default": "false",
                    "choices": [["false", "each take their own turns"], ["true", "play as one side"]]},
                   {"name": "first", "kind": "first", "label": "who starts", "default": "roll"},
                   {"name": "stages", "kind": "stages", "label": "stages of a round"},
                   {"name": "pick", "kind": "value?", "label": "who of the side goes first (highest)"},
                   {"name": "decider", "kind": "value?", "label": "who decides who goes (highest of the side; 0: never)"},
                   {"name": "decider_prompt", "kind": "prompt", "label": "they decide with the prompt"},
                   {"name": "decider_actions", "kind": "choice", "label": "they also choose the action", "default": "false",
                    "choices": [["false", "no"], ["true", "yes"]]}],
        "default": {"type": "sides", "sides": [], "first": "roll"},
    },
}

# A phase's moments: "events": {moment: [steps]}. The steps run like an action's; at the turn moments
# the actor is whoever's turn it is, otherwise nobody (use "For each").
PHASE_EVENTS = {"phase_start": "when the phase starts", "round_start": "at the start of each round",
                "turn_start": "at the start of each turn", "turn_end": "at the end of each turn",
                "round_end": "at the end of each round", "phase_end": "when the phase ends"}

# Built-in actions a phase can allow or deny besides the ruleset's own.
PHASE_BUILTINS = {"move": "move on the battle map", "go": "go to another place", "ask_gm": "ask the GM",
                  "just_talk": "just talk (no action): deny it and everyone has to act on their turn",
                  "comment": "comment first on what just happened (once): allow it to offer it"}

# A reaction on a condition, trait or item (reactions.py): when, whose card, who answers its questions.
REACTION = {
    "whose": [["actor", "whoever acts has it"], ["target", "their target has it"], ["nearby", "someone nearby has it"]],
    "who": [["ally_of_target", "an ally of the target"], ["ally_of_actor", "an ally of whoever acts"],
            ["foe_of_actor", "a foe of whoever acts"], ["anyone", "anyone"]],
    "answers": [["full", "their model, full prompt"], ["reasoning", "their model, if they reason (else the first answer)"],
                ["gm", "you (the GM)"], ["table", "a roll table"]],
    "moments": {"start": "before it", "end": "after it", "roll": "when a roll is known", "value": "when a value is known",
                "outcome": "when it ends with an outcome"},
}

SPEC_TYPES = set(CATALOG)


def param(t, name):
    for p in (CATALOG.get(t) or {}).get("params", []):
        if p["name"] == name:
            return p
    return None


def choices_of(t, name):
    """The values a choice parameter allows, in order."""
    return tuple(c[0] for c in (param(t, name) or {}).get("choices", []))


def check(spec, where, problems):
    """What the catalog alone can tell: required parameters and fixed choices."""
    t = spec.get("type")
    entry = CATALOG.get(t)
    if not entry:
        return
    for p in entry.get("params", []):
        k = p["name"]
        v = spec.get(k)
        if p.get("required") and (v is None or v == "" and p["kind"] not in ("value", "value?", "lit?")):
            problems.append(f"{where}: '{entry['label']}' needs {p.get('label') or k}")
        elif p["kind"] == "choice" and isinstance(v, (str, bool)) and "{" not in str(v):
            allowed = choices_of(t, k) + tuple(p.get("also") or ())
            val = str(v).lower() if isinstance(v, bool) else v
            if allowed and val not in allowed:
                problems.append(f"{where}: '{entry['label']}': {p.get('label') or k} is one of {', '.join(choices_of(t, k))}, not {v!r}")


def check_modifier(m, where, problems, kind="conditions"):
    """A modifier's own fields: its type, where it may go, required parameters, fixed choices."""
    if not isinstance(m, dict):
        problems.append(f"{where}: a modifier must be an object")
        return
    e = MODIFIERS.get(m.get("type"))
    if not e:
        problems.append(f"{where}: unknown modifier type {m.get('type')!r} (one of {', '.join(MODIFIERS)})")
        return
    if kind not in e["for"]:
        problems.append(f"{where}: '{e['label']}' can't go on {kind}")
    for p in e["params"]:
        v = m.get(p["name"])
        if p.get("required") and (v is None or v == ""):
            problems.append(f"{where}: '{e['label']}' needs {p.get('label') or p['name']}")
        elif p["kind"] == "choice" and v is not None and str(v).lower() not in [c[0] for c in p["choices"]]:
            problems.append(f"{where}: '{e['label']}': {p.get('label') or p['name']} is one of {', '.join(c[0] for c in p['choices'])}")
    known = {"type"} | {p["name"] for p in e["params"]}
    problems += [f"{where}: '{e['label']}' has no {k!r}" for k in m if k not in known]


def as_json():
    return {"groups": GROUPS, "kinds": KINDS, "entries": CATALOG, "modifiers": MODIFIERS, "events": EVENTS,
            "turns": TURNS, "phase_events": PHASE_EVENTS, "phase_builtins": PHASE_BUILTINS,
            "reaction": REACTION}


def markdown():
    """The reference table for FORMAT.md."""
    out = ["| Type | Group | Use | What it does | Parameters |", "|---|---|---|---|---|"]
    for t, e in CATALOG.items():
        if e.get("hidden"):
            continue
        ps = []
        for p in e.get("params", []):
            if p["name"].startswith("$"):
                ps.append("`formula` or `count`/`sides`/`modifier`")
                continue
            s = f"`{p['name']}`" + ("" if p.get("required") else "?")
            if p.get("choices"):
                s += " (" + " / ".join(c[0] for c in p["choices"]) + ")"
            ps.append(s)
        help_ = e["help"].replace("|", "/")
        out.append(f"| `{t}` | {e['group']} | {e['use']} | {e['label']}: {help_} | {', '.join(ps)} |")
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    if "--markdown" in sys.argv:
        print(markdown())
    else:
        print(json.dumps(as_json(), ensure_ascii=False, indent=1))
