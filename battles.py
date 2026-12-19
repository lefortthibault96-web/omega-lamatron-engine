# battles.py — ready-made units and battles, described by the ruleset.
#
#   "profiles": {"fodder": {"name": "Fodder", "description": "…", "stats": {"models": 12, …}, "traits": ["coherency"]}}
#       "items": ["black_powder"]: what a unit carries, each one equipped (a battle's unit can say its own)
#   "battles": {"long_march": {"name": "A Long March", "description": "…", "w": 48, "h": 48,
#       "objects": [{"name": "Bog", "kind": "terrain", "x": 5, "y": 30, "w": 9, "h": 9, "traits": ["dangerous"]}],
#       "units": [{"profile": "fodder", "group": "red", "name": "Red Fodder", "at": [10, 40], "set": {"models": 8}, "items": ["missile"]}],
#       "phase": "battle"}}
#
# /battle <id>: the units get sheets at the table, the map is drawn, everyone else steps out of
# the scene, and the phase starts. /battle end: the units go and the others come back.
# Your own troops: a unit you renamed or described is still the same unit. Setting the battle up
# again takes the sheets that are there, back at full strength; /battle end puts them aside in
# Characters/_Troops/<ruleset> for the next time. Only units that are missing are made new.
# /unit <profile> <group> [name] [stat=value …]: one more unit, to build your own side.
# Squares count from 1, as the battle map shows them.

import json
import re
import shlex

from rich.console import Console
from rich.markup import escape

import battlemap as B
import grid as G
import items as itm
import scene_state as scst
import units as U
from character_store import CharError, _free_name, _path, list_characters
from sheets import join_frontmatter, split_frontmatter

console = Console()
RESERVE = "_Troops"                    # Characters/_Troops/<ruleset>: units waiting for the next battle


def play_stats(rs) -> set[str]:
    """The stats that go back to their starting value for a new battle: those the rules change in
    play (wounds, ammunition…). A sheet field's "keep": true / false says otherwise."""
    found = set()

    def walk(x):
        if isinstance(x, dict):
            if x.get("type") in ("modify", "change") and isinstance(x.get("path"), str):
                found.add(x["path"].split(".")[0])
            for k, v in x.items():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str) and x.lstrip().startswith(("/mod ", "/set ")):
            found.update(re.findall(r"[A-Za-z_]\w*", x.split(None, 1)[1]))
    walk({k: v for k, v in rs.data.items() if k not in ("sheet", "profiles", "battles", "prompts")})
    out = {f for f in rs.sheet_fields if f in found}
    for f, d in rs.sheet_fields.items():
        if isinstance(d, dict) and isinstance(d.get("keep"), bool):
            (out.discard if d["keep"] else out.add)(f)
    return out | {"conditions"}


def validate(rs) -> list[str]:
    """Problems with "profiles" and "battles"."""
    out, d = [], rs.data
    prof, bat = d.get("profiles"), d.get("battles")
    if prof is not None and not isinstance(prof, dict):
        return ["profiles must be an object: id → {name, stats, traits}"]
    if bat is not None and not isinstance(bat, dict):
        return ["battles must be an object: id → {name, w, h, objects, units}"]

    def stats(where, st):
        if not isinstance(st, dict):
            out.append(f"{where}: stats must be name → value")
            return
        kind = (rs.entities or {}).get(st.get("kind")) if isinstance(st.get("kind"), str) else None
        own = ((kind.get("stats") or {}) if kind and kind.get("is_group") else rs.sheet_fields)
        for k in st:
            if k == "kind" and kind:
                continue
            if str(k).split(".")[0] not in own:
                out.append(f"{where}: no stat {k} in the sheet")
    def kit(where, ids):
        if ids is None:
            return
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            out.append(f"{where}: items must be a list of item ids")
            return
        out.extend(f"{where}: no item {i!r}" for i in ids if i not in rs.items)
        slots = [(rs.items.get(i) or {}).get("slot") for i in ids]
        if any(s and slots.count(s) > 1 for s in slots):
            out.append(f"{where}: two items for the same slot")
    for pid, p in (prof or {}).items():
        w = f"profile {pid}"
        if not isinstance(p, dict):
            out.append(f"{w} must be an object")
            continue
        stats(w, p.get("stats") or {})
        out += [f"{w}: unknown trait {t!r}" for t in p.get("traits") or [] if t not in rs.traits]
        kit(w, p.get("items"))
    for bid, b in (bat or {}).items():
        w = f"battle {bid}"
        if not isinstance(b, dict):
            out.append(f"{w} must be an object")
            continue
        for k in ("w", "h"):
            if not isinstance(b.get(k), int) or not 4 <= b[k] <= B.MAX_SIDE:
                out.append(f"{w}: {k} must be 4 to {B.MAX_SIDE} squares")
        if b.get("phase") and b["phase"] not in (d.get("phases") or {}):
            out.append(f"{w}: no phase {b['phase']!r}")
        for i, u in enumerate(b.get("units") or [], 1):
            wu = f"{w}, unit {i}"
            if not isinstance(u, dict) or u.get("profile") not in (prof or {}):
                out.append(f"{wu}: unknown profile {(u or {}).get('profile')!r}" if isinstance(u, dict) else f"{wu} must be an object")
                continue
            if rs.categories and u.get("group") not in rs.categories:
                out.append(f"{wu}: unknown group {u.get('group')!r}")
            stats(wu, u.get("set") or {})
            kit(wu, u.get("items"))
        for i, o in enumerate(b.get("objects") or [], 1):
            if not isinstance(o, dict) or not str(o.get("name") or "").strip():
                out.append(f"{w}, object {i}: needs a name")
    return out


def kit_of(rs, ids) -> dict:
    """A sheet's "items" from a profile's or a unit's item ids: each one carried, and equipped."""
    out = {}
    for i in ids or []:
        d = rs.items.get(i)
        if isinstance(d, dict):
            e = itm.new_entry(rs, i)
            if d.get("slot"):
                e["equipped"] = True
            out[itm.unique_name(out, d.get("name") or i)] = e
    return out


class BattlesMixin:
    def _new_unit(self, pid, group, name=None, changes=None, start="", unit_items=None) -> str:
        """A sheet at the table from a profile. Inside an undo step. Returns its name."""
        rs, root = self.ruleset, self.agent.characters_dir.parent
        p = (rs.data.get("profiles") or {})[pid]
        base = p.get("name") or pid
        used = {c["name"].lower() for c in list_characters(root)}
        new = _free_name(name, base, used)
        path = _path(root, new, "table")
        kind = (rs.entities or {}).get((p.get("stats") or {}).get("kind"))
        if isinstance(kind, dict) and kind.get("is_group"):      # a faction: its own kind's stats, not the sheet's
            state = {"category": group if group in rs.categories else rs.default_category, "conditions": [], "traits": []}
            for k, f in (kind.get("stats") or {}).items():
                if isinstance(f, dict) and "default" in f:
                    state[k] = json.loads(json.dumps(f["default"]))
        else:
            state = rs.default_state(group if group in rs.categories else None)
        state.update(json.loads(json.dumps(p.get("stats") or {})))
        for k, v in (changes or {}).items():
            state[k] = v
        ids = (unit_items if unit_items is not None else p.get("items"))
        if ids is not None and (rs.items or rs.slots):
            state["items"] = kit_of(rs, ids)
        if p.get("traits"):
            state["traits"] = list(p["traits"])
        fm = {"type": "Mobs", "copy_of": base, "profile": pid, rs.id: state}     # a copy: removed with its ✕
        if start:
            fm["start"] = start
        txn = self.journal.current
        if txn:
            txn.snapshot_sheet(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(join_frontmatter(fm, f"## Description\n{p.get('description') or base}\n"), encoding="utf-8")
        return new

    # -- a list's entries come into play (rules_engine.BRING_IN) ---------------------
    def bring_in(self, owner, entries, where="", near="") -> list[str]:
        """Each entry ({"profile", "name"?, "items"?, other stats…}) becomes a sheet of the owner's
        group, placed on the battle map: inside an object called `where` or with that trait/effect,
        else next to `near`, else where the group is. Returns the names made."""
        rs = self.ruleset
        ost = self.state_for(owner) if owner else None
        group = rs.category_of(ost) if isinstance(ost, dict) else None
        profiles = rs.data.get("profiles") or {}
        made = []
        for e in entries or []:
            e = e if isinstance(e, dict) else {"profile": e}
            pid = e.get("profile")
            if pid not in profiles:
                continue
            extra = {k: v for k, v in e.items() if k not in ("profile", "name", "items")}
            back = e.get("name") if e.get("name") in self.agent.character_names and self.is_out(e["name"]) else None
            if back:                           # someone out of play comes back: their profile's stats again
                fresh = json.loads(json.dumps(profiles[pid].get("stats") or {}))
                self._edit_state(back, "back", lambda s, f=fresh, x=extra: s.update({**f, **x}))
                made.append(back)
                continue
            made.append(self._new_unit(pid, group, e.get("name"), extra, "", e.get("items")))
        if not made:
            return []
        self.reload_characters()
        data, key = self.load_battles(), self.battle_key()
        if key not in data["maps"] or not data["maps"][key].get("on"):
            return made
        bm = self.battle_map(key, data)
        cells = []
        if where:
            objs = [o for o in bm["objects"] if o.get("name") == where or U.is_a(o, where) or where in U.fx(bm, o)]
            cells = [c for o in objs for c in B.cells_of_obj(o)]
        if not cells and near and near in bm["tokens"]:
            cells = [bm["tokens"][near]]
        if not cells:
            mine = [xy for n, xy in bm["tokens"].items()
                    if rs.category_of(self.state_for(n) or {}) == group]
            cells = mine[:1]
        infos = self.unit_infos(made)
        taken = {tuple(xy) for xy in bm["tokens"].values()}
        for i, n in enumerate(made):
            free = [c for c in cells if tuple(c) not in taken and not B.blocked(bm, c[0], c[1])]
            at = free[i % len(free)] if free else B.free_square(bm, near=cells[0] if cells else None)
            bm["tokens"][n] = list(at)
            taken.add(tuple(at))
            U.reconcile(bm, {n: infos[n]})
        self._put_map(data, key, bm)
        self.save_battles(data)
        return made

    # -- your own troops -----------------------------------------------------------
    def _reserve_dir(self):
        return self.agent.characters_dir.parent / RESERVE / self.ruleset.id

    def _troops(self, paths) -> list[dict]:
        out = []
        for path in paths:
            fm, body = split_frontmatter(path.read_text(encoding="utf-8"))
            if not isinstance(fm.get(self.ruleset.id), dict):
                continue
            if not fm.get("profile"):                  # made by hand: the profile its stats match, if only one does
                pid = self._profile_of(fm[self.ruleset.id])
                if not pid:
                    continue
                fm["profile"], fm["_guessed"] = pid, True
            out.append({"path": path, "fm": fm, "body": body})
        return out

    def _profile_of(self, state) -> str | None:
        """The one profile whose stats a hand-made unit has (the stats play doesn't change), or None."""
        resets = play_stats(self.ruleset)
        hits = []
        for pid, p in (self.ruleset.data.get("profiles") or {}).items():
            st = {k: v for k, v in ((p or {}).get("stats") or {}).items() if k not in resets}
            if st and all(state.get(k) == v for k, v in st.items()):
                hits.append(pid)
        return hits[0] if len(hits) == 1 else None

    def _put_aside(self, troops):
        """Units leave the table for the reserve, as they are."""
        for t in troops:
            dest = self._reserve_dir() / t["path"].name
            self.journal.current.snapshot_sheet(t["path"])
            self.journal.current.snapshot_sheet(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(t["path"].read_text(encoding="utf-8"), encoding="utf-8")
            t["path"].unlink()

    def _sets(self, parts) -> dict:
        return {k: self._parse_value(v) for k, v in (p.split("=", 1) for p in parts if "=" in p)}

    def _ready(self, t, bid, slot, unit) -> str:
        """A unit you already have, ready for battle `bid`: its name, text and own settings stay,
        what the last battle did to it goes. Returns its name."""
        rs, fm = self.ruleset, t["fm"]
        state = fm[rs.id]
        prof = (rs.data.get("profiles") or {}).get(fm["profile"]) or {}
        begin = {**rs.default_state(state.get("category")), **(prof.get("stats") or {}), **((unit or {}).get("set") or {})}
        try:
            begin.update(self._sets(shlex.split(str(fm.get("start") or ""))))
        except ValueError:
            console.print(f"[yellow]{escape(t['path'].stem)}: couldn't read its start line.[/yellow]")
        resets = play_stats(rs)
        for k, v in begin.items():
            if k in resets or k not in state:
                state[k] = json.loads(json.dumps(v))
        if fm.pop("_guessed", False):                    # made by hand: it is that profile now, with its traits
            have = list(state.get("traits") or [])
            state["traits"] = have + [x for x in (prof.get("traits") or []) if x not in have]
        if (unit or {}).get("items") is not None:            # the battle says what they carry
            state["items"] = kit_of(rs, unit["items"])
        elif not state.get("items") and prof.get("items") is not None:
            state["items"] = kit_of(rs, prof["items"])
        fm["battle"], fm["battle_unit"] = bid, slot
        table, path = self.agent.characters_dir, t["path"]
        self.journal.current.snapshot_sheet(path)
        dest = path
        if path.parent != table:                       # from the reserve
            used = {c["name"].lower() for c in list_characters(table.parent)}
            dest = table / f"{_free_name(path.stem, path.stem, used)}.md"
            self.journal.current.snapshot_sheet(dest)
            path.unlink()
        dest.write_text(join_frontmatter(fm, t["body"]), encoding="utf-8")
        return dest.stem

    def _muster(self, b, bid) -> list[tuple]:
        """[(name, square)] for a battle: the units you have first, new ones for the rest."""
        units, root = list(b.get("units") or []), self._reserve_dir()
        table = self._troops(self.agent.character_paths)
        pool = table + self._troops(sorted(root.glob("*.md")) if root.exists() else [])
        got = {}

        def take(same):
            for i, u in enumerate(units):
                if i not in got:
                    t = next((t for t in pool if t["fm"]["profile"] == u["profile"] and same(t, i, u)), None)
                    if t:
                        pool.remove(t)
                        got[i] = t
        side = lambda t, u: not self.ruleset.categories or t["fm"][self.ruleset.id].get("category") == u.get("group")  # noqa: E731
        take(lambda t, i, u: t["fm"].get("battle") == bid and t["fm"].get("battle_unit") == i + 1)
        take(lambda t, i, u: t["path"].stem == u.get("name") and side(t, u))
        take(lambda t, i, u: side(t, u))
        # the others: units you added yourself come along, those of another battle wait
        extra = [t for t in pool if (t in table and not t["fm"].get("battle")) or
                 (t["fm"].get("battle") == bid and not t["fm"].get("battle_unit"))]
        self._put_aside([t for t in pool if t in table and t not in extra])
        out, sides = [], {}
        for i, u in enumerate(units):
            if i in got:
                name = self._ready(got[i], bid, i + 1, u)
            else:
                name = self._new_unit(u["profile"], u.get("group"), u.get("name"), u.get("set"), unit_items=u.get("items"))
                path = self.agent.characters_dir / f"{name}.md"
                fm, body = split_frontmatter(path.read_text(encoding="utf-8"))
                path.write_text(join_frontmatter({**fm, "battle": bid, "battle_unit": i + 1}, body), encoding="utf-8")
            out.append((name, u.get("at")))
            if u.get("at"):
                sides.setdefault(u.get("group"), []).append(u["at"])
        for t in extra:                                # near the middle of their side
            at = sides.get(t["fm"][self.ruleset.id].get("category"))
            out.append((self._ready(t, bid, 0, None), [round(sum(c[k] for c in at) / len(at)) for k in (0, 1)] if at else None))
        return out

    def _others_here(self, on: bool, units=()):
        st = self.load_scene_state()
        for n in self.agent.character_names:
            if n not in units and scst.is_present(st, n) != on:
                scst.apply_op(st, "here", self.agent.character_names, name=n, on=on)
        self.save_scene_state(st)

    def cmd_battle(self, arg):
        """/battle · /battle <id> · /battle end"""
        arg = (arg or "").strip()
        all_ = self.ruleset.data.get("battles") if isinstance(self.ruleset.data.get("battles"), dict) else {}
        if not arg:
            console.print("Battles: " + (", ".join(f"{escape(b.get('name') or i)} ({i})" for i, b in all_.items())
                                         or f"none in {escape(self.ruleset.name)}"))
            return
        if arg.lower() == "end":
            self._battle_txn("Battle over", self._battle_clear)
            return
        bid = next((i for i, b in all_.items() if arg.lower() in (i.lower(), str(b.get("name", "")).lower())), None)
        if not bid:
            console.print(f"[red]No battle {escape(arg)} in {escape(self.ruleset.name)}. Type /battle for the list.[/red]")
            return
        if not self.battle_map_on():
            console.print("[red]The battle map is off in this ruleset (Edit rules → Options).[/red]")
            return
        self._battle_txn(f"Battle: {all_[bid].get('name') or bid}", lambda: self._battle_setup(all_[bid], bid))

    def _battle_txn(self, label, fn):
        self.journal.begin(label)
        try:
            fn()
            self.journal.commit()
        except BaseException:
            self.journal.abort()
            self.reload_characters()
            raise
        console.print(f"[green]{escape(label)}.[/green]")

    def _battle_clear(self):
        d, st = self.phase_now()
        if d:
            self._phase_end(d, st, go_next=False)
        self._put_aside(self._troops(self.agent.character_paths))
        self.reload_characters()
        self._others_here(True)
        data = self.load_battles()
        key = self.battle_key()
        if key in data["maps"]:
            data["maps"][key]["on"] = False
            self.save_battles(data)

    def _battle_setup(self, b, bid):
        d, st = self.phase_now()
        if d:
            self._phase_end(d, st, go_next=False)
        names = self._muster(b, bid)
        self.reload_characters()
        self._others_here(False, [n for n, _ in names])
        if names:
            self._set_active(names[0][0])      # the scene is the battle's now: its lines are for the units
        data, key = self.load_battles(), self.battle_key()
        bm = {"on": True, "w": b["w"], "h": b["h"], "tokens": {}, "grid": b.get("grid"),
              "objects": [{**o, "id": f"o{i}", "x": int(o.get("x", 1)) - 1, "y": int(o.get("y", 1)) - 1}
                          for i, o in enumerate(b.get("objects") or [], 1)]}
        bm = B.normalize_map(bm)
        infos = self.unit_infos([n for n, _ in names])
        for n, at in names:                    # one after the other: each group forms up around its square
            if self.ruleset.is_group(self.state_for(n) or {}):
                continue                       # a faction isn't on the map
            at = [at[0] - 1, at[1] - 1] if at else None
            bm["tokens"][n] = B.free_square(bm, near=at)
            U.reconcile(bm, {n: infos[n]})
        data["maps"][key] = bm
        self.save_battles(data)
        self.battle_settle()
        if b.get("description"):
            self.agent.append_to_active_scene(f"GM : {b['description']}")
        ph = self.phase_defs().get(b.get("phase"))
        if ph:
            self._phase_begin(ph)

    def cmd_unit(self, arg):
        """/unit · /unit <profile> <group> [name] [stat=value …]"""
        profs = self.ruleset.data.get("profiles") if isinstance(self.ruleset.data.get("profiles"), dict) else {}
        try:
            parts = shlex.split(arg or "")
        except ValueError:
            parts = (arg or "").split()
        if len(parts) < (2 if self.ruleset.categories else 1):
            console.print("Units: " + (", ".join(f"{escape((p or {}).get('name') or i)} ({i})" for i, p in profs.items()) or "none")
                          + (" · groups: " + ", ".join(self.ruleset.categories) if self.ruleset.categories else ""))
            console.print("[dim]/unit <profile> <group> [name] [stat=value …][/dim]", highlight=False)
            return
        pid = next((i for i, p in profs.items() if parts[0].lower() in (i.lower(), str(p.get("name", "")).lower())), None)
        group = next((c for c in self.ruleset.categories if parts[1].lower() in (c.lower(), self.ruleset.category_name(c).lower())), None) \
            if self.ruleset.categories else None
        if not pid or (self.ruleset.categories and not group):
            console.print(f"[red]No {'profile ' + escape(parts[0]) if not pid else 'group ' + escape(parts[1])} in {escape(self.ruleset.name)}.[/red]")
            return
        rest = parts[2:] if self.ruleset.categories else parts[1:]
        sets = self._sets(rest)
        bad = [k for k in sets if k not in self.ruleset.sheet_fields]
        if bad:
            console.print(f"[red]No stat {', '.join(map(escape, bad))} in {escape(self.ruleset.name)}.[/red]")
            return
        name = " ".join(p for p in rest if "=" not in p) or None

        def make():
            new = self._new_unit(pid, group, name, sets, start=shlex.join(p for p in rest if "=" in p))
            self.reload_characters()
            console.print(f"[green]{escape(new)} is at the table. Drag it into place on the battle map.[/green]")
        try:
            self._battle_txn(f"New unit: {name or pid}", make)
        except CharError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
