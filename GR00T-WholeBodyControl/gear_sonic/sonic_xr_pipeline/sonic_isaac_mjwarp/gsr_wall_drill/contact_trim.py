"""Optional GSR contact trim for native CPU MuJoCo (SONIC_GSR_CONTACT_TRIM=1, default off).

Collision masks only; no geometry, solref/solimp, condim or margin is changed.

1. WallScrew head/shank: no contacts. The screw head moves only on the insertion and turn joints
   (screw.usdc: wall_mount fixed -> base -> insertion -> carrier -> turn -> head); resistance and
   stops are joint properties (mechanics.ScrewResistance). rim0..5 and floor stay unchanged.
2. Right Inspire hand: no contacts between different fingers among index/middle/ring/little
   (links *_1, *_2). Thumb, palm and every other pair stay exactly as imported.

3. Desk (SONIC_GSR_DRILL_SUPPORT=table, WallFixture/Desk*) vs drill: only the geoms the drill rests on
   when lying on the desk keep desk contact (DESK_KEEP, within 0.2 mm of the resting plane computed
   from drill.usdc hulls) plus the trigger body; every other drill geom ignores the desk.
   Desk vs floor needs nothing: both are static world geoms, which MuJoCo never tests against each other.

Every other possible contact is verified unchanged; otherwise RuntimeError (masks dumped). The desk
step (3) is skipped with a message instead when no mask layout satisfies it.
"""
import os

import mujoco
import numpy as np

ENV = "SONIC_GSR_CONTACT_TRIM"
SIDE = "right"
FINGERS = ("index", "middle", "ring", "little")
DESK_KEEP = ("c_grip_0", "c_grip_1", "c_motor", "c_direction_2")


def enabled():
    value = os.environ.get(ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, got {value!r}")
    return value == "1"


def _as_int32(value):
    return np.array([value & 0xFFFFFFFF], dtype=np.uint32).view(np.int32)[0]


def _shank_geoms(names):
    exact = [g for g, n in enumerate(names) if "/WallScrew/" in n and n.rsplit("/", 1)[-1] == "shank"]
    if len(exact) == 1:
        return exact
    loose = [g for g, n in enumerate(names) if "/WallScrew/" in n and "shank" in n.rsplit("/", 1)[-1].lower()]
    if len(loose) != 1:
        screw = [n for n in names if "/WallScrew/" in n]
        raise RuntimeError(f"Expected one WallScrew shank geom, found {len(loose)}; WallScrew geoms={screw}")
    return loose


def _finger_geoms(model, names):
    groups = {}
    for finger in FINGERS:
        tags = tuple(f"/Robot/{SIDE}_{finger}_{k}/" for k in (1, 2))
        geoms = [g for g, n in enumerate(names) if any(t in n for t in tags)
                 and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)]
        if not geoms:
            raise RuntimeError(f"No colliding {SIDE}_{finger} geoms found")
        groups[finger] = geoms
    return groups


def _write(model, types, affinities):
    model.geom_contype[:] = types
    model.geom_conaffinity[:] = affinities
    model.body_contype[:] = 0
    model.body_conaffinity[:] = 0
    np.bitwise_or.at(model.body_contype, model.geom_bodyid, types)
    np.bitwise_or.at(model.body_conaffinity, model.geom_bodyid, affinities)


def _report(model, before, expected, shank, fingers, method, types, affinities):
    _write(model, types, affinities)
    removed = int(np.count_nonzero(before & ~expected)) // 2
    print(f"[GSR-TRIM] shank geoms off={len(shank)}; {SIDE} finger cross-pairs off ({len(fingers)} geoms, "
          f"{method}); possible pairs removed={removed}; all other possible contacts unchanged", flush=True)


def apply(model):
    from ..native_collisions import _contact_candidates, _derived_masks, _dump_masks, _pair_allowed

    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
    types = model.geom_contype.copy()
    affinities = model.geom_conaffinity.copy()
    everything = np.arange(model.ngeom)
    possible = _contact_candidates(model)
    before = _pair_allowed(types, affinities, everything) & possible

    shank = _shank_geoms(names)
    groups = _finger_geoms(model, names)
    fingers = sorted(g for geoms in groups.values() for g in geoms)
    finger_set = set(fingers)
    owner = {g: f for f, geoms in groups.items() for g in geoms}

    expected = before.copy()
    expected[shank, :] = False
    expected[:, shank] = False
    cross = np.zeros_like(expected)
    for a in fingers:
        for b in fingers:
            if owner[a] != owner[b]:
                cross[a, b] = True
    expected &= ~cross

    types[shank] = 0
    affinities[shank] = 0

    def matches(t, a):
        return np.array_equal(_pair_allowed(t, a, everything) & possible, expected)

    pairs = [(a, b) for a in fingers for b in fingers if a < b and owner[a] != owner[b] and possible[a, b]]
    candidate = _derived_masks(types, affinities, pairs, expected[fingers], np.asarray(fingers))
    if candidate is not None and matches(*candidate):
        _report(model, before, expected, shank, fingers, "derived masks", *candidate)
        _trim_desk(model, names)
        return

    # Fingers share one color (1<<b, ~(1<<b)): members of a color never touch each other and touch
    # every geom outside it. Members of that color that must still touch a finger move to (1, 1).
    # Unused contype bits are tried first, then the fewest moved geoms.
    used = np.bitwise_or.reduce(types.astype(np.int64) & 0xFFFFFFFF)
    trials = []
    for bit in range(32):
        t, a = types.copy(), affinities.copy()
        color = (_as_int32(1 << bit), _as_int32(~(1 << bit)))
        members = [g for g in everything if (t[g], a[g]) == color and g not in finger_set]
        moved = 0
        for m in members:
            if bit != 0 and any(expected[m, f] for f in fingers):
                t[m] = a[m] = 1
                moved += 1
        t[fingers], a[fingers] = color
        trials.append((bool(used >> bit & 1), moved, bit, t, a))
    for in_use, moved, bit, t, a in sorted(trials, key=lambda x: (x[0], x[1], x[2])):
        if matches(t, a):
            _report(model, before, expected, shank, fingers, f"color bit {bit}, moved={moved}", t, a)
            _trim_desk(model, names)
            return
    _dump_masks(model, names, model.geom_contype.copy(), model.geom_conaffinity.copy(), np.asarray(fingers))
    raise RuntimeError(f"{ENV}=1: could not separate {SIDE} fingers while keeping all other contacts")


def _trim_desk(model, names):
    """Desk geoms and the non-resting drill geoms share one Newton-style color: no contact between them."""
    from ..native_collisions import _contact_candidates, _derived_masks, _pair_allowed

    desk = [g for g, n in enumerate(names) if "/WallFixture/" in n and n.rsplit("/", 1)[-1].startswith("Desk")
            and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)]
    if not desk:
        return
    drill = [g for g, n in enumerate(names) if "/Drill/" in n
             and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)]
    keep = [g for g in drill if names[g].rsplit("/", 1)[-1] in DESK_KEEP]
    if len(keep) != len(DESK_KEEP):
        print(f"[GSR-TRIM] desk step skipped: found {[names[g] for g in keep]} of {DESK_KEEP}", flush=True)
        return
    off = [g for g in drill if g not in keep and "/drill_trigger/" not in names[g]]
    types, affinities = model.geom_contype.copy(), model.geom_conaffinity.copy()
    everything = np.arange(model.ngeom)
    possible = _contact_candidates(model)
    before = _pair_allowed(types, affinities, everything) & possible
    expected = before.copy()
    expected[np.ix_(desk, off)] = False
    expected[np.ix_(off, desk)] = False
    group = set(desk) | set(off)
    members = np.asarray(sorted(group))
    pairs = [(d, o) for d in desk for o in off if possible[d, o]]
    candidate = _derived_masks(types, affinities, pairs, expected[members], members)
    if candidate is not None and np.array_equal(_pair_allowed(*candidate, everything) & possible, expected):
        _write(model, *candidate)
        print(f"[GSR-TRIM] desk vs drill: {len(off)} drill geoms ignore {len(desk)} desk geoms; kept "
              f"{list(DESK_KEEP)} + trigger (derived masks); possible pairs removed="
              f"{int(np.count_nonzero(before & ~expected)) // 2}; all other possible contacts unchanged", flush=True)
        return
    for bit in range(32):
        t, a = types.copy(), affinities.copy()
        color = (_as_int32(1 << bit), _as_int32(~(1 << bit)))
        moved = 0
        for g in everything:
            if g not in group and (t[g], a[g]) == color and expected[g, sorted(group)].any():
                if bit == 0:
                    break
                t[g] = a[g] = 1
                moved += 1
        t[sorted(group)], a[sorted(group)] = color
        if np.array_equal(_pair_allowed(t, a, everything) & possible, expected):
            _write(model, t, a)
            removed = int(np.count_nonzero(before & ~expected)) // 2
            print(f"[GSR-TRIM] desk vs drill: {len(off)} drill geoms ignore {len(desk)} desk geoms; kept "
                  f"{list(DESK_KEEP)} + trigger (color bit {bit}, moved={moved}); possible pairs removed={removed}; "
                  "all other possible contacts unchanged", flush=True)
            return
    print("[GSR-TRIM] desk step skipped: no mask layout keeps every other contact", flush=True)
