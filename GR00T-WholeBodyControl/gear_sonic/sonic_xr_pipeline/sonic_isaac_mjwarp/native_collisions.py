"""Restore Part3 bounds and the Dex3 assembly filters in native MuJoCo."""

import os

import mujoco
import numpy as np


def _rotation(quaternion):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def _refit_body_bounds(model, body):
    """Express compiled BVH nodes in the body's final inertial frame."""
    start = int(model.body_bvhadr[body])
    count = int(model.body_bvhnum[body])
    body_to_inertial = _rotation(model.body_iquat[body]).T
    for node in reversed(range(start, start + count)):
        geom = model.bvh_nodeid[node]
        if geom >= 0:
            orientation = body_to_inertial @ _rotation(model.geom_quat[geom])
            center, half_size = model.geom_aabb[geom].reshape(2, 3)
            offset = body_to_inertial @ (model.geom_pos[geom] - model.body_ipos[body])
            model.bvh_aabb[node, :3] = offset + orientation @ center
            model.bvh_aabb[node, 3:] = np.abs(orientation) @ half_size
        else:
            children = model.bvh_child[node]
            bounds = model.bvh_aabb[start + children[children >= 0]]
            lower = (bounds[:, :3] - bounds[:, 3:]).min(axis=0)
            upper = (bounds[:, :3] + bounds[:, 3:]).max(axis=0)
            model.bvh_aabb[node, :3] = (upper + lower) / 2
            model.bvh_aabb[node, 3:] = (upper - lower) / 2


def _pair_allowed(types, affinities, rows):
    """MuJoCo mask test of the given geoms against every geom."""
    allowed = (types[rows, None] & affinities) != 0
    allowed |= (affinities[rows, None] & types) != 0
    return allowed


def _reversed_bit_masks(types, affinities, pairs):
    """Original fix: palm/thumb get one reversed bit (fits Newton's complementary fallback masks)."""
    types, affinities = types.copy(), affinities.copy()
    for i, (palm, thumb) in enumerate(pairs):
        if _pair_allowed(types, affinities, [palm])[0, thumb]:
            bit = 1 << (i + 1)
            types[[palm, thumb]] = ~bit
            affinities[[palm, thumb]] = bit
    return types, affinities


def _derived_masks(types, affinities, pairs, expected, hand_geoms):
    """General fix: derive each hand geom's masks from the pairs it must keep and drop.

    A geom that must not touch g may only use contype bits absent from g's
    conaffinity and conaffinity bits absent from g's contype; the largest such
    masks keep every other contact the original masks allowed. Palm/thumb
    overlaps are then removed from one side of each pair.
    """
    u = (types.astype(np.int64) & 0xFFFFFFFF).astype(np.uint32)
    a = (affinities.astype(np.int64) & 0xFFFFFFFF).astype(np.uint32)
    hand = set(int(g) for g in hand_geoms)
    others = np.array([g not in hand for g in range(len(u))])
    full = np.uint32(0xFFFFFFFF)
    row_of = {int(g): k for k, g in enumerate(hand_geoms)}

    def required_ok(g, t_mask, a_mask):
        need = expected[row_of[g]] & others
        need[g] = False
        return bool(np.all(((t_mask & a[need]) != 0) | ((a_mask & u[need]) != 0)))

    for g in hand:
        forbid = ~expected[row_of[g]] & others
        forbid[g] = False
        u[g] = np.bitwise_and.reduce(~a[forbid], initial=full)
        a[g] = np.bitwise_and.reduce(~u[forbid], initial=full)
        if not required_ok(g, u[g], a[g]):
            return None
    for palm, thumb in pairs:
        for owner_t, owner_a in ((palm, thumb), (thumb, palm)):
            clash = u[owner_t] & a[owner_a]
            if not clash:
                continue
            if required_ok(owner_a, u[owner_a], a[owner_a] & ~clash):
                a[owner_a] &= ~clash
            elif required_ok(owner_t, u[owner_t] & ~clash, a[owner_t]):
                u[owner_t] &= ~clash
            else:
                return None
    return u.view(np.int32).astype(types.dtype), a.view(np.int32).astype(affinities.dtype)


def _dump_masks(model, names, types, affinities, hand_geoms):
    """Write the imported collision masks next to this module for offline diagnosis."""
    import json
    from pathlib import Path

    path = Path(__file__).with_name("collision_masks_dump.json")
    try:
        path.write_text(json.dumps({
            "names": list(names),
            "contype": [int(v) for v in types],
            "conaffinity": [int(v) for v in affinities],
            "bodyid": [int(v) for v in model.geom_bodyid],
            "hand_geoms": [int(v) for v in hand_geoms],
        }))
        print(f"[SONIC-MJWARP] Collision masks written to {path}", flush=True)
    except OSError as error:
        print(f"[SONIC-MJWARP] Could not write collision mask dump: {error}", flush=True)


def _contact_candidates(model):
    """Geom pairs MuJoCo may test at all: not on one welded body, not parent/child, not excluded."""
    weld = np.asarray(model.body_weldid)
    parent_weld = weld[np.asarray(model.body_parentid)[weld]]
    geom_weld = weld[np.asarray(model.geom_bodyid)]
    possible = geom_weld[:, None] != geom_weld[None, :]
    if not int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT):
        own, parent = geom_weld, parent_weld[geom_weld]
        child_of = (own[:, None] == parent[None, :]) | (parent[:, None] == own[None, :])
        possible &= ~(child_of & (own[:, None] != 0) & (own[None, :] != 0))
    for signature in np.asarray(model.exclude_signature):
        body_a, body_b = int(signature) >> 16, int(signature) & 0xFFFF
        pair = (np.asarray(model.geom_bodyid)[:, None] == body_a) & (np.asarray(model.geom_bodyid)[None, :] == body_b)
        possible &= ~(pair | pair.T)
    return possible


def _shared_color_masks(types, affinities, pairs, possible):
    """Overflow fix: the (1,1) palm joins thumb_1's color; other members of that color collide with all.

    Newton's fallback gives each color c the masks (1<<c, ~(1<<c)) and any
    geom beyond 32 colors (1, 1), which collides with everything. A palm in
    thumb_1's color stops touching thumb_1; any other geom of that color that
    the palm must still touch is moved to (1, 1). The caller verifies that
    no other possible contact changed.
    """
    types, affinities = types.copy(), affinities.copy()
    for palm, thumb in pairs:
        if not _pair_allowed(types, affinities, [palm])[0, thumb]:
            continue
        color = (types[thumb], affinities[thumb])
        members = [g for g in range(len(types)) if (types[g], affinities[g]) == color and g != thumb]
        types[palm], affinities[palm] = color
        for g in members:
            if g != palm and possible[palm, g]:
                types[g] = affinities[g] = 1
    return types, affinities


def _restore_hand_filters(model, names):
    """Restore the USD palm/thumb_1 filters at geom granularity."""
    types = model.geom_contype.copy()
    affinities = model.geom_conaffinity.copy()
    pairs = []
    for side in ("left", "right"):
        palm = next(i for i, name in enumerate(names) if
                    f"/Robot/{side}_wrist_yaw_link/{side}_hand_palm_link_" in name)
        thumb = next(i for i, name in enumerate(names) if
                     f"/Robot/{side}_hand_thumb_1_link/{side}_hand_thumb_1_link_" in name)
        pairs.append((palm, thumb))

    hand_geoms = np.asarray(pairs).ravel()
    everything = np.arange(len(types))
    possible = _contact_candidates(model)
    expected = _pair_allowed(types, affinities, everything) & possible
    for palm, thumb in pairs:
        expected[palm, thumb] = expected[thumb, palm] = False

    def matches(candidate):
        return candidate is not None and np.array_equal(_pair_allowed(*candidate, everything) & possible, expected)

    hand_expected = _pair_allowed(types, affinities, hand_geoms)
    for i, (palm, thumb) in enumerate(pairs):
        hand_expected[2 * i, thumb] = hand_expected[2 * i + 1, palm] = False
    hand_expected[np.arange(len(hand_geoms)), hand_geoms] = False
    method = None
    for method, build in (
        ("reversed-bit", lambda: _reversed_bit_masks(types, affinities, pairs)),
        ("derived", lambda: _derived_masks(types, affinities, pairs, hand_expected, hand_geoms)),
        ("shared-color", lambda: _shared_color_masks(types, affinities, pairs, possible)),
    ):
        candidate = build()
        if matches(candidate):
            break
    else:
        _dump_masks(model, names, types, affinities, hand_geoms)
        actual = _pair_allowed(*(candidate or (types, affinities)), everything) & possible
        bad = [(r, c) for r, c in np.argwhere(actual != expected) if r < c][:8]
        detail = "; ".join(f"{names[r]} vs {names[c]}: expected {expected[r, c]}" for r, c in bad)
        raise RuntimeError("Could not restore the Dex3 filters while retaining other collision pairs: " + detail)
    changed = int(np.count_nonzero((candidate[0] != types) | (candidate[1] != affinities)))
    print(f"[SONIC-MJWARP] Dex3 palm/thumb_1 filters restored ({method} masks, {changed} geoms re-masked; "
          "all other possible contacts unchanged)", flush=True)

    types, affinities = candidate
    model.geom_contype[:] = types
    model.geom_conaffinity[:] = affinities
    model.body_contype[:] = 0
    model.body_conaffinity[:] = 0
    np.bitwise_or.at(model.body_contype, model.geom_bodyid, types)
    np.bitwise_or.at(model.body_conaffinity, model.geom_bodyid, affinities)


# MuJoCo contact dimensionality for the Dex3 palm and finger geoms (SONIC modification).
# condim 3 = normal + 2 tangential friction; 4 adds torsional friction about the contact
# normal (MuJoCo XML reference, geom/condim). A contact takes the larger condim of its two
# geoms when priorities are equal, so finger-block contacts use 4. Torsional coefficient is
# the geom friction[1] already in the model (0.005, MuJoCo default). SONIC_HAND_CONDIM=3 restores.
HAND_CONDIM = int(os.environ.get("SONIC_HAND_CONDIM", "4"))


def _set_hand_condim(model, names):
    if HAND_CONDIM not in (1, 3, 4, 6):
        raise ValueError(f"SONIC_HAND_CONDIM must be 1, 3, 4 or 6, got {HAND_CONDIM}")
    hand = [g for g, name in enumerate(names)
            if "/Robot/" in name and "_hand_" in name.rsplit("/", 1)[-1]
            and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)]
    before = sorted({int(model.geom_condim[g]) for g in hand})
    model.geom_condim[hand] = HAND_CONDIM
    print(f"[SONIC-MJWARP] Dex3 hand geoms condim {before} -> {HAND_CONDIM} ({len(hand)} geoms; "
          f"torsional mu {sorted({round(float(model.geom_friction[g, 1]), 6) for g in hand})})", flush=True)


def _filter_socket_table_contacts(model, names):
    tops = np.array(["/RT758_Fixture/" in name and "/top_" in name for name in names])
    if not tops.any():
        return
    meshes = np.array(["/RT758_" in name and "_socket/" in name for name in names])
    meshes &= model.geom_type == mujoco.mjtGeom.mjGEOM_MESH
    if not meshes.any():
        return

    types = model.geom_contype.copy()
    affinities = model.geom_conaffinity.copy()
    indices = np.arange(model.ngeom)
    allowed = _pair_allowed(types, affinities, indices)
    allowed[np.ix_(tops, meshes)] = False
    allowed[np.ix_(meshes, tops)] = False

    # Tops use bits 2 and 4. Ordinary non-socket shapes keep bit 1
    # and accept bit 2 so that they can still collide with the tops.
    ordinary = (types == 1) & (affinities == 1)
    affinities[ordinary & ~tops & ~meshes] |= 2
    types[tops] = affinities[tops] = 6
    if not np.array_equal(_pair_allowed(types, affinities, indices), allowed):
        raise RuntimeError("RT758 socket/table filter conflicts with the scene collision masks")
    model.geom_contype[:] = types
    model.geom_conaffinity[:] = affinities
    for body in np.unique(model.geom_bodyid):
        owned = model.geom_bodyid == body
        model.body_contype[body] = np.bitwise_or.reduce(types[owned])
        model.body_conaffinity[body] = np.bitwise_or.reduce(affinities[owned])
    print(f"[SONIC-MJWARP] RT758 socket/table filter active: {tops.sum()} tops, "
          f"{meshes.sum()} socket meshes", flush=True)


def restore_cpu_collision_data(model):
    # --hand inspire_ftp (standalone_sim sets SONIC_HAND): Inspire hand geoms instead of Dex3.
    if os.environ.get("SONIC_HAND", "dex3") == "inspire_ftp":
        from .inspire_hand import restore_inspire_cpu_collision_data
        return restore_inspire_cpu_collision_data(model)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
             for geom in range(model.ngeom)]
    _set_hand_condim(model, names)
    # Newton syncs the native inertial frame after compiling the BVH (#3805).
    # RT758 blocks also have a COM offset and rotated principal axes.
    for body in {int(model.geom_bodyid[i]) for i, name in enumerate(names)
                 if "/Object2/" in name or "/RT758_" in name or "/Drill/" in name or "/WallScrew/" in name} - {0}:
        _refit_body_bounds(model, body)
    _restore_hand_filters(model, names)
    _filter_socket_table_contacts(model, names)
