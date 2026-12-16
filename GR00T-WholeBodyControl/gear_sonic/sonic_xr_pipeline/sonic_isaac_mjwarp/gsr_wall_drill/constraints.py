"""Check GSR joint couplings once, after importing the G1 + Inspire scene."""
import math
import numpy as np

from .mechanics import LEAD_PER_RAD


def validate_gsr_mimics(model, mj_model, sides, fingers):
    """Newton may store the screw as a mimic or only as a MuJoCo equality."""
    import mujoco

    hands = {(f"{side}_{follower}_joint", f"{side}_{leader}_joint"): ratio
             for side in sides for follower, (leader, ratio) in fingers.items()}
    screw = ("WallScrew/turn", "WallScrew/insertion")
    expected = {**hands, screw: 1.0 / LEAD_PER_RAD}

    def name(label):
        # Native MuJoCo also uses USD paths with '/' replaced by '_'.
        for part in screw:
            if label.endswith((part, part.replace("/", "_"))):
                return part
        return label.rsplit("/", 1)[-1]

    def check(pair, offset, scale, enabled, seen):
        if pair not in expected or pair in seen:
            raise RuntimeError(f"Unexpected or duplicate GSR mimic pair: {pair}")
        if (not enabled or not math.isclose(offset, 0., abs_tol=1e-6)
                or not math.isclose(scale, expected[pair], rel_tol=1e-6, abs_tol=1e-6)):
            raise RuntimeError(f"Invalid GSR mimic {pair}: active={enabled}, offset={offset}, ratio={scale}")
        seen.add(pair)

    count = int(model.constraint_mimic_count)
    if count not in (len(hands), len(expected)):
        raise RuntimeError(f"Expected {len(hands)} Inspire mimics and at most one screw mimic, got {count}")
    seen = set()
    arrays = [getattr(model, "constraint_mimic_" + field).numpy()
              for field in ("joint0", "joint1", "coef0", "coef1", "enabled")]
    for i in range(count):
        a, b, offset, scale, enabled = (arr[i] for arr in arrays)
        check((name(model.joint_label[a]), name(model.joint_label[b])), offset, scale, enabled, seen)
    missing = hands.keys() - seen
    if missing:
        raise RuntimeError(f"Missing Inspire mimic joints: {sorted(missing)}")

    # The physical solve must include the screw exactly once on both backends.
    links = []
    for i in range(mj_model.neq):
        if mj_model.eq_type[i] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        a, b = int(mj_model.eq_obj1id[i]), int(mj_model.eq_obj2id[i])
        pair = tuple(name(mj_model.joint(j).name) if j >= 0 else None for j in (a, b))
        if set(pair).intersection(screw):
            links.append((i, pair))
    if len(links) != 1 or links[0][1] != screw:
        raise RuntimeError(f"Expected one WallScrew turn/insertion equality, got {links}")
    row = links[0][0]
    if not mj_model.eq_active0[row] or not np.allclose(
            mj_model.eq_data[row, :5], [0., expected[screw], 0., 0., 0.], rtol=1e-6, atol=1e-7):
        raise RuntimeError("Inactive screw equality or incorrect screw pitch")
    if mj_model.neq < len(expected):
        raise RuntimeError(f"Incomplete GSR MuJoCo equalities: {mj_model.neq}, expected >= {len(expected)}")
    print(f"[GSR] Inspire mimics={len(hands)}, screw equality=1, Newton mimics={count}", flush=True)
