"""Read-only probe: friction/contact values of the compiled CPU MuJoCo model (RT758 scene).

Builds the same environment as standalone_sim (headless, no DDS/XR/cameras), then prints
geom friction for Dex3 hand geoms and RT758 parts/fixture, the actuator force limits of the
hand joints, RT758 body masses, and the solver friction options. Changes no file but --output.

Run inside the container with the simulator stopped:
  cd /workspace/wbc && source scripts/sonic_process_env.sh && \
  python3 -u -m gear_sonic.sonic_xr_pipeline.sonic_isaac_mjwarp.friction_probe --output logs/friction_probe.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace


def _short(name):
    return name.rsplit("/", 1)[-1] if name else name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rt758-root", default="/root/workspace/RT758-RBY1-Assembly")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {}

    from ..sonic_isaac.simulation_lock import acquire_simulator_lock
    with ExitStack() as stack:
        stack.callback(acquire_simulator_lock().close)
        from isaaclab.app import AppLauncher
        from ..sonic_isaac.app_lifetime import AppLifetime
        app = AppLauncher(headless=True, xr=False, device="cpu", enable_cameras=False).app
        stack.push(AppLifetime(app))

        def save(exc_type, exc, tb):
            if exc is not None:
                result["error"] = repr(exc)
            output.write_text(json.dumps(result, indent=2, default=str) + "\n")
            print(f"FRICTION_PROBE_SAVED {output}", flush=True)
            return False
        stack.push(save)

        import mujoco
        import numpy as np
        from .environment import build_environment

        settings = SimpleNamespace(physics_hz=200, record_hz=50, device="cpu", seed=0, record=False,
                                   cpu_mujoco=True, cpu_workers=0, scene="rt758", rt758_root=args.rt758_root)
        env, cfg = build_environment(settings)
        stack.callback(env.close)
        manager = env.sim.physics_manager
        if isinstance(manager, str):
            from isaaclab.utils.string import string_to_callable
            manager = string_to_callable(str(manager))
        m = manager._solver.mj_model

        name = lambda obj, i: mujoco.mj_id2name(m, obj, i) or f"{int(obj)}:{i}"
        body_names = [name(mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
        joint_names = [name(mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]

        def group(body):
            low = body.lower()
            if "hand" in low:
                return "hand"
            if "rt758" in low:
                return "rt758"
            return None

        # 1) geom friction per body (colliding geoms only)
        per_body = defaultdict(list)
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            body = body_names[m.geom_bodyid[g]]
            if group(body) is None:
                continue
            gtype = mujoco.mjtGeom(int(m.geom_type[g])).name.replace("mjGEOM_", "").lower()
            per_body[body].append({
                "geom": name(mujoco.mjtObj.mjOBJ_GEOM, g),
                "friction": [round(float(v), 6) for v in m.geom_friction[g]],
                "priority": int(m.geom_priority[g]), "condim": int(m.geom_condim[g]),
                "solmix": round(float(m.geom_solmix[g]), 6),
                "solref": [round(float(v), 6) for v in m.geom_solref[g]],
                "solimp": [round(float(v), 6) for v in m.geom_solimp[g]],
                "margin": round(float(m.geom_margin[g]), 6), "gap": round(float(m.geom_gap[g]), 6),
                "type": gtype, "size_mm": [round(float(v) * 1000, 2) for v in m.geom_size[g]],
            })
        summary = {}
        for body, geoms in sorted(per_body.items()):
            uniq = sorted({tuple(x["friction"]) for x in geoms})
            summary[body] = {"group": group(body), "n_geoms": len(geoms),
                             "friction_unique": [list(u) for u in uniq],
                             "priority_unique": sorted({x["priority"] for x in geoms}),
                             "solref_unique": sorted({tuple(x["solref"]) for x in geoms}),
                             "solimp_unique": sorted({tuple(x["solimp"]) for x in geoms}),
                             "margin_gap_unique": sorted({(x["margin"], x["gap"]) for x in geoms}),
                             "types": {t: sum(1 for x in geoms if x["type"] == t) for t in sorted({x["type"] for x in geoms})},
                             "geoms": geoms,
                             "condim_unique": sorted({x["condim"] for x in geoms})}
        result["geom_friction_by_body"] = summary

        # 2) hand joint actuator force limits and gains
        hand = {}
        for a in range(m.nu):
            if int(m.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                continue
            j = int(m.actuator_trnid[a, 0])
            if "hand" not in joint_names[j].lower():
                continue
            hand[joint_names[j]] = {
                "actuator": name(mujoco.mjtObj.mjOBJ_ACTUATOR, a),
                "forcelimited": int(m.actuator_forcelimited[a]),
                "forcerange": [round(float(v), 6) for v in m.actuator_forcerange[a]],
                "gainprm0": round(float(m.actuator_gainprm[a, 0]), 6),
                "biasprm012": [round(float(v), 6) for v in m.actuator_biasprm[a, :3]],
            }
        for j in range(m.njnt):
            if "hand" in joint_names[j].lower():
                entry = hand.setdefault(joint_names[j], {})
                entry["jnt_actfrclimited"] = int(m.jnt_actfrclimited[j])
                entry["jnt_actfrcrange"] = [round(float(v), 6) for v in m.jnt_actfrcrange[j]]
        result["hand_joint_force_limits"] = hand

        # 3) RT758 body masses
        result["rt758_body_mass"] = {body_names[b]: round(float(m.body_mass[b]), 6)
                                     for b in range(m.nbody) if group(body_names[b]) == "rt758"}
        result["rt758_body_com_mm"] = {body_names[b]: [round(float(v) * 1000, 2) for v in m.body_ipos[b]]
                                       for b in range(m.nbody) if group(body_names[b]) == "rt758"}

        # 4) solver friction-related options
        result["option"] = {"o_solref": [float(v) for v in m.opt.o_solref], "o_solimp": [float(v) for v in m.opt.o_solimp],
                            "enableflags": int(m.opt.enableflags), "cone": int(m.opt.cone), "cone_name": "elliptic" if int(m.opt.cone) == 1 else "pyramidal",
                            "impratio": float(m.opt.impratio), "noslip_iterations": int(m.opt.noslip_iterations),
                            "timestep": float(m.opt.timestep)}

        # 5) Newton-side shape mu (source values before conversion), when available
        nm = manager.get_model()
        labels = getattr(nm, "shape_label", None) or getattr(nm, "shape_key", None)
        mu = getattr(nm, "shape_material_mu", None)
        if labels is not None and mu is not None:
            mu = mu.numpy() if hasattr(mu, "numpy") else np.asarray(mu)
            newton = defaultdict(set)
            for label, value in zip(labels, mu):
                if group(str(label)) is not None:
                    newton[str(label).rsplit("/", 2)[-2] if "/" in str(label) else str(label)].add(round(float(value), 6))
            result["newton_shape_material_mu"] = {k: sorted(v) for k, v in sorted(newton.items())}

        print("\n===== FRICTION PROBE (CPU MuJoCo, RT758) =====", flush=True)
        print(f"option: cone={result['option']['cone_name']} impratio={result['option']['impratio']} "
              f"noslip_iterations={result['option']['noslip_iterations']} enableflags={result['option']['enableflags']}")
        print("-- geom friction [slide, torsion, roll] by body --")
        for body, info in summary.items():
            print(f"  [{info['group']}] {_short(body):40s} n={info['n_geoms']:3d} "
                  f"friction={info['friction_unique']} priority={info['priority_unique']} condim={info['condim_unique']}")
            print(f"        solref={info['solref_unique']} solimp={info['solimp_unique']} "
                  f"margin/gap={info['margin_gap_unique']} types={info['types']}")
        print("-- hand joint force limits --")
        for joint, info in sorted(hand.items()):
            print(f"  {_short(joint):32s} actuator_forcerange={info.get('forcerange')} "
                  f"limited={info.get('forcelimited')} jnt_actfrcrange={info.get('jnt_actfrcrange')} "
                  f"limited={info.get('jnt_actfrclimited')}")
        print("-- RT758 body mass [kg] --")
        for body, mass in result["rt758_body_mass"].items():
            print(f"  {_short(body):40s} {mass}  com_mm(body frame)={result['rt758_body_com_mm'][body]}")
        if "newton_shape_material_mu" in result:
            print("-- Newton shape_material_mu (before MuJoCo conversion) --")
            for key, values in result["newton_shape_material_mu"].items():
                print(f"  {key:40s} {values}")
        print("===== END =====", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
