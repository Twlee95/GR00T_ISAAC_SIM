"""Change the physics backend without editing the existing PhysX scene/config."""

from copy import deepcopy
import os
from pathlib import Path

from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from ..official_task.sonic_demo_g1_env_cfg import SonicDemoG1EnvCfg
from ..sonic_isaac.training_robot import spawn_training_robot
from ..sonic_isaac.ground_contact import spawn_flat_trimesh, spawn_visual_kitchen_floor


def bake_reflected_meshes(stage):
    """Express mirrored mesh transforms with positive scale, at identical world vertices.

    MJWarp rejects the original table mesh's three negative scale components.
    Reflect both the mesh data and its local transform: the two reflections
    cancel in world space. This changes only the trial layer's representation.
    """
    from pxr import Gf, UsdGeom

    baked = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        before_matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        if before_matrix.GetDeterminant() >= 0:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        before = [before_matrix.Transform(Gf.Vec3d(*point)) for point in points]
        reflected = [Gf.Vec3f(-point[0], -point[1], -point[2]) for point in points]
        mesh.GetPointsAttr().Set(reflected)
        normals = mesh.GetNormalsAttr().Get()
        if normals:
            mesh.GetNormalsAttr().Set([Gf.Vec3f(-n[0], -n[1], -n[2]) for n in normals])
        orientation = mesh.GetOrientationAttr().Get()
        mesh.GetOrientationAttr().Set("leftHanded" if orientation == "rightHanded" else "rightHanded")
        UsdGeom.Xformable(prim).AddScaleOp(opSuffix="sonic_mjwarp_reflection").Set(Gf.Vec3f(-1, -1, -1))
        mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(reflected))
        after_matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        error = max(((a - after_matrix.Transform(Gf.Vec3d(*b))).GetLength()
                     for a, b in zip(before, reflected)), default=0.0)
        if error > 1e-6 or after_matrix.GetDeterminant() <= 0:
            raise RuntimeError(f"Reflected mesh world geometry changed: {prim.GetPath()}, error={error}")
        baked.append({"prim": str(prim.GetPath()), "vertices": len(points), "max_world_error_m": error})
    print("[SONIC-MJWARP] Reflected mesh representation baked; world geometry check=" + str(baked), flush=True)
    return baked


def spawn_mjwarp_workcell(prim_path, cfg, translation=None, orientation=None, *, static_table=False, **kwargs):
    """Load an equivalent, composed trial copy of the workcell.

    PhysX skips this absent payload; Newton rejects the entire composed stage.
    A flattened trial layer preserves the composed geometry and resolves the
    existing asset paths without retaining this broken composition arc. Do not
    replace it with a different Part3 asset or write to the source scene USD.
    The live task spawns Part3 separately from the workcell.
    """
    from pxr import Usd

    source = Usd.Stage.Open(cfg.usd_path)
    if source is None:
        raise RuntimeError(f"Cannot open the original workcell: {cfg.usd_path}")
    errors = [str(error) for error in source.GetCompositionErrors()]
    unexpected = [error for error in errors if not (
        "@/root/workspace/saved_usd/pt3.usd@" in error
        and "Could not open asset" in error and "pt3_01" in error)]
    if unexpected:
        raise RuntimeError(f"Unexpected USD errors; refusing to alter the trial scene: {unexpected}")
    filename = "workcell_composed_static.usd" if static_table else "workcell_composed.usd"
    path = Path(f"/tmp/sonic-mjwarp-trial/{filename}")
    path.parent.mkdir(parents=True, exist_ok=True)
    composed = Usd.Stage.Open(source.Flatten())
    bake_reflected_meshes(composed)
    from .table_collision import TABLE_LOWER_M, lower_table

    lowered = lower_table(composed)
    print(f"[SONIC-MJWARP] Table lowered by {TABLE_LOWER_M:.3f} m: top (workcell frame) "
          f"{lowered['top_before']:.4f} -> {lowered['top_after']:.4f}, z scale={lowered['z_scale']:.6f}",
          flush=True)
    if static_table:
        from pxr import UsdPhysics

        from .table_collision import replace_table_frame_collider

        # The workcell table has no motion. CPU MuJoCo otherwise gives this
        # kinematic rigid body a free joint and numerically couples it to the floor.
        table = composed.GetPrimAtPath("/World/model_table_03/E_body_1")
        rigid = UsdPhysics.RigidBodyAPI(table)
        if not rigid or not rigid.GetKinematicEnabledAttr().Get():
            raise RuntimeError("Expected the Part3 workcell's kinematic table")
        table.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if table.HasAPI(UsdPhysics.MassAPI):
            table.RemoveAPI(UsdPhysics.MassAPI)
        replace_table_frame_collider(table.GetParent())

        # Part1 (Part3's future seat) is kinematic too. As a free-joint body its
        # ~86 floor-touching convex pieces each generate plane contacts every
        # step; as a static collider MuJoCo skips Part1-floor/table pairs while
        # the robot and Part3 still collide with it.
        part1 = [prim for prim in composed.Traverse() if prim.GetName() == "Part1_clean"]
        if len(part1) != 1:
            raise RuntimeError(f"Expected one Part1_clean prim in the workcell, found {len(part1)}")
        part1 = part1[0]
        rigid = UsdPhysics.RigidBodyAPI(part1)
        if not rigid or not rigid.GetKinematicEnabledAttr().Get():
            raise RuntimeError(f"Expected a kinematic Part1_clean rigid body at {part1.GetPath()}")
        part1.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if part1.HasAPI(UsdPhysics.MassAPI):
            part1.RemoveAPI(UsdPhysics.MassAPI)
        print(f"[SONIC-MJWARP] Part1 static collider: {part1.GetPath()} (rigid body removed, collision kept)",
              flush=True)
    if not composed.GetRootLayer().Export(str(path)):
        raise RuntimeError("Could not export the separate composed trial workcell")
    copied = deepcopy(cfg)
    copied.usd_path = str(path)
    print(f"[SONIC-MJWARP] Original workcell={cfg.usd_path}; composed trial={path}; "
          f"already-missing payloads={len(errors)}", flush=True)
    return spawn_visual_kitchen_floor(prim_path, copied, translation, orientation, **kwargs)


def spawn_static_workcell(prim_path, cfg, translation=None, orientation=None, **kwargs):
    return spawn_mjwarp_workcell(prim_path, cfg, translation, orientation, static_table=True, **kwargs)


def spawn_mjwarp_training_robot(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Retain the original geometry/filters and explicitly retain self-collision.

    The URDF converter authors newton:selfCollisionEnabled=False even though
    the production PhysX spawn configuration enables self-collision. Newton
    gives that authored attribute priority, so correct it on this process's
    in-memory stage. The generated USD uses a separate trial cache.
    """
    from pxr import Sdf, Usd, UsdPhysics

    prim = spawn_training_robot(prim_path, cfg, translation, orientation, **kwargs)
    enabled = bool(cfg.articulation_props.enabled_self_collisions)
    roots = []
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.ArticulationRootAPI) or child.HasAttribute("newton:selfCollisionEnabled"):
            child.CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(enabled)
            roots.append(str(child.GetPath()))
    if not roots:
        raise RuntimeError("MJWarp trial could not preserve the robot's self-collision setting")
    print(f"[SONIC-MJWARP] self-collision={enabled} roots={roots}; original robot USD preserved", flush=True)
    return prim


# MuJoCo contact options (not set by the course; Isaac Lab defaults are cone="pyramidal",
# impratio=1.0 in isaaclab_newton mjwarp_manager_cfg.py). Isaac Lab "Tune MJWarp": test an
# elliptic cone when a physically valid contact model still slips; impratio changes frictional
# impedance relative to normal. impratio 5 follows the MuJoCo in-hand study (arXiv 2303.12726,
# sec. 3.3); it is a starting value, not tuned here.
# Default = elliptic cone, impratio 5 (grip-oriented); SONIC_MJ_CONE=pyramidal SONIC_MJ_IMPRATIO=1
# give the Isaac Lab defaults.
MJ_CONE = os.environ.get("SONIC_MJ_CONE", "elliptic")
MJ_IMPRATIO = float(os.environ.get("SONIC_MJ_IMPRATIO", "5"))


@configclass
class MJWarpSonicDemoG1EnvCfg(SonicDemoG1EnvCfg):
    """SONIC workcell with Part3 and MuJoCo dynamics."""

    use_part3_layout: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.sim.physics = NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                use_mujoco_cpu=False,
                # The full workcell + 14 active fingers exceeds the default
                # 300-constraint buffer (observed >1,490). Capacity only;
                # this does not change contacts, gains or solver iterations.
                njmax=2048,
                nconmax=2048,
                # MuJoCo-Warp's own collision detection. The planar triangle
                # floor that required Newton's pipeline is no longer a collider:
                # configure_part3_workcell disables it and adds a native plane.
                use_mujoco_contacts=True,
                cone=MJ_CONE,
                impratio=MJ_IMPRATIO,
            ),
            num_substeps=1,
            use_cuda_graph=True,
        )
        self.scene.robot.spawn.usd_dir = str(Path("/tmp/sonic-mjwarp-trial/robot"))
        self.scene.robot.spawn.usd_file_name = "main_teleop_mjwarp.usd"
        self.scene.robot.spawn.func = spawn_mjwarp_training_robot
        self.scene.object = None
        self.scene.object3 = None
        self.scene.object2.spawn.mass_props.mass = 0.5
        if self.use_part3_layout:
            configure_part3_workcell(self)
        else:
            ground = self.scene.ground
            gx, gy, gz = ground.init_state.pos
            ground.init_state.pos = (gx, gy, 0.0)
            ground.spawn.func = spawn_mujoco_floor
            rx, ry, rz = self.scene.robot.init_state.pos
            self.scene.robot.init_state.pos = (rx, ry, rz - gz)


def spawn_mujoco_floor(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Keep the visible floor height and use a native MuJoCo ground plane."""
    from isaaclab.sim.utils import bind_physics_material
    from pxr import UsdGeom, UsdPhysics

    root = spawn_flat_trimesh(prim_path, cfg, translation, orientation, **kwargs)
    mesh = root.GetChild("CollisionMesh")
    UsdPhysics.CollisionAPI(mesh).CreateCollisionEnabledAttr(False)
    plane = UsdGeom.Plane.Define(root.GetStage(), f"{prim_path}/MuJoCoFloorCollider")
    plane.CreateAxisAttr(UsdGeom.Tokens.z)
    plane.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
    bind_physics_material(str(plane.GetPath()), f"{prim_path}/physicsMaterial")
    return root


# MuJoCo sleeping islands (MuJoCo >= 3.4.0; container has 3.12.0): islands whose bodies stay below
# opt.sleep_tolerance are skipped by the solver until something touches them (e.g. blocks resting
# on the table). It is an enable flag (off unless set); island discovery itself is on by default
# (mjDSBL_ISLAND). Preliminary MuJoCo feature. SONIC_MJ_SLEEP=0 turns it off.
MJ_SLEEP = os.environ.get("SONIC_MJ_SLEEP", "1") != "0"
# opt.sleep_tolerance override: SONIC default 3e-3 (3 mm/s; MuJoCo 3.11+ default is 1e-3 = 1 mm/s) so
# blocks that were touched fall asleep again sooner. SONIC_MJ_SLEEP_TOL="" keeps the MuJoCo default.
MJ_SLEEP_TOL = os.environ.get("SONIC_MJ_SLEEP_TOL", "0.003").strip()
# Set by enable_mujoco_sleep() so the perf report can read awake counts (diagnostic only).
_SLEEP_SOLVER = None


def _print_mujoco_options(mj_model):
    """One-time dump of the solver options and model sizes actually in use (diagnostic only)."""
    import mujoco

    opt = mj_model.opt
    def name(enum, value):
        return next((k for k, v in enum.__members__.items() if int(v) == int(value)), str(int(value)))
    fields = []
    for attr in ("timestep", "iterations", "ls_iterations", "tolerance", "ls_tolerance", "impratio",
                 "noslip_iterations", "ccd_iterations", "ccd_tolerance", "sleep_tolerance"):
        if hasattr(opt, attr):
            fields.append(f"{attr}={getattr(opt, attr):g}")
    print("[SONIC-MJWARP] MuJoCo options: "
          f"solver={name(mujoco.mjtSolver, opt.solver)} integrator={name(mujoco.mjtIntegrator, opt.integrator)} "
          f"cone={name(mujoco.mjtCone, opt.cone)} jacobian={name(mujoco.mjtJacobian, opt.jacobian)} "
          + " ".join(fields) + f" enableflags={int(opt.enableflags)} disableflags={int(opt.disableflags)}", flush=True)
    print(f"[SONIC-MJWARP] MuJoCo model: ngeom={mj_model.ngeom} nbody={mj_model.nbody} njnt={mj_model.njnt} "
          f"nv={mj_model.nv} nu={mj_model.nu} neq={mj_model.neq} npair={mj_model.npair} "
          f"nexclude={mj_model.nexclude} ntendon={mj_model.ntendon}", flush=True)


def enable_mujoco_sleep(mj_model, solver=None):
    import mujoco
    import numpy as np

    global _SLEEP_SOLVER
    _SLEEP_SOLVER = solver
    _print_mujoco_options(mj_model)
    policy_names = {int(v): k for k, v in mujoco.mjtSleepPolicy.__members__.items()}
    policies = np.asarray(getattr(mj_model, "tree_sleep_policy", []), dtype=int).ravel()
    counts = {policy_names.get(int(v), str(int(v))): int((policies == v).sum()) for v in np.unique(policies)}
    print(f"[SONIC-MJWARP] MuJoCo sleep policies available: {list(mujoco.mjtSleepPolicy.__members__)}; "
          f"trees={len(policies)} tree_sleep_policy counts={counts}", flush=True)
    if not MJ_SLEEP:
        print(f"[SONIC-MJWARP] MuJoCo sleep: off (SONIC_MJ_SLEEP=0), enableflags={int(mj_model.opt.enableflags)}",
              flush=True)
        return
    mj_model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
    if MJ_SLEEP_TOL:
        mj_model.opt.sleep_tolerance = float(MJ_SLEEP_TOL)
    print(f"[SONIC-MJWARP] MuJoCo sleep: on (mjENBL_SLEEP), enableflags={int(mj_model.opt.enableflags)}, "
          f"sleep_tolerance={float(mj_model.opt.sleep_tolerance):g}"
          f"{' (SONIC_MJ_SLEEP_TOL)' if MJ_SLEEP_TOL else ' (default)'}, island disabled="
          f"{bool(int(mj_model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_ISLAND))}, "
          f"mujoco {mujoco.__version__}", flush=True)


def mujoco_sleep_status():
    """One-line awake/asleep summary of the CPU MuJoCo data (None when unavailable)."""
    solver = _SLEEP_SOLVER
    data = getattr(solver, "mj_data", None) if solver is not None else None
    model = getattr(solver, "mj_model", None) if solver is not None else None
    if data is None or model is None:
        return None
    ntree = int(getattr(model, "ntree", len(getattr(model, "tree_sleep_policy", []))))
    line = (f"MuJoCo sleep now: trees awake {int(data.ntree_awake)}/{ntree}, "
            f"bodies awake {int(data.nbody_awake)}/{int(model.nbody)}, dofs awake {int(data.nv_awake)}/{int(model.nv)}")
    if os.environ.get("SONIC_MJ_SLEEP_BLOCKS", "0") == "1":
        try:
            line += "\n" + _mujoco_block_status(model, data)
        except Exception as exc:  # diagnostic only
            line += f"\n[SONIC-PERF]   block status unavailable: {exc}"
    return line


def _mujoco_block_status(model, data):
    """Per free single-body tree (the blocks): awake flag, speed, current contact partners.

    Fields (MuJoCo API reference): mjData.tree_awake (0 asleep, 1 awake), mjModel.body_treeid,
    tree_bodynum, tree_dofadr; free-joint qvel = linear (world frame) then angular (body frame).
    """
    import numpy as np

    def name(body_id):
        return model.body(int(body_id)).name or f"body{int(body_id)}"

    tree_awake = np.asarray(data.tree_awake).ravel()
    partners = {}
    ncon = int(data.ncon)
    contacts = data.contact
    if hasattr(contacts, "geom1"):
        g1 = np.asarray(contacts.geom1).ravel()[:ncon]
        g2 = np.asarray(contacts.geom2).ravel()[:ncon]
    else:
        geoms = np.asarray(contacts.geom).reshape(-1, 2)[:ncon]
        g1, g2 = geoms[:, 0], geoms[:, 1]
    for i in range(ncon):
        b1 = int(model.geom_bodyid[int(g1[i])])
        b2 = int(model.geom_bodyid[int(g2[i])])
        partners.setdefault(b1, set()).add(b2)
        partners.setdefault(b2, set()).add(b1)
    rows = []
    for tree in range(int(model.ntree)):
        if int(model.tree_bodynum[tree]) != 1:
            continue  # robot tree (many bodies)
        body = int(model.tree_bodyadr[tree])
        dof = int(model.tree_dofadr[tree])
        if int(model.tree_dofnum[tree]) != 6:
            continue
        qv = np.asarray(data.qvel[dof:dof + 6], dtype=float)
        lin_mm_s = 1000.0 * float(np.linalg.norm(qv[:3]))
        ang_deg_s = float(np.degrees(np.linalg.norm(qv[3:])))
        max_abs = float(np.max(np.abs(qv)))
        touching = ",".join(sorted(name(b) for b in partners.get(body, ()))) or "-"
        state = "AWAKE " if int(tree_awake[tree]) else "asleep"
        rows.append(f"[SONIC-PERF]   {state} {name(body)}: lin {lin_mm_s:.2f} mm/s, ang {ang_deg_s:.2f} deg/s, "
                    f"max|qvel| {max_abs:.4f}, contacts [{touching}]")
    return "\n".join(rows) if rows else "[SONIC-PERF]   no free single-body trees"


def configure_mujoco_cpu(cfg):
    """Use native CPU dynamics for the same SONIC workcell."""
    from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager

    from .native_collisions import restore_cpu_collision_data

    class NewtonMuJoCoCpuManager(NewtonMJWarpManager):
        @classmethod
        def _create_solver(cls, model, solver_cfg):
            solver = super()._create_solver(model, solver_cfg)
            restore_cpu_collision_data(solver.mj_model)
            enable_mujoco_sleep(solver.mj_model, solver)
            return solver

        @classmethod
        def _initialize_contacts(cls):
            # Native MuJoCo owns contacts in MjData. Newton's CPU solver
            # does not implement the contact sensor buffer API.
            if cls._report_contacts:
                raise RuntimeError("MuJoCo CPU trial does not support Newton contact sensors")

    cfg.sim.physics = NewtonCfg(
        solver_cfg=cfg.sim.physics.solver_cfg.replace(
            class_type=NewtonMuJoCoCpuManager, use_mujoco_cpu=True, use_mujoco_contacts=True,
            cone=MJ_CONE, impratio=MJ_IMPRATIO,
        ),
        num_substeps=1,
        use_cuda_graph=False,
    )
    for name in ("contact_left_foot", "contact_right_foot", "contact_left_hand", "contact_right_hand"):
        setattr(cfg.scene, name, None)
    print(f"[SONIC-MJWARP] contact options: cone={MJ_CONE} impratio={MJ_IMPRATIO:g}", flush=True)


# Part3 moves this far toward G1 (-Y) on the tabletop; G1's start position is unchanged.
PART3_PULL_TOWARD_ROBOT_M = 0.05


def configure_part3_workcell(cfg):
    """Set the MuJoCo workcell's collision shapes and initial poses."""
    from .part3_collision import PART3_BASE_Z_MM, PART3_CAD_METERS_PER_UNIT, spawn_part3
    from .table_collision import tabletop_height

    cfg.scene.ground.spawn.func = spawn_mujoco_floor
    cfg.scene.kitchen.spawn.func = spawn_static_workcell
    cfg.scene.object2.spawn.func = spawn_part3
    part3_scale = (PART3_CAD_METERS_PER_UNIT * 1.15,) * 3
    cfg.scene.object2.spawn.scale = part3_scale
    # Move the visible and physical floor to z=0 with the workcell and G1.
    ground_x, ground_y, old_ground_z = cfg.scene.ground.init_state.pos
    cfg.scene.ground.init_state.pos = (ground_x, ground_y, 0.0)
    for asset in (cfg.scene.kitchen, cfg.scene.robot):
        x, y, z = asset.init_state.pos
        asset.init_state.pos = (x, y, z - old_ground_z)
    # Leave the same small drop above the saved tabletop at every startup.
    table_z = tabletop_height(cfg.scene.kitchen)
    body_pos = cfg.scene.object2.init_state.pos
    body_height = table_z + PART3_BASE_Z_MM * part3_scale[2] + 0.0038
    cfg.scene.object2.init_state.pos = (body_pos[0], body_pos[1] - PART3_PULL_TOWARD_ROBOT_M, body_height)
    # Start G1 facing Part3 along +Y, 50 cm from Part3's original center.
    robot_z = cfg.scene.robot.init_state.pos[2]
    cfg.scene.robot.init_state.pos = (body_pos[0], body_pos[1] - 0.50, robot_z)


def require_mjwarp_backend(env, *, cpu_mujoco=False):
    """Require the selected solver and preserve one manual tick per call."""
    from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
    from isaaclab.utils.string import string_to_callable

    manager = env.sim.physics_manager
    # GA exposes a class manager, often wrapped in a lazy ResolvableString.
    if isinstance(manager, str):
        manager = string_to_callable(str(manager))
    if not isinstance(manager, type) or not issubclass(manager, NewtonMJWarpManager):
        raise RuntimeError(f"Expected NewtonMJWarpManager, got {manager!r}")
    if env.sim.cfg.physics.solver_cfg.use_mujoco_cpu != cpu_mujoco:
        raise RuntimeError("Newton solver does not match the requested CPU/GPU mode")
    # The standalone runner already calls sim.step four times per 20ms frame.
    # Do not let Newton's optional internal actuator graph decimate again.
    manager.set_decimation(1)
    solver_name = "CPU MuJoCo" if cpu_mujoco else "GPU MuJoCo-Warp"
    print(f"[SONIC-MJWARP] configured {solver_name}; one physics tick per sim.step; "
          "same RTX renderer and SONIC DDS adapter", flush=True)
    return manager


def validate_imported_collisions(manager, *, cpu_mujoco=False):
    """Check the instantiated solver and collision model."""
    from newton import GeoType, ShapeFlags
    from newton.solvers import SolverMuJoCo

    solver = manager._solver
    if not isinstance(solver, SolverMuJoCo) or solver.use_mujoco_cpu != cpu_mujoco:
        raise RuntimeError("The trial did not create the requested MuJoCo solver")
    if not cpu_mujoco and (solver.mjw_model is None or solver.mjw_data is None):
        raise RuntimeError("MuJoCo-Warp GPU model/data is missing")
    model = manager.get_model()
    owners, flags = model.shape_body.numpy(), model.shape_flags.numpy()
    groups, kinds = model.shape_collision_group.numpy(), model.shape_type.numpy()
    def shapes(body_name, prefix=""):
        return [i for i, owner in enumerate(owners) if owner >= 0
                and model.body_label[owner].endswith("/" + body_name)
                and "/Robot/" in model.body_label[owner]
                and flags[i] & int(ShapeFlags.COLLIDE_SHAPES)
                and (not prefix or model.shape_label[i].rsplit("/", 1)[-1].startswith(prefix))]
    hand_pairs, feet = [], {}
    for side in ("left", "right"):
        palms = shapes(side + "_wrist_yaw_link", side + "_hand_palm_link")
        thumbs = shapes(side + "_hand_thumb_1_link")
        if len(palms) != 1 or len(thumbs) != 1:
            raise RuntimeError(f"Unexpected imported {side} palm/thumb collision shapes: {palms}, {thumbs}")
        a, b = palms[0], thumbs[0]
        if not model.shape_collision_filter_contains(a, b):
            raise RuntimeError(f"The {side} palm/thumb assembly exclusion was lost")
        hand_pairs.append([model.shape_label[a], model.shape_label[b]])
        feet[side] = [i for i in shapes(side + "_ankle_roll_link") if kinds[i] == int(GeoType.CAPSULE)]
        if len(feet[side]) != 7 or any(groups[i] == 0 for i in feet[side]):
            raise RuntimeError(f"The {side} training foot must retain seven active capsules")
    if not any(not model.shape_collision_filter_contains(a, b) for a in feet["left"] for b in feet["right"]):
        raise RuntimeError("Robot self-collision was disabled during Newton import")
    if cpu_mujoco:
        assert solver.mj_data is not None and str(model.device) == "cpu"
        floor = [i for i, label in enumerate(model.shape_label) if label.endswith("/MuJoCoFloorCollider")]
        if len(floor) != 1 or kinds[floor[0]] != int(GeoType.PLANE) or not (
            flags[floor[0]] & int(ShapeFlags.COLLIDE_SHAPES)
        ):
            raise RuntimeError("CPU MuJoCo floor plane is missing from the collision model")
    summary = {"gpu_solver": not cpu_mujoco, "capsules_per_foot": {side: len(ids) for side, ids in feet.items()},
               "hand_exclusions": hand_pairs, "self_collision_between_feet": True}
    print("[SONIC-MJWARP] Imported collision checks=" + str(summary), flush=True)
    return summary
