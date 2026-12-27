"""Inspire FTP (RH56DFTP) hands on the SONIC G1 for the MuJoCo workcell (--hand inspire_ftp).

Selected only by ``standalone_sim --hand inspire_ftp``; the default Dex3 path is unchanged.

Robot: data/assets/robot_description/urdf/g1/main_teleop_inspire_ftp.urdf, i.e. main_teleop.urdf
with the Dex3 subtree replaced by the Inspire FTP subtree of unitree_ros
g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf (built by build_main_teleop_inspire_ftp.py).

Per hand: 12 revolute joints, 6 actuated (thumb_1, thumb_2, index_1, middle_1, ring_1, little_1)
and 6 URDF <mimic> followers. The URDF importer authors NewtonMimicAPI on each follower and
Newton's MuJoCo solver turns each into a joint equality constraint.

Hand control: the SONIC policy (T3) still sends Dex3 7-DoF hand commands. They are not mapped to
Inspire joints; the published hand state is the neutral 7-DoF zero vector (the same path
IsaacAdapter uses for fixed-finger robots). The 6 actuated joints per hand follow the hand-tracking
retarget stream from T1 (``--inspire-retarget``: ZMQ tcp://127.0.0.1:5558, topic ``inspire_hand``,
gear_sonic/utils/teleop/inspire_retarget.py) with INSPIRE_KP / INSPIRE_KD; a hand with no sample
for RETARGET_TIMEOUT_S is held at INSPIRE_HOLD_Q (open). Followers get no drive.
"""

import os
from pathlib import Path

import numpy as np

from ..sonic_isaac.dds_bridge import BODY_JOINT_NAMES, DDSBridge, map_joint_names
from ..sonic_isaac.actuation_settings import JOINT_GAINS
from ..sonic_isaac.environment import IsaacAdapter, _first, detect_quaternion_order

SIDES = ("left", "right")
FINGER_JOINTS = ("thumb_1", "thumb_2", "thumb_3", "thumb_4", "index_1", "index_2",
                 "middle_1", "middle_2", "ring_1", "ring_2", "little_1", "little_2")
LEADER_JOINTS = ("thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1")
# follower -> (leader, multiplier) exactly as in the URDF <mimic> tags (offset 0 for all).
MIMIC = {"thumb_3": ("thumb_2", 0.8024), "thumb_4": ("thumb_3", 0.9487),
         "index_2": ("index_1", 1.0843), "middle_2": ("middle_1", 1.0843),
         "ring_2": ("ring_1", 1.0843), "little_2": ("little_1", 1.0843)}


def hand_joint_names(side, joints=FINGER_JOINTS):
    return tuple(f"{side}_{joint}_joint" for joint in joints)


INSPIRE_JOINT_NAMES = hand_joint_names("left") + hand_joint_names("right")
INSPIRE_LEADER_NAMES = hand_joint_names("left", LEADER_JOINTS) + hand_joint_names("right", LEADER_JOINTS)
INSPIRE_FOLLOWER_NAMES = tuple(name for name in INSPIRE_JOINT_NAMES if name not in INSPIRE_LEADER_NAMES)

URDF_PATH = (Path(__file__).resolve().parents[2]
             / "data/assets/robot_description/urdf/g1/main_teleop_inspire_ftp.urdf")
USD_FILE_NAME = "main_teleop_inspire_ftp_mjwarp.usd"

# Hand drive values from Isaac Lab v3.0.0 isaaclab_assets/robots/unitree.py G1_INSPIRE_FTP_CFG
# actuators["hands"] (stiffness 10.0, damping 0.2, armature 0.001). Effort limit: URDF <limit effort="10">.
INSPIRE_KP = float(os.environ.get("SONIC_INSPIRE_KP", "10.0"))
INSPIRE_KD = float(os.environ.get("SONIC_INSPIRE_KD", "0.2"))
INSPIRE_EFFORT_LIMIT = 10.0
# Real-hand force cap (default). Inspire RH56DFTP manual: FORCE_SET per DOF 0-3000, unit g of fingertip
# force (the hand stops bending once the measured force reaches it); spec: five-finger grip 30 N.
# Sim equivalent: actuated-joint torque cap = FORCE_SET [g] * g0 * lever, lever = distance from the joint
# axis to the fingertip frame at q = 0 (retarget URDF forward kinematics, same for both hands).
# SONIC_INSPIRE_FORCE_G=off restores the URDF effort limit (10 N m) on every hand joint.
INSPIRE_FORCE_G = os.environ.get("SONIC_INSPIRE_FORCE_G", "3000").strip().lower()
FINGERTIP_LEVER_M = {"thumb_1": .0948, "thumb_2": .0969, "index_1": .0853, "middle_1": .0890,
                     "ring_1": .0853, "little_1": .0752}


def inspire_effort_limits():
    """Joint name -> effort limit [N m]: force-capped leaders, URDF limit for mimic followers."""
    limits = {name: INSPIRE_EFFORT_LIMIT for name in INSPIRE_JOINT_NAMES}
    if INSPIRE_FORCE_G == "off":
        return limits
    force_n = float(INSPIRE_FORCE_G) / 1000.0 * 9.80665
    if not 0.0 < force_n <= 3.0 * 9.80665:
        raise ValueError("SONIC_INSPIRE_FORCE_G must be in (0, 3000] grams or 'off'")
    for side in SIDES:
        for joint, lever in FINGERTIP_LEVER_M.items():
            limits[f"{side}_{joint}_joint"] = force_n * lever
    return limits
# Passive finger joint properties (all 24 hand joints). Default "dex3": the same values the Dex3
# path uses (sonic_demo_g1_env_cfg.py hands actuator, from the official SONIC sim2sim model
# gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_hand.xml class finger_motor):
# armature 0.01, frictionloss 0.1 N*m, damping 0.05 N*m*s/rad (Newton -> MuJoCo dof_armature,
# dof_frictionloss, dof_damping). SONIC_INSPIRE_PASSIVE=isaaclab: Isaac Lab G1_INSPIRE_FTP_CFG
# (armature 0.001, no joint friction).
INSPIRE_PASSIVE = os.environ.get("SONIC_INSPIRE_PASSIVE", "dex3")
if INSPIRE_PASSIVE == "dex3":
    INSPIRE_ARMATURE, INSPIRE_FRICTION, INSPIRE_VISCOUS_FRICTION = 0.01, 0.1, 0.05
elif INSPIRE_PASSIVE == "isaaclab":
    INSPIRE_ARMATURE, INSPIRE_FRICTION, INSPIRE_VISCOUS_FRICTION = 0.001, 0.0, 0.0
else:
    raise ValueError(f"SONIC_INSPIRE_PASSIVE must be dex3 or isaaclab, got {INSPIRE_PASSIVE}")
# Hold pose of the 6 actuated joints: 0 rad = URDF lower limit = open hand.
INSPIRE_HOLD_Q = 0.0
# Optional per-joint hold override while a hand has no retarget samples, e.g.
# SONIC_INSPIRE_HOLD="right_thumb_1=1.1" (set by the GSR hand-held drill). Empty = all joints INSPIRE_HOLD_Q.
# Actuated joint limits from the URDF (<limit lower upper>), LEADER_JOINTS order.
# thumb_1 upper 1.6581 rad = 95 deg: RH56E2 lateral rotation range of thumb 75-170 deg (Inspire selection
# guide; URDF FTP value was 1.1641).
LEADER_LIMITS = {"thumb_1": (0.0, 1.6581), "thumb_2": (0.0, 0.5864), "index_1": (0.0, 1.4381),
                 "middle_1": (0.0, 1.4381), "ring_1": (0.0, 1.4381), "little_1": (0.0, 1.4381)}
RETARGET_ENDPOINT = os.environ.get("SONIC_INSPIRE_ENDPOINT", "tcp://127.0.0.1:5558")
RETARGET_TOPIC = b"inspire_hand"
RETARGET_TIMEOUT_S = float(os.environ.get("SONIC_INSPIRE_TIMEOUT_S", "0.3"))


class InspireRetargetSubscriber:
    """Latest Inspire joint targets from T1 (6 per hand), non-blocking."""

    def __init__(self, endpoint=RETARGET_ENDPOINT):
        import zmq

        self._socket = zmq.Context.instance().socket(zmq.SUB)
        self._socket.setsockopt(zmq.CONFLATE, 1)
        self._socket.setsockopt(zmq.SUBSCRIBE, RETARGET_TOPIC)
        self._socket.connect(endpoint)
        self._zmq = zmq
        self._dds = None
        self.latest = {"left": None, "right": None}
        self.received_at = {"left": 0.0, "right": 0.0}
        self.active = {"left": False, "right": False}
        lower = np.array([LEADER_LIMITS[j][0] for j in LEADER_JOINTS])
        upper = np.array([LEADER_LIMITS[j][1] for j in LEADER_JOINTS])
        self._lower, self._upper = lower, upper
        print(f"[SONIC-INSPIRE] hand retarget subscriber on {endpoint} (timeout {RETARGET_TIMEOUT_S}s; "
              "open-hand hold without samples)", flush=True)

    def poll(self):
        import json
        import time

        self._receive_dds()
        try:
            while True:
                message = self._socket.recv(flags=self._zmq.NOBLOCK)
                payload = json.loads(message[len(RETARGET_TOPIC) + 1:])
                # Sender wall time (T1 and T2 run in the same container): stale queued samples stay stale.
                sent = float(payload.get("t", 0.0))
                for side in SIDES:
                    values = payload.get(side)
                    if values is not None and len(values) == len(LEADER_JOINTS):
                        self.latest[side] = np.clip(np.asarray(values, dtype=np.float64), self._lower, self._upper)
                        self.received_at[side] = sent
        except self._zmq.Again:
            pass
        now = time.time()
        targets = {}
        for side in SIDES:
            fresh = self.latest[side] is not None and now - self.received_at[side] <= RETARGET_TIMEOUT_S
            if fresh != self.active[side]:
                print(f"[SONIC-INSPIRE] {side} hand: {'following hand-tracking retarget' if fresh else 'no retarget samples, holding open'}",
                      flush=True)
                self.active[side] = fresh
            targets[side] = self.latest[side] if fresh else None
        return targets

    def _receive_dds(self):
        if self._dds is None:
            return
        for side, (values, sent) in self._dds.poll().items():
            self.latest[side] = np.clip(np.asarray(values, dtype=np.float64), self._lower, self._upper)
            self.received_at[side] = sent

    def close(self):
        self._socket.close(linger=0)
        if self._dds is not None:
            self._dds.close()


def make_retarget_subscriber():
    """ZMQ from T1 (default) or DDS rt/inspire_hand/ctrl/l|r (SONIC_INSPIRE_TRANSPORT=dds)."""
    if os.environ.get("SONIC_INSPIRE_TRANSPORT", "zmq").strip().lower() == "zmq":
        return InspireRetargetSubscriber()
    from gear_sonic.utils.teleop import inspire_dds

    if not inspire_dds.enabled():
        return InspireRetargetSubscriber()
    subscriber = InspireRetargetSubscriber("inproc://sonic-inspire-dds-unused")
    subscriber._dds = inspire_dds.InspireDDSReader()
    return subscriber


# --------------------------------------------------------------------------- configuration
def configure_inspire_ftp(cfg):
    """Swap the Dex3 robot for the Inspire FTP robot in an MJWarpSonicDemoG1EnvCfg instance."""
    from isaaclab.actuators import ImplicitActuatorCfg

    if not URDF_PATH.is_file():
        raise RuntimeError(f"Inspire FTP robot URDF is missing: {URDF_PATH}")
    spawn = cfg.scene.robot.spawn
    spawn.asset_path = str(URDF_PATH)
    spawn.ros_package_paths = [{"name": "robot_description", "path": str(URDF_PATH.parents[2])}]
    spawn.usd_file_name = USD_FILE_NAME
    spawn.func = spawn_mjwarp_inspire_robot
    cfg.sonic_require_dex3 = False
    cfg.scene.robot.actuators["hands"] = ImplicitActuatorCfg(
        joint_names_expr=list(INSPIRE_JOINT_NAMES),
        joint_effort_limit=inspire_effort_limits(),
        stiffness={name: (INSPIRE_KP if name in INSPIRE_LEADER_NAMES else 0.0) for name in INSPIRE_JOINT_NAMES},
        damping={name: (INSPIRE_KD if name in INSPIRE_LEADER_NAMES else 0.0) for name in INSPIRE_JOINT_NAMES},
        armature=INSPIRE_ARMATURE,
        friction=INSPIRE_FRICTION,
        viscous_friction=INSPIRE_VISCOUS_FRICTION,
    )
    for side in SIDES:
        sensor = getattr(cfg.scene, f"contact_{side}_hand", None)
        if sensor is not None:  # GPU path only; CPU MuJoCo removes the contact sensors
            sensor.prim_path = "{ENV_REGEX_NS}/Robot/" + side + "_(thumb|index|middle|ring|little)_[0-9]"
    print(f"[SONIC-INSPIRE] robot={URDF_PATH.name} usd={USD_FILE_NAME}; hand joints 24 "
          f"(12 actuated, 12 mimic); hold q={INSPIRE_HOLD_Q} kp={INSPIRE_KP} kd={INSPIRE_KD} "
          f"effort={'URDF 10 N m' if INSPIRE_FORCE_G == 'off' else 'fingertip force cap ' + INSPIRE_FORCE_G + ' g'}; "
          f"passive={INSPIRE_PASSIVE} (armature {INSPIRE_ARMATURE}, "
          f"frictionloss {INSPIRE_FRICTION}, damping {INSPIRE_VISCOUS_FRICTION})", flush=True)
    limits = inspire_effort_limits()
    print("[SONIC-INSPIRE] actuated effort limits (N m): "
          + ", ".join(f"{j}={limits['right_' + j + '_joint']:.3f}" for j in LEADER_JOINTS), flush=True)


# --------------------------------------------------------------------------- USD spawn
def _applied_schemas(prim):
    names = set(prim.GetAppliedSchemas())
    listop = prim.GetMetadata("apiSchemas")
    if listop is not None:
        names.update(str(item) for item in listop.GetAddedOrExplicitItems())
    return names


def validate_inspire_mimic(stage):
    """Each follower must carry NewtonMimicAPI pointing at its URDF leader with the URDF multiplier."""
    from pxr import UsdPhysics

    joints = {prim.GetName(): prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
    found = []
    for side in SIDES:
        for follower, (leader, multiplier) in MIMIC.items():
            prim = joints.get(f"{side}_{follower}_joint")
            if prim is None or "NewtonMimicAPI" not in _applied_schemas(prim):
                raise RuntimeError(f"Inspire mimic joint lost in import: {side}_{follower}_joint")
            targets = prim.GetRelationship("newton:mimicJoint").GetTargets()
            coef1 = prim.GetAttribute("newton:mimicCoef1").Get()
            if len(targets) != 1 or targets[0].name != f"{side}_{leader}_joint" or coef1 is None \
                    or not np.isclose(float(coef1), multiplier, atol=1e-6):
                raise RuntimeError(f"Inspire mimic mismatch on {side}_{follower}_joint: "
                                   f"targets={[str(t) for t in targets]} coef1={coef1}")
            found.append(f"{follower}<-{leader}x{multiplier}")
    return found


def filter_inspire_internal_collisions(stage):
    """Exclude only base_link (merged into wrist_yaw_link) vs thumb_2 on each hand.

    Measured with urdf-usd-converter 0.3.2 + Newton 1.6.1 SolverMuJoCo (convex hulls): at every
    sampled thumb pose the base_link hull penetrates thumb_2 (-2.3 to -14.1 mm) and the thumb_2
    force-sensor link (-4.8 to -7.7 mm when flexed). All other contacts are kept.
    """
    from pxr import Usd, UsdPhysics

    root = stage.GetDefaultPrim().GetPath()
    pairs = []
    for side in SIDES:
        wrist = stage.GetPrimAtPath(root.AppendChild(f"{side}_wrist_yaw_link"))
        thumb = stage.GetPrimAtPath(root.AppendChild(f"{side}_thumb_2"))
        if not wrist or not thumb or not wrist.HasAPI(UsdPhysics.RigidBodyAPI) \
                or not thumb.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"Missing {side} wrist_yaw_link/thumb_2 rigid links for Inspire filtering")
        wrist_shapes = [p for p in Usd.PrimRange(wrist) if p.HasAPI(UsdPhysics.CollisionAPI)]
        bases = [p for p in wrist_shapes if p.GetName().startswith(f"{side}_base_link")]
        thumbs = [p for p in Usd.PrimRange(thumb) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not bases or not thumbs:
            raise RuntimeError(f"Unexpected {side} Inspire collision shapes: wrist={[p.GetName() for p in wrist_shapes]}, "
                               f"thumb_2={[p.GetName() for p in thumbs]}")
        for base in bases:
            rel = UsdPhysics.FilteredPairsAPI.Apply(base).CreateFilteredPairsRel()
            for shape in thumbs:
                rel.AddTarget(shape.GetPath())
                pairs.append((str(base.GetPath()), str(shape.GetPath())))
    return pairs


def spawn_mjwarp_inspire_robot(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """spawn_mjwarp_training_robot with the Inspire joint set, mimic check and hand filter."""
    from pxr import Sdf, Usd
    from isaaclab.sim.converters import UrdfConverter
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
    from pxr import UsdPhysics
    from ..sonic_isaac.training_robot import (
        convert_collision_cylinders, flatten_rigid_body_paths, validate_teleop_articulation,
    )

    loader = UrdfConverter(cfg)
    stage = flatten_rigid_body_paths(Usd.Stage.Open(loader.usd_path))
    convert_collision_cylinders(stage)
    validate_teleop_articulation(stage, BODY_JOINT_NAMES + INSPIRE_JOINT_NAMES)
    mimic = validate_inspire_mimic(stage)
    pairs = filter_inspire_internal_collisions(stage)
    for side in SIDES:
        count = sum(1 for prim in stage.Traverse()
                    if prim.GetTypeName() == "Capsule" and f"/{side}_ankle_roll_link/" in str(prim.GetPath()))
        if count != 7:
            raise RuntimeError(f"SONIC training foot collision mismatch: {side} has {count} capsules, expected 7")
    stage.GetRootLayer().Export(loader.usd_path)
    print(f"[SONIC-INSPIRE] G1 Inspire FTP URDF: {len(BODY_JOINT_NAMES) + len(INSPIRE_JOINT_NAMES)} movable joints "
          f"(29 body + 24 hand), {len(BODY_JOINT_NAMES) + len(INSPIRE_JOINT_NAMES) + 1} rigid bodies; "
          f"mimic={mimic}; filtered pairs={len(pairs)}", flush=True)
    usd_cfg = UsdFileCfg(
        usd_path=loader.usd_path,
        rigid_props=cfg.rigid_props,
        articulation_props=cfg.articulation_props,
        collision_props=cfg.collision_props,
        activate_contact_sensors=cfg.activate_contact_sensors,
    )
    prim = spawn_from_usd(prim_path, usd_cfg, translation, orientation, **kwargs)
    # Same correction as configuration.spawn_mjwarp_training_robot.
    enabled = bool(cfg.articulation_props.enabled_self_collisions)
    roots = []
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.ArticulationRootAPI) or child.HasAttribute("newton:selfCollisionEnabled"):
            child.CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(enabled)
            roots.append(str(child.GetPath()))
    if not roots:
        raise RuntimeError("MJWarp trial could not preserve the robot's self-collision setting")
    print(f"[SONIC-INSPIRE] self-collision={enabled} roots={roots}", flush=True)
    return prim


# --------------------------------------------------------------------------- Newton checks
def validate_imported_inspire_collisions(manager, *, cpu_mujoco=False, scene=None):
    """configuration.validate_imported_collisions with the Inspire base_link/thumb_2 exclusions."""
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

    # Newton 1.2 exposes the same exclusion pairs as a sorted-index set.
    filter_contains = getattr(model, "shape_collision_filter_contains", None)
    if filter_contains is None:
        def filter_contains(a, b):
            return (min(a, b), max(a, b)) in model.shape_collision_filter_pairs

    def shapes(body_name, prefix=""):
        return [i for i, owner in enumerate(owners) if owner >= 0
                and model.body_label[owner].endswith("/" + body_name)
                and "/Robot/" in model.body_label[owner]
                and flags[i] & int(ShapeFlags.COLLIDE_SHAPES)
                and (not prefix or model.shape_label[i].rsplit("/", 1)[-1].startswith(prefix))]
    hand_pairs, feet = [], {}
    for side in SIDES:
        bases = shapes(side + "_wrist_yaw_link", side + "_base_link")
        thumbs = shapes(side + "_thumb_2")
        if not bases or not thumbs:
            raise RuntimeError(f"Unexpected imported {side} Inspire base/thumb_2 shapes: {bases}, {thumbs}")
        for a in bases:
            for b in thumbs:
                if not filter_contains(a, b):
                    raise RuntimeError(f"The {side} Inspire base_link/thumb_2 exclusion was lost")
                hand_pairs.append([model.shape_label[a], model.shape_label[b]])
        feet[side] = [i for i in shapes(side + "_ankle_roll_link") if kinds[i] == int(GeoType.CAPSULE)]
        if len(feet[side]) != 7 or any(groups[i] == 0 for i in feet[side]):
            raise RuntimeError(f"The {side} training foot must retain seven active capsules")
    if not any(not filter_contains(a, b) for a in feet["left"] for b in feet["right"]):
        raise RuntimeError("Robot self-collision was disabled during Newton import")
    if cpu_mujoco:
        assert solver.mj_data is not None and str(model.device) == "cpu"
        floor = [i for i, label in enumerate(model.shape_label) if label.endswith("/MuJoCoFloorCollider")]
        if len(floor) != 1 or kinds[floor[0]] != int(GeoType.PLANE) or not (
            flags[floor[0]] & int(ShapeFlags.COLLIDE_SHAPES)
        ):
            raise RuntimeError("CPU MuJoCo floor plane is missing from the collision model")
    mimic = int(model.constraint_mimic_count)
    if scene == "gsr":
        from .gsr_wall_drill.constraints import validate_gsr_mimics
        validate_gsr_mimics(model, solver.mj_model, SIDES, MIMIC)
    elif mimic != 2 * len(MIMIC):
        raise RuntimeError(f"Newton model has {mimic} mimic constraints, expected {2 * len(MIMIC)}")
    if cpu_mujoco and int(solver.mj_model.neq) < mimic:
        raise RuntimeError(f"MuJoCo model has {solver.mj_model.neq} equality constraints, expected >= {mimic}")
    summary = {"gpu_solver": not cpu_mujoco, "capsules_per_foot": {side: len(ids) for side, ids in feet.items()},
               "inspire_hand_exclusions": len(hand_pairs), "mimic_constraints": mimic,
               "self_collision_between_feet": True}
    print("[SONIC-INSPIRE] Imported collision checks=" + str(summary), flush=True)
    return summary


# --------------------------------------------------------------------------- native CPU MuJoCo
def _inspire_hand_geoms(names, side):
    bodies = tuple(f"/Robot/{side}_{joint}/" for joint in FINGER_JOINTS)
    base = (f"/Robot/{side}_wrist_yaw_link/{side}_base_link", f"/Robot/{side}_wrist_yaw_link/{side}_palm_force_sensor")
    return [g for g, name in enumerate(names) if any(b in name for b in bodies) or any(b in name for b in base)]


def _set_inspire_condim(model, names):
    from .native_collisions import HAND_CONDIM

    if HAND_CONDIM not in (1, 3, 4, 6):
        raise ValueError(f"SONIC_HAND_CONDIM must be 1, 3, 4 or 6, got {HAND_CONDIM}")
    hand = [g for side in SIDES for g in _inspire_hand_geoms(names, side)
            if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0]
    before = sorted({int(model.geom_condim[g]) for g in hand})
    model.geom_condim[hand] = HAND_CONDIM
    print(f"[SONIC-INSPIRE] hand geoms condim {before} -> {HAND_CONDIM} ({len(hand)} geoms)", flush=True)


def _shared_color_inspire_masks(types, affinities, side_geoms, possible, expected, matches):
    """Put each hand's base_link + thumb_2 geoms into one existing Newton color (one color per side).

    Newton's fallback gives color c the masks (1<<c, ~(1<<c)): its members do not touch each other.
    When all 32 bits are taken (the container's RT758 scene: 32 colors, the hand geoms are (1, 1)),
    the derived masks have no free bit. A member of the chosen color that must still touch the
    hand geoms is moved to (1, 1). Every candidate is accepted only if all other possible contacts
    stay exactly as imported (``matches``); candidates are tried with the fewest moved geoms first.
    """
    import itertools

    colors = sorted({(int(t), int(a)) for t, a in zip(types, affinities)} - {(1, 1)})
    hand = {g for geoms in side_geoms.values() for g in geoms}

    def build(assignment):
        t, a = types.copy(), affinities.copy()
        moved = 0
        for side, color in assignment.items():
            members = [g for g in range(len(t)) if (int(t[g]), int(a[g])) == color and g not in hand]
            for g in side_geoms[side]:
                t[g], a[g] = color
            for m in members:
                if any(possible[m, h] and expected[m, h] for h in side_geoms[side]):
                    t[m] = a[m] = 1
                    moved += 1
        return moved, (t, a)

    trials = []
    for left, right in itertools.permutations(colors, 2):
        moved, candidate = build({"left": left, "right": right})
        trials.append((moved, left, right, candidate))
    for moved, left, right, candidate in sorted(trials, key=lambda item: item[0]):
        if matches(candidate):
            return f"shared-color left={left} right={right} moved={moved}", candidate
    return "shared-color", None


def restore_inspire_filters(model, names):
    """Re-apply base_link vs thumb_2 exclusions at geom granularity; every other possible pair unchanged."""
    from .native_collisions import _contact_candidates, _derived_masks, _dump_masks, _pair_allowed

    types = model.geom_contype.copy()
    affinities = model.geom_conaffinity.copy()
    pairs, side_geoms = [], {}
    for side in SIDES:
        bases = [g for g, name in enumerate(names) if f"/Robot/{side}_wrist_yaw_link/{side}_base_link" in name]
        thumbs = [g for g, name in enumerate(names) if f"/Robot/{side}_thumb_2/" in name]
        if not bases or not thumbs:
            raise RuntimeError(f"Inspire {side} base_link/thumb_2 geoms not found in native MuJoCo "
                               f"(bases={len(bases)}, thumbs={len(thumbs)})")
        pairs += [(b, t) for b in bases for t in thumbs]
        side_geoms[side] = bases + thumbs
    hand_geoms = np.asarray(sorted({g for pair in pairs for g in pair}))
    row_of = {int(g): k for k, g in enumerate(hand_geoms)}
    everything = np.arange(len(types))
    possible = _contact_candidates(model)
    expected = _pair_allowed(types, affinities, everything) & possible
    for a, b in pairs:
        expected[a, b] = expected[b, a] = False
    hand_expected = _pair_allowed(types, affinities, hand_geoms)
    for a, b in pairs:
        hand_expected[row_of[a], b] = hand_expected[row_of[b], a] = False
    hand_expected[np.arange(len(hand_geoms)), hand_geoms] = False

    if np.array_equal(_pair_allowed(types, affinities, everything) & possible, expected):
        print("[SONIC-INSPIRE] base_link/thumb_2 already excluded in native MuJoCo masks", flush=True)
        return
    def matches(candidate):
        return candidate is not None and np.array_equal(_pair_allowed(*candidate, everything) & possible, expected)

    method = "derived"
    candidate = _derived_masks(types, affinities, pairs, hand_expected, hand_geoms)
    if not matches(candidate):
        method, candidate = _shared_color_inspire_masks(types, affinities, side_geoms, possible, expected, matches)
    if not matches(candidate):
        _dump_masks(model, names, types, affinities, hand_geoms)
        raise RuntimeError("Could not exclude Inspire base_link/thumb_2 while retaining all other collision pairs")
    changed = int(np.count_nonzero((candidate[0] != types) | (candidate[1] != affinities)))
    types, affinities = candidate
    model.geom_contype[:] = types
    model.geom_conaffinity[:] = affinities
    model.body_contype[:] = 0
    model.body_conaffinity[:] = 0
    np.bitwise_or.at(model.body_contype, model.geom_bodyid, types)
    np.bitwise_or.at(model.body_conaffinity, model.geom_bodyid, affinities)
    print(f"[SONIC-INSPIRE] base_link/thumb_2 exclusions restored ({method} masks, {len(pairs)} geom pairs, "
          f"{changed} geoms re-masked; all other possible contacts unchanged)", flush=True)


def restore_inspire_cpu_collision_data(model):
    """native_collisions.restore_cpu_collision_data with the Inspire hand instead of Dex3."""
    import mujoco
    from .native_collisions import _filter_socket_table_contacts, _refit_body_bounds

    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or "" for geom in range(model.ngeom)]
    _set_inspire_condim(model, names)
    for body in {int(model.geom_bodyid[i]) for i, name in enumerate(names)
                 if any(part in name for part in ("/Object2/", "/RT758_", "/Drill/", "/WallScrew/"))} - {0}:
        _refit_body_bounds(model, body)
    restore_inspire_filters(model, names)
    _filter_socket_table_contacts(model, names)


# --------------------------------------------------------------------------- SONIC adapter
class InspireIsaacAdapter(IsaacAdapter):
    """IsaacAdapter for the Inspire robot: body via SONIC DDS, hands held locally."""

    def __init__(self, env, command_timeout=0.25, *, bridge=None, contact_threshold_n=1.0, quaternion_order="auto",
                 require_contact_sensors=True):
        if int(env.num_envs) != 1:
            raise ValueError("SONIC interactive recording supports one Isaac environment")
        self.env = env
        self.robot = env.scene["robot"]
        if quaternion_order not in ("auto", "xyzw", "wxyz"):
            raise ValueError("quaternion_order must be 'auto', 'xyzw', or 'wxyz'")
        self.quaternion_order = detect_quaternion_order(self.robot.data) if quaternion_order == "auto" else quaternion_order
        self.joint_names = tuple(self.robot.joint_names)
        self.body_names = tuple(self.robot.body_names)
        # Only the body is a SONIC DDS group; publish_state then sends the neutral 7-DoF hand state.
        self.indices = {"body": map_joint_names(self.joint_names, BODY_JOINT_NAMES)}
        self.inspire_leaders = map_joint_names(self.joint_names, INSPIRE_LEADER_NAMES)
        self.inspire_followers = map_joint_names(self.joint_names, INSPIRE_FOLLOWER_NAMES)
        covered = set(self.indices["body"]) | set(self.inspire_leaders) | set(self.inspire_followers)
        if covered != set(range(len(self.joint_names))):
            raise RuntimeError("G1 articulation has joints outside the 29-body + 24-Inspire map")
        print(f"[SONIC-INSPIRE] Mapped movable joints: body={len(self.indices['body'])}, "
              f"inspire actuated={len(self.inspire_leaders)}, inspire mimic={len(self.inspire_followers)}", flush=True)
        self.pelvis_index, self.torso_index, *_ = map_joint_names(
            self.body_names, ("pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link")
        )
        self.effort_limits = _first(self.robot.data, "joint_effort_limits", "joint_effort_limits_sim")
        if self.effort_limits.shape != (len(self.joint_names),) or not np.isfinite(self.effort_limits).all() \
                or np.any(self.effort_limits <= 0):
            raise RuntimeError("Simulator must expose positive finite effort limits for every G1 joint")
        self.contact_threshold_n = float(contact_threshold_n)
        if not np.isfinite(self.contact_threshold_n) or self.contact_threshold_n < 0:
            raise ValueError("contact_threshold_n must be finite and nonnegative")
        self.sensor_names = tuple(name for name in env.scene.sensors if name.startswith("contact_"))
        for name in ("contact_left_foot", "contact_right_foot", "contact_left_hand", "contact_right_hand"):
            if require_contact_sensors and name not in self.sensor_names:
                raise RuntimeError(f"Required contact sensor is missing: {name}")
        self.object_names = tuple(env.scene.rigid_objects.keys())
        self.object_quaternion_orders = {
            name: detect_quaternion_order(env.scene.rigid_objects[name].data) if quaternion_order == "auto" else quaternion_order
            for name in self.object_names
        }
        self.hold_gains = {"body": tuple(gain.copy() for gain in JOINT_GAINS)}
        self.bridge = bridge if bridge is not None else DDSBridge(timeout_s=command_timeout)
        self._applied_drive_gains = {"stiffness": None, "damping": None}
        self.perf = None
        self.inspire_retarget = make_retarget_subscriber()
        env.inspire_retarget = self.inspire_retarget  # read-only for scene tasks (GSR hand-held drill release)
        self.hold_override = {}
        for item in filter(None, (part.strip() for part in os.environ.get("SONIC_INSPIRE_HOLD", "").split(","))):
            name, _, value = item.partition("=")
            side, _, joint = name.strip().partition("_")
            if side not in SIDES or joint not in LEADER_LIMITS:
                raise ValueError(f"SONIC_INSPIRE_HOLD entry must be <left|right>_<{'|'.join(LEADER_JOINTS)}>=rad: {item!r}")
            lower, upper = LEADER_LIMITS[joint]
            self.hold_override[(side, self.joint_names.index(f"{side}_{joint}_joint"))] = \
                float(np.clip(float(value), lower, upper))
        if self.hold_override:
            print(f"[SONIC-INSPIRE] hold override (no retarget samples): "
                  f"{ {self.joint_names[i]: v for (_, i), v in self.hold_override.items()} }", flush=True)

    def close(self):
        self.inspire_retarget.close()
        super().close()

    def metadata(self):
        data = super().metadata()
        data["hand_model"] = "inspire_ftp"
        data["inspire"] = {
            "actuated_joint_names": list(INSPIRE_LEADER_NAMES), "mimic_joint_names": list(INSPIRE_FOLLOWER_NAMES),
            "mimic": {f: {"leader": l, "multiplier": m} for f, (l, m) in MIMIC.items()},
            "hold_q": INSPIRE_HOLD_Q, "kp": INSPIRE_KP, "kd": INSPIRE_KD,
            "dds_hand_state": "neutral 7-DoF zeros; Dex3 hand commands from the policy are not applied",
        }
        return data

    def apply_command(self, *args, **kwargs):
        raise NotImplementedError("Inspire hands are supported only on the MJWarp implicit-drive path")

    def apply_implicit_command(self, force_hold=False, *, expected_state_seq=None, command_frame=None):
        """IsaacAdapter.apply_implicit_command plus a local hold for the 12 actuated Inspire joints."""
        import torch

        q, dq = _first(self.robot.data, "joint_pos"), _first(self.robot.data, "joint_vel")
        target_q = q.copy()
        target_dq = np.zeros(len(q), dtype=np.float64)
        stiffness = np.zeros(len(q), dtype=np.float64)
        damping = np.zeros(len(q), dtype=np.float64)
        feedforward = np.zeros(len(q), dtype=np.float64)
        requested = np.zeros(len(q), dtype=np.float64)
        clipped = np.zeros(len(q), dtype=np.float64)
        record = {}
        for group, indices in self.indices.items():
            kp_hold, kd_hold = self.hold_gains[group]
            command = self.bridge.safe_command(
                group, q[indices], hold_kp=kp_hold, hold_kd=kd_hold, force_hold=force_hold,
                **({"expected_state_seq": expected_state_seq, "command_frame": command_frame}
                   if group == "body" and command_frame is not None else {}),
            )
            enabled = np.asarray(command["enabled"], dtype=bool)
            target_q[indices] = np.where(enabled, command["q"], q[indices])
            target_dq[indices] = np.where(enabled, command["dq"], 0.0)
            stiffness[indices] = np.where(enabled, command["kp"], 0.0)
            damping[indices] = np.where(enabled, command["kd"], 0.0)
            feedforward[indices] = np.where(enabled, command["tau"], 0.0)
            raw_torque = (
                feedforward[indices]
                + stiffness[indices] * (target_q[indices] - q[indices])
                + damping[indices] * (target_dq[indices] - dq[indices])
            )
            effort = np.clip(raw_torque, -self.effort_limits[indices], self.effort_limits[indices])
            requested[indices], clipped[indices] = raw_torque, effort
            record[group] = {key: np.asarray(value).copy() for key, value in command.items()}
            record[group]["requested_torque"] = raw_torque
            record[group]["clipped_torque"] = effort

        # Inspire: actuated joints follow the hand-tracking retarget (else held open); mimic followers
        # carry no drive (equality constraint only).
        lead = self.inspire_leaders
        target_q[lead] = INSPIRE_HOLD_Q
        sources = {}
        for k, (side, target) in enumerate(self.inspire_retarget.poll().items()):
            sources[side] = "retarget" if target is not None else "hold"
            if target is not None:
                target_q[lead[k * len(LEADER_JOINTS):(k + 1) * len(LEADER_JOINTS)]] = target
            else:
                for (hold_side, index), value in self.hold_override.items():
                    if hold_side == side:
                        target_q[index] = value
        # Optional lower bounds set by a scene task (GSR hand-held drill start grasp), joint index -> rad.
        for index, value in (getattr(self.env, "inspire_target_floor", None) or {}).items():
            target_q[index] = max(target_q[index], value)
        for index, value in (getattr(self.env, "inspire_target_ceiling", None) or {}).items():
            target_q[index] = min(target_q[index], value)
        stiffness[lead] = INSPIRE_KP
        damping[lead] = INSPIRE_KD
        raw = INSPIRE_KP * (target_q[lead] - q[lead]) - INSPIRE_KD * dq[lead]
        requested[lead] = raw
        clipped[lead] = np.clip(raw, -self.effort_limits[lead], self.effort_limits[lead])
        record["inspire_hands"] = {"actuated_indices": lead.copy(), "target_q": target_q[lead].copy(),
                                   "requested_torque": raw, "source": sources}

        def tensor(value):
            return torch.as_tensor(value, dtype=torch.float32, device=self.env.device).unsqueeze(0)

        position_target = np.asarray(target_q, dtype=np.float32)
        velocity_target = np.asarray(target_dq, dtype=np.float32)
        feedforward_torque = np.asarray(feedforward, dtype=np.float32)
        q_tensor, dq_tensor = tensor(position_target), tensor(velocity_target)
        tau_tensor = tensor(feedforward_torque)
        targets = self.robot.actuators.target_command
        targets.set_position_index(value=q_tensor, full_data=True)
        targets.set_velocity_index(value=dq_tensor, full_data=True)
        targets.set_effort_index(value=tau_tensor, full_data=True)
        self._write_drive_gains(stiffness, damping)
        record["articulation_position_target"] = position_target
        record["articulation_velocity_target"] = velocity_target
        record["articulation_feedforward_torque"] = feedforward_torque
        record["articulation_requested_torque"] = requested
        record["articulation_effort_target"] = clipped
        return record
