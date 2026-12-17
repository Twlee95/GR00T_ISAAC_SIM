"""G1 workcell. All poses in this module use the current SONIC XYZW convention."""
from pathlib import Path
import math
import os
import numpy as np
from scipy.spatial.transform import Rotation
from . import mechanics as m

ASSETS = Path(__file__).with_name("assets")
WORLD_FROM_TASK = Rotation.from_quat(m.YAW90).as_matrix()

def motor_settings():
    gear = int(os.environ.get("SONIC_GSR_GEAR", "1"))
    profile = os.environ.get("SONIC_GSR_PROFILE", "soft")
    if gear not in m.motor.NO_LOAD_RPM or profile not in m.motor.RATED_NM:
        raise ValueError("SONIC_GSR_GEAR must be 1/2 and SONIC_GSR_PROFILE soft/hard")
    return gear, profile

# SONIC_GSR_DRILL_SUPPORT: "table" (default) = desk (assets/fixture_table.usdc, built by
# assets/make_fixture_table.py; holster prims deactivated) with the drill lying on its side;
# "holster" = original fixture.usdc with the drill upright in the holster.
# The drill without a battery cannot stand on its grip: its CoM (x about -0.032 m in the drill frame)
# lies ahead of the grip base (x -0.090..-0.038 m), so on the desk it lies on its +y side
# (rotated -90 deg about its x axis): bit toward the wall (+X), grip toward the robot's right (-Y).
DESK_TOP_Z = .832  # fixture.usdc /Asset/Stand top (.732) + .10 m; must match make_fixture_table.py TOP_Z
DESK_DRILL = np.array([.27, -.30, DESK_TOP_Z + .0253 + .002])  # .0253 = lowest collider below the
                                                                 # drill origin after the rotation, 2 mm drop
DESK_DRILL_LOCAL = Rotation.from_euler("x", -90, degrees=True)

# "hand" (default): the drill starts in the right hand (assets/fixture_bare.usdc: no holster, no desk).
# Each physics substep DrillTask.tick() writes the drill root pose = right_wrist_yaw_link pose * HAND_DRILL
# (zero root velocity); the spindle and trigger joints stay simulated, so the index finger presses the
# trigger and the bit turns the screw. Offset from hull distances (coal) on main_teleop_inspire_ftp.urdf
# and drill.usdc: grip centre (drill frame -0.057, -0.002, -0.095) at wrist (0.180, 0.040, -0.005), drill
# axes = wrist axes (bit along the fingers, motor on the index side): open hand 1.9 mm from the drill,
# index pad on the trigger from index_1 ~0.9 rad, thumb clear at thumb_1 1.1 / thumb_2 0 (13.1 mm).
# Physical grasp start: first finger contact with the drill hulls at that offset (coal, 0.01 rad steps):
# index_1 0.55 (trigger face 3), middle_1 0.80, ring_1 0.90, little_1 0.91 (grip) at the z .090 offset. Hold pose without hand-tracking samples (SONIC_INSPIRE_HOLD) = GRASP_HOLD below. The wrist attachment stays on until the right
# hand follows hand tracking with middle/ring/little at or past their contact angles for RELEASE_TICKS
# substeps; then the drill is held by finger contact only (reset re-attaches it).
# Wood planks, pilot hole and screw 15 cm lower (than the original fixture) in the generated fixtures (fixture_bare/fixture_table,
# make_fixture_table.py WALL_RAISE). The original fixture.usdc (holster) is unchanged.
WALL_RAISE_M = -.15
# Whole wall fixture (planks, posts, pilot hole, holster/desk) and the screw moved this far to the robot's
# right (world +X; the G1 faces +Y). SONIC_GSR_WALL_RIGHT_M overrides it (m, negative = left).
WALL_RIGHT_M = float(os.environ.get("SONIC_GSR_WALL_RIGHT_M", "-0.11"))  # 11 cm to the robot left
HAND_LINK = "right_wrist_yaw_link"
HAND_DRILL = np.array([.237, .042, .090])  # drill origin in the wrist frame (m); 5 mm down the drill axis
                                           # (toward the grip base) from the first fit at z .095
HAND_DRILL_ROT = Rotation.identity()
GRASP_CONTACT = {"index_1": .55, "middle_1": .80, "ring_1": .90, "little_1": .91}
GRASP_CLEARANCE = .01  # rad before first contact: the start pose touches the grip without penetrating it
# Initial grasp = middle/ring/little and the thumb resting on the grip (no squeeze while the drill is
# attached, because a target past contact pushes the fingers into the attached drill). Index open
# (0: 16.4 mm from the trigger). Thumb wrapped onto the grip between the middle and ring fingers:
# thumb_1 1.6581 (upper limit) / thumb_2 0.19 -> thumb_3 0.53 mm from c_grip_2 at wrist-frame z 7.3 mm
# (middle/ring knuckles at z 17.0 / -4.5 mm); grid search 0.02 rad x 0.01 rad. Whole right arm/hand vs
# drill at the hold pose: no penetration (closest little_2 0.04 mm, middle_2 0.34 mm, thumb_3 0.53 mm).
GRASP_FINGERS = ("middle_1", "ring_1", "little_1")
GRASP_HOLD = {"thumb_1": 1.6581, "thumb_2": 0.19, "index_1": 0.0,
              **{k: GRASP_CONTACT[k] - GRASP_CLEARANCE for k in GRASP_FINGERS}}
# While attached, right thumb_1/middle/ring/little targets are held at the grasp pose (floor) and
# middle/ring/little also capped there (ceiling), so the start grasp neither opens nor digs in until the
# operator closes middle/ring/little; released -> operator input only.
GRASP_FLOOR = ("thumb_1", "thumb_2", *GRASP_FINGERS)
GRASP_CEILING = ("thumb_2", *GRASP_FINGERS)
# URDF <mimic> followers (inspire_hand.MIMIC), written with the leaders at reset.
GRASP_MIMIC = {"thumb_3": ("thumb_2", .8024), "thumb_4": ("thumb_3", .9487), "index_2": ("index_1", 1.0843),
               "middle_2": ("middle_1", 1.0843), "ring_2": ("ring_1", 1.0843), "little_2": ("little_1", 1.0843)}
RELEASE_FINGERS = {3: "middle_1", 4: "ring_1", 5: "little_1"}  # inspire_hand.LEADER_JOINTS index -> joint
RELEASE_TICKS = 20  # 0.1 s at 200 Hz physics
# SONIC_GSR_TRIGGER_CAP=<rad> (default off): once the trigger reaches full stroke, cap the right index_1
# target at (its angle at that moment + this margin) so the finger stops pushing past the trigger
# (fingertip force up to ~29 N at the 3000 g cap vs trigger spring <= 2.9 N). Cleared below 80 % stroke.
_TRIGGER_CAP_ENV = os.environ.get("SONIC_GSR_TRIGGER_CAP", "").strip()
TRIGGER_CAP = float(_TRIGGER_CAP_ENV) if _TRIGGER_CAP_ENV else None

def drill_support():
    support = os.environ.get("SONIC_GSR_DRILL_SUPPORT", "hand").strip().lower()
    if support not in ("hand", "table", "holster"):
        raise ValueError("SONIC_GSR_DRILL_SUPPORT must be hand, table or holster")
    return support

def configure(cfg):
    from isaaclab import sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    cfg.sim.physics.solver_cfg.integrator = "implicitfast"
    for slot in ("kitchen", "object", "object2", "object3", "packing_table"):
        setattr(cfg.scene, slot, None)
    # G1 faces world +Y. Its right is world +X. Move only the robot base.
    robot_z = cfg.scene.robot.init_state.pos[2]
    forward_m = float(os.environ.get("SONIC_RT758_ROBOT_FORWARD_M", "0"))
    right_m = float(os.environ.get("SONIC_RT758_ROBOT_RIGHT_M", "0"))
    if not (math.isfinite(forward_m) and math.isfinite(right_m)):
        raise ValueError("GSR robot start offsets must be finite distances in meters")
    cfg.scene.robot.init_state.pos = (right_m, forward_m, robot_z)
    cfg.scene.robot.init_state.rot = m.YAW90
    print(f"[GSR] G1 start: right={right_m:+.3f} m, forward={forward_m:+.3f} m", flush=True)
    if not math.isfinite(WALL_RIGHT_M):
        raise ValueError("SONIC_GSR_WALL_RIGHT_M must be a finite distance in meters")
    wall_shift = np.array([WALL_RIGHT_M, 0., 0.])  # world frame
    def pose(pos):
        return ArticulationCfg.InitialStateCfg(pos=tuple(WORLD_FROM_TASK @ pos + wall_shift),rot=m.YAW90)
    def usd(name):
        return sim_utils.UsdFileCfg(usd_path=str(ASSETS / name))
    # The SONIC container and the standalone Isaac Lab install use different field names.
    effort_field = ("joint_effort_limit" if "joint_effort_limit" in ImplicitActuatorCfg.__dataclass_fields__
                    else "effort_limit_sim")
    def actuator(joint, kp, kd, limit):
        return ImplicitActuatorCfg(joint_names_expr=[joint],stiffness=kp,damping=kd,**{effort_field: limit})
    support = drill_support()
    if support == "hand":
        # Spawn pose is replaced by the wrist-relative pose in DrillTask.reset() before Play.
        fixture, drill_state = "fixture_bare.usdc", pose(m.HOLSTER)
        os.environ.setdefault("SONIC_INSPIRE_HOLD", ",".join(f"right_{k}={v:.2f}" for k, v in GRASP_HOLD.items()))
    elif support == "table":
        fixture, drill_state = "fixture_table.usdc", ArticulationCfg.InitialStateCfg(
            pos=tuple(WORLD_FROM_TASK @ DESK_DRILL + wall_shift),
            rot=tuple((Rotation.from_quat(m.YAW90) * DESK_DRILL_LOCAL).as_quat()))
    else:
        fixture, drill_state = "fixture.usdc", pose(m.HOLSTER)
    wall_raise = 0. if support == "holster" else WALL_RAISE_M
    print(f"[GSR] drill support={support} ({fixture}); wood planks + screw moved {wall_raise * 100:+.0f} cm vertically, "
          f"{WALL_RIGHT_M * 100:+.1f} cm to the robot right", flush=True)
    cfg.scene.wall_fixture = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/WallFixture",spawn=usd(fixture),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(wall_shift),rot=m.YAW90))
    # M30: drill_m30.usdc / screw_m30.usdc from assets/make_screw_m30.py (22 mm hex bit, M30 head/shank).
    drill_usd, screw_usd = ("drill_m30.usdc", "screw_m30.usdc") if m.SCREW == "m30" else ("drill.usdc", "screw.usdc")
    print(f"[GSR] screw {m.SCREW.upper()}: {screw_usd} + {drill_usd} (hex {m.FLATS * 1000:.1f} mm, pitch "
          f"{m.PITCH * 1000:.1f} mm, head {m.HEAD_DIAMETER * 1000:.0f} x {m.HEAD_LENGTH * 1000:.0f} mm)", flush=True)
    cfg.scene.drill = ArticulationCfg(prim_path="{ENV_REGEX_NS}/Drill",spawn=usd(drill_usd),
        init_state=drill_state,actuators={"motor":actuator("spindle_joint",0.,*m.motor.drive(*motor_settings())),
        "trigger_spring":actuator("trigger_joint",520.,.7,4.)})
    cfg.scene.wall_screw = ArticulationCfg(prim_path="{ENV_REGEX_NS}/WallScrew",spawn=usd(screw_usd),
        init_state=pose(m.START_FACE + np.array([0., 0., wall_raise])),actuators={})

def _keyword_call(setter, name, value):
    """Call an Isaac Lab *_index writer with its data keyword; fail with the real signature otherwise."""
    import inspect
    params = inspect.signature(setter).parameters
    if name not in params:
        raise TypeError(f"{setter.__qualname__}{inspect.signature(setter)} has no '{name}' argument")
    setter(**{name: value})

class DrillTask:
    """Read actual articulated states once per physics step. Single G1 environment."""
    def __init__(self,env):
        import torch
        self.drill = env.scene["drill"]
        self.screw = env.scene["wall_screw"]
        self.trigger = self.drill.joint_names.index("trigger_joint")
        self.motor = self.drill.joint_names.index("spindle_joint")
        self.turn = self.screw.joint_names.index("turn")
        self.slide = self.screw.joint_names.index("insertion")
        names = list(self.screw.joint_names)
        # Grid joints (screw_m30.usdc offset_y / offset_z), position per episode: mechanics.SCREW_GRID_M.
        self.grid = [names.index(n) for n in ("offset_y", "offset_z")] if "offset_y" in names else []
        self.speed_buf = torch.zeros((1, len(self.drill.joint_names)), device=env.device)
        self.drill_command = getattr(self.drill.actuators, "target_command", None)
        self.gear, profile = motor_settings()
        self.profile = profile
        manager = env.sim.physics_manager
        if isinstance(manager, str):
            from isaaclab.utils.string import string_to_callable
            manager = string_to_callable(manager)
        self.wood = m.ScrewResistance(manager._solver.mj_model)
        self.held = drill_support() == "hand"
        self.attached = self.held
        self.env = env
        self.closed_ticks = 0
        if self.held:
            from ...sonic_isaac.environment import detect_quaternion_order
            self.robot = env.scene["robot"]
            self.hand_body = list(self.robot.body_names).index(HAND_LINK)
            self.robot_order = detect_quaternion_order(self.robot.data)
            self.drill_order = detect_quaternion_order(self.drill.data)
            self.env_ids = torch.arange(1, dtype=torch.long, device=env.device)
            self.zero_vel = torch.zeros((1, 6), dtype=torch.float32, device=env.device)
            self.device = env.device
            names = list(self.robot.joint_names)
            self.grasp_q = dict(GRASP_HOLD)
            for follower, (leader, k) in GRASP_MIMIC.items():
                self.grasp_q[follower] = k * self.grasp_q.get(leader, 0.0)
            self.grasp_index = {names.index(f"right_{j}_joint"): v for j, v in self.grasp_q.items()}
            self.grasp_floor = {names.index(f"right_{j}_joint"): GRASP_HOLD[j] for j in GRASP_FLOOR}
            self.grasp_ceiling = {names.index(f"right_{j}_joint"): GRASP_HOLD[j] for j in GRASP_CEILING}
            print(f"[GSR] drill held in {HAND_LINK}: offset {HAND_DRILL.tolist()} m, "
                  f"quaternion order robot={self.robot_order} drill={self.drill_order}", flush=True)
        from . import contact_trim
        if contact_trim.enabled():  # SONIC_GSR_CONTACT_TRIM=1; default off keeps every contact
            contact_trim.apply(manager._solver.mj_model)
        self.cap = m.motor.drive(self.gear,profile)[1]
        lo, hi = (m.THREAD_NM_RANGE or ((min(m.THREAD_NM_LEVELS), max(m.THREAD_NM_LEVELS))
                                        if m.THREAD_NM_LEVELS else (m.THREAD_FRICTION, m.THREAD_FRICTION)))
        mode = ("levels " + "/".join(f"{v:g}" for v in m.THREAD_NM_LEVELS) + ", fewest recorded first"
                if m.THREAD_NM_LEVELS else "random per episode" if m.THREAD_NM_RANGE else "fixed")
        print(f"[GSR] GSB gear {self.gear}, {m.motor.NO_LOAD_RPM[self.gear]:g} rpm, "
              f"{profile} drive cap {self.cap:.3f} Nm, passive resistance T0 "
              f"{lo:.3f}..{hi:.3f} Nm ({mode}) "
              f"-> {m.thread_friction(m.TRAVEL, hi):.3f} Nm at seating", flush=True)
        need = m.thread_friction(m.TRAVEL - .0002, hi)  # seated() depth threshold
        if need >= self.cap or m.thread_friction(m.TRAVEL, lo) <= self.cap:
            print(f"[GSR] WARNING: T0 {hi:.3f} needs {need:.3f} Nm at 14.8 mm (cap {self.cap:.3f}); "
                  f"seat {m.thread_friction(m.TRAVEL, lo):.3f} Nm should exceed the cap", flush=True)
        self.reset()

    def hold_drill(self):
        """Drill root pose <- right wrist pose * HAND_DRILL, zero root velocity."""
        import torch
        from ...sonic_isaac.environment import to_numpy
        pose = to_numpy(self.robot.data.body_link_pose_w)[0, self.hand_body]
        xyzw = pose[3:] if self.robot_order == "xyzw" else pose[[4, 5, 6, 3]]
        wrist = Rotation.from_quat(xyzw)
        position = pose[:3] + wrist.apply(HAND_DRILL)
        x, y, z, w = (wrist * HAND_DRILL_ROT).as_quat()
        quat = (x, y, z, w) if self.drill_order == "xyzw" else (w, x, y, z)
        root = torch.as_tensor([[*position, *quat]], dtype=torch.float32, device=self.device)
        if hasattr(self.drill, "write_root_pose_to_sim_index"):
            self.drill.write_root_pose_to_sim_index(root_pose=root, env_ids=self.env_ids)
            self.drill.write_root_velocity_to_sim_index(root_velocity=self.zero_vel, env_ids=self.env_ids)
        else:
            self.drill.write_root_pose_to_sim(root, env_ids=self.env_ids)
            self.drill.write_root_velocity_to_sim(self.zero_vel, env_ids=self.env_ids)

    def ready_to_release(self):
        """Right hand follows hand tracking with middle/ring/little at or past first contact."""
        retarget = getattr(self.env, "inspire_retarget", None)
        q = None if retarget is None or not retarget.active.get("right") else retarget.latest.get("right")
        closed = q is not None and all(q[i] >= GRASP_CONTACT[name] for i, name in RELEASE_FINGERS.items())
        self.closed_ticks = self.closed_ticks + 1 if closed else 0
        return self.closed_ticks >= RELEASE_TICKS

    def set_grasp_joints(self):
        """Right-hand joints (leaders + mimic followers) = grasp pose, zero velocity."""
        import torch
        from ...sonic_isaac.environment import to_numpy
        q = to_numpy(self.robot.data.joint_pos)[0].copy()
        for index, value in self.grasp_index.items():
            q[index] = value
        position = torch.as_tensor(q[None], dtype=torch.float32, device=self.device)
        velocity = torch.zeros_like(position)
        if hasattr(self.robot, "write_joint_position_to_sim_index"):
            # Keyword-only in this Isaac Lab (same style as write_joint_stiffness_to_sim_index(stiffness=...)).
            _keyword_call(self.robot.write_joint_position_to_sim_index, "position", position)
            _keyword_call(self.robot.write_joint_velocity_to_sim_index, "velocity", velocity)
        else:
            self.robot.write_joint_state_to_sim(position, velocity)

    def reset(self):
        self.closed_ticks = 0
        self.index_cap = None
        if self.held:
            self.attached = True
            self.env.inspire_target_floor = dict(self.grasp_floor)
            self.env.inspire_target_ceiling = dict(self.grasp_ceiling)
            self.set_grasp_joints()
            self.hold_drill()
            print("[GSR] drill attached to the right hand (grasp hold); released when the right hand closes",
                  flush=True)
        self.success = False
        t0 = self.wood.randomize()
        print(f"[GSR] episode screw resistance T0 {t0:.3f} Nm -> {m.thread_friction(m.TRAVEL - .0002, t0):.3f} "
              f"at 14.8 mm, {m.thread_friction(m.TRAVEL, t0):.3f} at seating (cap {self.cap:.3f})", flush=True)
        turn = self.wood.draw_start_turn()
        cell = self.wood.draw_cell()
        dy, dz = m.GRID_CELLS[cell]
        self.set_screw_start(turn)
        if self.grid:
            # screw +Y = task +Y = robot left (YAW90 task -> world); +Z up
            print(f"[GSR] episode screw grid cell {cell} (row {cell // 3}, col {cell % 3}): "
                  f"{-dy * 100:+.1f} cm to the robot right, {dz * 100:+.1f} cm up", flush=True)
        print(f"[GSR] episode screw start turn {math.degrees(turn):.1f} deg -> insertion "
              f"{turn * m.LEAD_PER_RAD * 1000:.3f} mm, resistance {m.thread_friction(turn * m.LEAD_PER_RAD, t0):.3f} Nm",
              flush=True)
        self.wood.update(turn * m.LEAD_PER_RAD)
        self.clutch = m.SeatingClutch()

    def set_screw_start(self, turn):
        """Screw joints <- (turn, turn x lead) on the screw equality and the grid offsets, zero velocity. Recorded per frame in
        frames/scene_state/articulation/wall_screw/joint_position, so replay_render reproduces it."""
        import torch
        q = np.zeros((1, len(self.screw.joint_names)), dtype=np.float32)
        q[0, self.turn], q[0, self.slide] = turn, turn * m.LEAD_PER_RAD
        for index, value in zip(self.grid, m.GRID_CELLS[self.wood.cell]):
            q[0, index] = value
        position = torch.as_tensor(q, device=self.env.device)
        velocity = torch.zeros_like(position)
        if hasattr(self.screw, "write_joint_position_to_sim_index"):
            _keyword_call(self.screw.write_joint_position_to_sim_index, "position", position)
            _keyword_call(self.screw.write_joint_velocity_to_sim_index, "velocity", velocity)
        else:
            self.screw.write_joint_state_to_sim(position, velocity)

    def on_episode_start(self):
        """Recorder hook (once per recorded episode): count the T0 level, return the episode metadata."""
        self.wood.count_episode()
        if self.wood.level_counts:
            print("[GSR] recorded episodes per T0 level: " + ", ".join(
                f"{v:g} Nm x{n}" for v, n in self.wood.level_counts.items()), flush=True)
        if m.SCREW_GRID_M:
            print("[GSR] recorded episodes per screw grid cell: " + " ".join(map(str, self.wood.cell_counts)), flush=True)
        return self.episode_metadata()

    def episode_metadata(self):
        """Stored in the HDF5 episode attrs (metadata_json) at episode start."""
        t0 = self.wood.t0
        return {"gsr_screw_resistance": {
            "screw_grid_pitch_m": m.SCREW_GRID_M,
            "screw_grid_cell": self.wood.cell,
            "screw_offset_robot_right_m": -m.GRID_CELLS[self.wood.cell][0],
            "screw_offset_up_m": m.GRID_CELLS[self.wood.cell][1],
            "start_turn_deg": math.degrees(self.wood.start_turn),
            "start_insertion_m": self.wood.start_turn * m.LEAD_PER_RAD,
            "start_turn_range_deg": list(m.START_TURN_DEG_RANGE) if m.START_TURN_DEG_RANGE else None,
            "t0_nm": t0, "seat_extra_nm": m.seat_extra(t0), "end_nm": m.END_NM,
            "at_success_depth_nm": m.thread_friction(m.TRAVEL - .0002, t0),
            "at_seating_nm": m.thread_friction(m.TRAVEL, t0),
            "t0_range_nm": list(m.THREAD_NM_RANGE) if m.THREAD_NM_RANGE else None,
            "t0_levels_nm": list(m.THREAD_NM_LEVELS) if m.THREAD_NM_LEVELS else None,
            "drill_gear": self.gear, "drill_profile": self.profile, "drill_cap_nm": self.cap,
            "formula": "T0*(1+d/0.010) + (END-2.5*T0)*clip(1-(0.015-d)/0.001,0,1)^2, d = insertion [m]",
        }}

    def tick(self):
        from ...sonic_isaac.environment import to_numpy
        if self.attached:
            self.hold_drill()
            if self.ready_to_release():
                self.attached = False
                self.env.inspire_target_floor = {}
                self.env.inspire_target_ceiling = {}
                print("[GSR] right hand closed on the grip: attachment released, drill held by finger contact",
                      flush=True)
        press = to_numpy(self.drill.data.joint_pos)[0, self.trigger]
        if TRIGGER_CAP is not None:
            self._trigger_cap(press)
        pos = to_numpy(self.screw.data.joint_pos)[0]
        self.wood.update(pos[self.slide])
        self.speed_buf[0, self.motor] = self.clutch.command(m.speed(press, self.gear),pos[self.slide])
        if self.drill_command is not None:
            self.drill_command.set_velocity_index(value=self.speed_buf, full_data=True)
        else:
            self.drill.set_joint_velocity_target_index(target=self.speed_buf)
        if not self.success and m.seated(pos[self.slide], pos[self.turn]):
            self.success = True
            print("[GSR] Screw seated. Insertion reached 15 mm.", flush=True)

    def _trigger_cap(self, press):
        from ...sonic_isaac.environment import to_numpy
        robot = self.env.scene["robot"]
        if getattr(self, "index_joint", None) is None:
            self.index_joint = list(robot.joint_names).index("right_index_1_joint")
        ceiling = dict(getattr(self.env, "inspire_target_ceiling", None) or {})
        if press >= .95 * m.STROKE:
            if getattr(self, "index_cap", None) is None:
                q = float(to_numpy(robot.data.joint_pos)[0, self.index_joint])
                self.index_cap = q + TRIGGER_CAP
                print(f"[GSR] trigger full stroke: right index_1 target capped at {self.index_cap:.3f} rad "
                      f"(q {q:.3f} + {TRIGGER_CAP:g})", flush=True)
            ceiling[self.index_joint] = self.index_cap
        elif press < .8 * m.STROKE:
            self.index_cap = None
            ceiling.pop(self.index_joint, None)
        elif getattr(self, "index_cap", None) is not None:
            ceiling[self.index_joint] = self.index_cap
        self.env.inspire_target_ceiling = ceiling

    def update(self, sim_time):
        return self.success
