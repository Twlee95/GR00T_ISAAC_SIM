"""Independent SONIC environment configuration for the existing Demo scene.

This configuration does not inherit ``LocomanipulationG1EnvCfg`` or
``DemoG1EnvCfg``. It reuses the scene template only, then adds the Demo objects
and configures the G1 dynamics for direct whole-body SONIC DDS control.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os
import re

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import RecorderManagerBaseCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab_teleop import IsaacTeleopCfg, XrAnchorRotationMode, XrCfg

from gear_sonic.envs.manager_env.robots.g1 import G1_CYLINDER_MODEL_12_DEX_CFG
from ..sonic_isaac.actuation_settings import HAND_GAINS, JOINT_GAINS, JOINT_EFFORT_LIMITS
from ..sonic_isaac.dds_bridge import BODY_JOINT_NAMES, LEFT_HAND_JOINT_NAMES, RIGHT_HAND_JOINT_NAMES
from ..sonic_isaac.training_robot import spawn_training_robot
from ..sonic_isaac.ground_contact import GROUND_HEIGHT, spawn_flat_trimesh, spawn_visual_kitchen_floor

from .locomanipulation_g1_env_cfg import LocomanipulationG1SceneCfg


# The Demo workcell is laid out along world +Y, while the SONIC training robot
# starts along +X. In this installed Isaac API the initial rotation is xyzw.
DEMO_FORWARD_ROT_XYZW = (0.0, 0.0, 2**-0.5, 2**-0.5)


def _runner_must_configure_pipeline():
    """Prevent use of this config without the SONIC runner's capture graph."""
    raise RuntimeError("The SONIC runner must configure the Isaac Teleop input pipeline")


@configclass
class EmptyManagerCfg:
    """Manager configuration with no terms."""

    pass


@configclass
class EmptyRecordersCfg(RecorderManagerBaseCfg):
    """Recorder configuration with no terms."""

    pass


@configclass
class SonicDemoG1EnvCfg(ManagerBasedRLEnvCfg):
    """Demo workcell without Decoupled WBC, configured for SONIC control."""

    sonic_require_dex3: bool = True

    # Reuse only the physical scene template. No action, observation or
    # termination configuration is inherited from LocomanipulationG1EnvCfg.
    scene: LocomanipulationG1SceneCfg = LocomanipulationG1SceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True
    )
    actions: EmptyManagerCfg = EmptyManagerCfg()
    observations: EmptyManagerCfg = EmptyManagerCfg()
    terminations: EmptyManagerCfg = EmptyManagerCfg()
    recorders: EmptyRecordersCfg = EmptyRecordersCfg()
    commands: EmptyManagerCfg = EmptyManagerCfg()
    rewards: EmptyManagerCfg = EmptyManagerCfg()
    curriculum: EmptyManagerCfg = EmptyManagerCfg()

    def __post_init__(self):
        # Runtime rates are finalized by build_environment from CLI values.
        self.decimation = 4
        self.episode_length_s = 3600.0
        self.sim.dt = 1.0 / 200.0
        self.sim.render_interval = self.decimation
        # Furniture removal was saved to env1_fastphys.usd. The recovered
        # file is the untouched recovery copy and still contains the kitchen.
        self.scene.kitchen.spawn.usd_path = "/root/workspace/saved_usd/env1_fastphys.usd"
        self.scene.kitchen.spawn.func = spawn_visual_kitchen_floor
        self.scene.ground.spawn.func = spawn_flat_trimesh
        self.scene.ground.init_state.pos = (0.0, 0.0, GROUND_HEIGHT)
        self.scene.ground.spawn.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
        )
        # SONIC v1.1 training: the terrain material is the simulation default
        # material (modular_tracking_env_cfg.py: sim.physics_material = terrain material),
        # so robot shapes without an explicit material also use 1.0/1.0 multiply.
        self.sim.physics_material = self.scene.ground.spawn.physics_material

        # XR anchoring belongs to the scene/session. The runner replaces this
        # sentinel with its controller-button + PICO-full-body capture graph.
        self.xr = XrCfg(
            anchor_pos=(0.0, 0.0, -0.95),
            anchor_rot=(0.0, 0.0, 0.0, 1.0),
        )
        self.xr.anchor_prim_path = "/World/envs/env_0/Robot/pelvis"
        self.xr.fixed_anchor_height = True
        # SONIC POSE mode turns the robot with the operator; a yaw-following
        # anchor would apply the operator's own turn a second time.
        self.xr.anchor_rotation_mode = XrAnchorRotationMode.FIXED
        self.isaac_teleop = IsaacTeleopCfg(
            pipeline_builder=_runner_must_configure_pipeline,
            sim_device=self.sim.device,
            xr_cfg=self.xr,
        )

        # Demo objects. The inherited packing table is not used in this
        # workcell; the kitchen USD supplies the table geometry.
        self.scene.packing_table = None
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.7, 1.76, 0.85], rot=[0, 0, 0, 1]
            ),
            spawn=UsdFileCfg(
                usd_path="/root/workspace/saved_usd/rock/namaqualand_boulder_05_4k.usdc",
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            ),
        )
        self.scene.object2 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object2",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[-0.7, 1.76, 0.85], rot=[1, 0, 0, 0]
            ),
            spawn=UsdFileCfg(
                # Same geometry as Part3_clean.usd, convexDecomposition instead of SDF.
                # That file authors 15 kg; keep the original Part3 mass of 3 kg.
                usd_path="/root/workspace/saved_usd/chemlab/Part3/Part3_clean_convex.usd",
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=3.0),
            ),
        )
        self.scene.object3 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object3",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[-0.7, 1.76, 0.92], rot=[0, 0, 0, 1]
            ),
            spawn=UsdFileCfg(
                usd_path="/root/workspace/saved_usd/chemlab/Part3/Part3_lid.usd",
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            ),
        )

        # Preserve the training body's geometry and dynamics. The teleop copy
        # differs only in enabling the fourteen Dex3 finger joints.
        robot_prim_path = self.scene.robot.prim_path
        self.scene.robot = deepcopy(G1_CYLINDER_MODEL_12_DEX_CFG)
        self.scene.robot.prim_path = robot_prim_path
        self.scene.robot.spawn.asset_path = str(
            Path(__file__).resolve().parents[2] / "data/assets/robot_description/urdf/g1/main_teleop.urdf"
        )
        if not Path(self.scene.robot.spawn.asset_path).is_file():
            raise RuntimeError("SONIC training robot is missing; run scripts/download_sonic_robot_assets.py")
        self.scene.robot.spawn.func = spawn_training_robot
        self.scene.robot.spawn.replace_cylinders_with_capsules = False
        self.scene.robot.spawn.run_asset_transformer = False
        self.scene.robot.spawn.run_multi_physics_conversion = False
        self.scene.robot.spawn.ros_package_paths = [{
            "name": "robot_description",
            "path": str(Path(self.scene.robot.spawn.asset_path).parents[2]),
        }]
        self.scene.robot.init_state.rot = DEMO_FORWARD_ROT_XYZW
        # Simulator spawn/reset arm pose only (policy default_angles, gains and URDF
        # unchanged): NVIDIA decoupled_wbc G1SupplementalInfo ElbowPose.LOW
        # default_joint_q = shoulder_roll L 0.2 / R -0.2, other arm joints 0.
        # Matches the POSE-mode initial pose in pico_manager_thread_server.py.
        # SONIC_INIT_POSE=off keeps the training init_state (elbow 0.6, shoulder_pitch 0.2).
        if os.environ.get("SONIC_INIT_POSE", "decoupled_wbc_low").lower() != "off":
            joint_pos = {k: v for k, v in self.scene.robot.init_state.joint_pos.items()
                         if not re.search(r"shoulder|elbow|wrist", k)}
            joint_pos.update({
                ".*_shoulder_pitch_joint": 0.0,
                "left_shoulder_roll_joint": 0.2,
                "right_shoulder_roll_joint": -0.2,
                ".*_shoulder_yaw_joint": 0.0,
                ".*_elbow_joint": 0.0,
                ".*_wrist_.*_joint": 0.0,
            })
            self.scene.robot.init_state.joint_pos = joint_pos
            print(f"[SONIC-ISAAC] Initial arm pose: decoupled_wbc ElbowPose.LOW (shoulder_roll +/-0.2, "
                  f"other arm joints 0); init joint_pos={joint_pos}", flush=True)
        x, y, z = self.scene.robot.init_state.pos
        self.scene.robot.init_state.pos = (x, y, z + GROUND_HEIGHT)

        self.scene.robot.spawn.activate_contact_sensors = True
        if self.scene.robot.spawn.rigid_props is not None:
            self.scene.robot.spawn.rigid_props.retain_accelerations = True

        # PhysX evaluates these implicit drives at every physics substep.
        body_kp = dict(zip(BODY_JOINT_NAMES, JOINT_GAINS[0]))
        body_kd = dict(zip(BODY_JOINT_NAMES, JOINT_GAINS[1]))
        for actuator in self.scene.robot.actuators.values():
            names = [name for name in JOINT_EFFORT_LIMITS
                     if any(re.fullmatch(pattern, name) for pattern in actuator.joint_names_expr)]
            if not names:
                raise RuntimeError("SONIC actuator has no matching configured joints")
            actuator.effort_limit = {name: float(JOINT_EFFORT_LIMITS[name]) for name in names}
            actuator.effort_limit_sim = deepcopy(actuator.effort_limit)
            if all(name in body_kp for name in names):
                actuator.stiffness = {name: float(body_kp[name]) for name in names}
                actuator.damping = {name: float(body_kd[name]) for name in names}

        # The training configuration has no hand actuator because its fingers
        # are fixed. Use the existing DDS hand gains and the source URDF limits;
        # do not change any of the 29 body actuators above.
        hand_names = LEFT_HAND_JOINT_NAMES + RIGHT_HAND_JOINT_NAMES
        self.scene.robot.actuators["hands"] = ImplicitActuatorCfg(
            joint_names_expr=list(hand_names),
            joint_effort_limit={name: float(JOINT_EFFORT_LIMITS[name]) for name in hand_names},
            stiffness=HAND_GAINS[0],
            damping=HAND_GAINS[1],
            # Passive finger joint properties of the official SONIC sim2sim
            # model (gear_sonic/data/robot_model/model_data/g1/
            # g1_29dof_with_hand.xml, class finger_motor): armature 0.01,
            # frictionloss 0.1 N*m, damping 0.05 N*m*s/rad. Newton maps these
            # to MuJoCo dof_armature, dof_frictionloss and dof_damping.
            armature=0.01,
            friction=0.1,
            viscous_friction=0.05,
        )

        self.scene.contact_left_foot = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/left_ankle_roll_link",
            update_period=0.0,
            history_length=1,
            track_air_time=True,
        )
        self.scene.contact_right_foot = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/right_ankle_roll_link",
            update_period=0.0,
            history_length=1,
            track_air_time=True,
        )
        for name in ("contact_left_hand", "contact_right_hand"):
            sensor_cfg = getattr(self.scene, name, None)
            if sensor_cfg is not None:
                side = "left" if name == "contact_left_hand" else "right"
                # The converter flattens movable finger links beside the wrist.
                sensor_cfg.prim_path = "{ENV_REGEX_NS}/Robot/" + side + "_hand_.*_link"
                sensor_cfg.update_period = 0.0
