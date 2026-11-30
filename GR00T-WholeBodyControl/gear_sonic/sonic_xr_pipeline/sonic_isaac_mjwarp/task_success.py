"""Detect a released Part3 resting upright in the Part1 seat in CPU MuJoCo."""

from math import cos, radians

import numpy as np


# Center of the horizontal annular support in Part1_clean's authored local frame.
PART1_SEAT_CENTER = (-3.0519143, 1.4463306, 0.6417805)
SEAT_CENTER_TOLERANCE_M = 0.015
# A Part3 ring that catches on a convex hull seam can rest 8 mm above the seat.
SEAT_HEIGHT_TOLERANCE_M = 0.005
MIN_UPRIGHT_ALIGNMENT = cos(radians(10.0))
MIN_SUPPORT_ALIGNMENT = cos(radians(25.0))
MIN_SUPPORTED_WEIGHT_FRACTION = 0.5
MAX_LINEAR_SPEED_M_S = 0.025
MAX_ANGULAR_SPEED_RAD_S = 0.20
RELEASE_DWELL_S = 0.50

_PART1_PATH = "/Kitchen/Part1_clean/"
_PART3_PATH = "/Object2/"


class Part3SeatDetector:
    """Latch success after continuous, stable seating for half a second of simulation."""

    @classmethod
    def from_environment(cls, env):
        from isaaclab.sim.utils import get_current_stage
        from isaaclab.utils.string import string_to_callable
        from pxr import Gf, UsdGeom

        from .part3_collision import PART3_BASE_Z_MM

        manager = env.sim.physics_manager
        if isinstance(manager, str):
            manager = string_to_callable(str(manager))
        solver = manager._solver
        if not solver.use_mujoco_cpu:
            raise ValueError("Part3 seat detection requires the CPU MuJoCo backend")

        model = solver.mj_model
        part1_paths = {
            name.split(_PART1_PATH, 1)[0] + _PART1_PATH.rstrip("/")
            for name in (model.geom(i).name for i in range(model.ngeom))
            if _PART1_PATH in name
        }
        if len(part1_paths) != 1:
            raise RuntimeError("Expected one Part1_clean in the native collision model")
        prim = get_current_stage().GetPrimAtPath(part1_paths.pop())
        if not prim:
            raise RuntimeError("Part1_clean seat prim is missing from the stage")
        transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        center = tuple(transform.Transform(Gf.Vec3d(*PART1_SEAT_CENTER)))
        up = tuple(transform.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0)))
        base_offset = PART3_BASE_Z_MM * env.cfg.scene.object2.spawn.scale[2]
        return cls(model, solver.mj_data, center, up, base_offset)

    def __init__(self, model, data, center, up, base_offset):
        from mujoco import mj_contactForce, mjtJoint, mju_rotVecQuat

        names = [model.geom(i).name for i in range(model.ngeom)]
        self._part1 = np.array([_PART1_PATH in name for name in names])
        self._part3 = np.array([_PART3_PATH in name for name in names])
        self._robot = np.array(["/Robot/" in name for name in names])
        part3_bodies = np.unique(model.geom_bodyid[self._part3])
        if not self._part1.any() or not self._robot.any() or len(part3_bodies) != 1:
            raise RuntimeError("Expected Part1, Part3 and Robot geometries in the native collision model")
        body = part3_bodies[0]
        joint = model.body_jntadr[body]
        if model.body_jntnum[body] != 1 or model.jnt_type[joint] != mjtJoint.mjJNT_FREE:
            raise RuntimeError("Part3 must have one free joint in the native collision model")

        self._model = model
        self._data = data
        self._position = int(model.jnt_qposadr[joint])
        self._velocity = int(model.jnt_dofadr[joint])
        self._center = np.asarray(center, dtype=float)
        up = np.asarray(up, dtype=float)
        self._up = up / np.linalg.norm(up)
        self._base_offset = float(base_offset)
        self._min_support_force = MIN_SUPPORTED_WEIGHT_FRACTION * float(
            model.body_subtreemass[body] * (-model.opt.gravity @ self._up))
        if not np.isfinite(self._min_support_force) or self._min_support_force <= 0:
            raise RuntimeError("Part3 seat detection requires weight toward the seat")
        self._contact_force = mj_contactForce
        self._force = np.empty(6)
        self._rotate = mju_rotVecQuat
        self._cad_up = np.array([0.0, 0.0, -1.0])
        self._part3_up = np.empty(3)
        self.reset()

    def reset(self):
        self._seated_since = None
        self.succeeded = False

    def update(self, sim_time):
        """Evaluate once after each active physics frame. Return the latched result."""
        if self.succeeded:
            return True
        if not self._is_seated():
            self._seated_since = None
        elif self._seated_since is None:
            self._seated_since = sim_time
        elif sim_time - self._seated_since >= RELEASE_DWELL_S - 1e-9:
            self.succeeded = True
        return self.succeeded

    def _is_seated(self):
        pose = self._data.qpos[self._position:self._position + 7]
        velocity = self._data.qvel[self._velocity:self._velocity + 6]
        if not (np.isfinite(pose).all() and np.isfinite(velocity).all()):
            return False
        offset = pose[:3] - self._center
        height = offset @ self._up
        lateral = offset - height * self._up
        if (np.linalg.norm(lateral) > SEAT_CENTER_TOLERANCE_M
                or abs(height - self._base_offset) > SEAT_HEIGHT_TOLERANCE_M
                or np.linalg.norm(velocity[:3]) > MAX_LINEAR_SPEED_M_S
                or np.linalg.norm(velocity[3:]) > MAX_ANGULAR_SPEED_RAD_S):
            return False
        self._rotate(self._part3_up, self._cad_up, pose[3:])
        if self._part3_up @ self._up < MIN_UPRIGHT_ALIGNMENT:
            return False
        return self._has_released_support()

    def _has_released_support(self):
        contacts = self._data.contact
        pairs = contacts.geom
        active = (contacts.efc_address >= 0) & (pairs >= 0).all(axis=1)
        pairs = pairs[active]
        part3 = self._part3[pairs]
        if np.any(part3 & self._robot[pairs][:, ::-1]):
            return False

        support = part3 & self._part1[pairs][:, ::-1]
        support_pairs = support.any(axis=1)
        indices = np.flatnonzero(active)[support_pairs]
        if not indices.size:
            return False
        # MuJoCo normals point geom[0] -> geom[1]. Orient them into Part3.
        signs = np.where(support[support_pairs, 0], -1.0, 1.0)
        frames = contacts.frame[indices].reshape(-1, 3, 3)
        toward_part_up = (frames @ self._up) * signs[:, None]
        point_heights = (contacts.pos[indices] - self._center) @ self._up
        at_seat = ((toward_part_up[:, 0] >= MIN_SUPPORT_ALIGNMENT)
                   & (np.abs(point_heights) <= SEAT_HEIGHT_TOLERANCE_M))
        support_force = 0.0
        for contact, projection in zip(indices[at_seat], toward_part_up[at_seat]):
            self._contact_force(self._model, self._data, int(contact), self._force)
            support_force += self._force[:3] @ projection
        return bool(support_force >= self._min_support_force)
