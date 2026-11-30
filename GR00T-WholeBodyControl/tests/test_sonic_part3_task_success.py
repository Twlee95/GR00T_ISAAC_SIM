"""Offline tests over native contacts and loss of a previously valid seat."""

from importlib.util import find_spec
from math import cos, radians, sin
import unittest

from gear_sonic.sonic_xr_pipeline.sonic_isaac_mjwarp.task_success import Part3SeatDetector


@unittest.skipUnless(find_spec("mujoco"), "native MuJoCo is required")
class Part3TaskSuccessTest(unittest.TestCase):
    def scene(self, robot_x=1, seat_z=0.0):
        import mujoco

        model = mujoco.MjModel.from_xml_string(f"""
            <mujoco>
              <worldbody>
                <geom name="/Kitchen/Part1_clean/seat" type="box" size=".2 .2 .02"
                      pos="0 0 {seat_z - .02}"/>
                <geom name="/Robot/hand" type="box" size=".015 .02 .02" pos="{robot_x} 0 .05"/>
                <body name="Part3" pos="0 0 {seat_z + .049}" quat="0 1 0 0">
                  <freejoint/>
                  <geom name="/Object2/part" type="cylinder" size=".05 .05" mass="0.5"/>
                </body>
              </worldbody>
            </mujoco>
        """)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        detector = Part3SeatDetector(model, data, (0, 0, 0), (0, 0, 1), 0.05)
        return model, data, detector

    def test_native_support_latches_only_after_dwell_and_clears_on_reset(self):
        _, data, detector = self.scene()
        self.assertTrue(any(set(pair) == {0, 2} and addr >= 0 for pair, addr in
                            zip(data.contact.geom, data.contact.efc_address)))
        self.assertFalse(detector.update(0.02))
        self.assertFalse(detector.update(0.5))
        self.assertTrue(detector.update(0.52))
        data.qpos[2] += 1
        self.assertTrue(detector.update(0.54))
        detector.reset()
        self.assertFalse(detector.update(0.02))
        self.assertFalse(detector.update(1.0))

    def test_still_touching_robot_never_succeeds(self):
        _, data, detector = self.scene(robot_x=0.055)
        self.assertTrue(any(set(pair) == {1, 2} and addr >= 0 for pair, addr in
                            zip(data.contact.geom, data.contact.efc_address)))
        self.assertFalse(detector.update(0.0))
        self.assertFalse(detector.update(1.0))

    def test_active_seat_contact_without_support_force_never_succeeds(self):
        _, data, detector = self.scene()
        self.assertTrue(any(addr >= 0 for addr in data.contact.efc_address))
        data.efc_force[:] = 0
        self.assertFalse(detector.update(0.0))
        self.assertFalse(detector.update(1.0))

    def test_part3_resting_on_a_high_seam_is_not_seated(self):
        _, data, detector = self.scene(seat_z=0.008)
        self.assertTrue(any(addr >= 0 for addr in data.contact.efc_address))
        self.assertFalse(detector.update(0.0))
        self.assertFalse(detector.update(1.0))

    def test_seat_does_not_require_a_part3_yaw(self):
        import mujoco

        model, data, detector = self.scene()
        data.qpos[3:7] = (0, 0, 1, 0)
        mujoco.mj_forward(model, data)
        self.assertFalse(detector.update(0.0))
        self.assertTrue(detector.update(0.5))

    def test_contact_loss_restarts_dwell_even_within_pose_tolerance(self):
        import mujoco

        model, data, detector = self.scene()
        self.assertFalse(detector.update(0.10))
        data.qpos[2] = 0.055
        mujoco.mj_forward(model, data)
        self.assertEqual(data.ncon, 0)
        self.assertFalse(detector.update(0.58))
        data.qpos[2] = 0.049
        mujoco.mj_forward(model, data)
        self.assertFalse(detector.update(0.60))
        self.assertFalse(detector.update(1.09))
        self.assertTrue(detector.update(1.10))

    def test_supported_part_is_required_to_be_centered_upright_and_still(self):
        import mujoco

        for case in ("offset", "tilted", "inverted", "moving"):
            with self.subTest(case=case):
                model, data, detector = self.scene()
                if case == "offset":
                    data.qpos[0] = 0.025
                elif case == "tilted":
                    data.qpos[3:7] = (cos(radians(80)), sin(radians(80)), 0, 0)
                elif case == "inverted":
                    data.qpos[3:7] = (1, 0, 0, 0)
                else:
                    data.qvel[5] = 0.5
                mujoco.mj_forward(model, data)
                self.assertTrue(any(addr >= 0 for addr in data.contact.efc_address))
                self.assertFalse(detector.update(0.0))
                self.assertFalse(detector.update(1.0))
