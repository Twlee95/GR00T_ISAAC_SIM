import re
import unittest
from pathlib import Path

import yaml

from gear_sonic.sonic_xr_pipeline.sonic_isaac.policy_session import PolicySession


ROOT = Path(__file__).resolve().parents[1]


class SonicV11Tests(unittest.TestCase):
    def test_launcher_uses_training_gains_for_sim_and_keeps_hardware_tuning(self):
        import subprocess
        source = (ROOT / "gear_sonic_deploy/deploy.sh").read_text()
        # Run the actual argument parser/default resolver only. Never reach
        # interface discovery, a build, DDS, or the controller executable.
        prefix = source[:source.index("# Display Header")]
        prefix += '\nprintf "%s\\n" "${MOTOR_GAIN_ARGS[@]}"\n'
        for mode, expected in (("sim", []), ("real", ["--motor-kp-scale", "4,10=1.5", "--motor-kd-scale", "4,10=1.5"])):
            result = subprocess.run(
                ["bash", "-s", "--", mode, "--cp", "policy/sonic_v1_1/model"],
                input=prefix, text=True, capture_output=True, cwd=ROOT, check=True,
            )
            self.assertEqual(result.stdout.split(), expected)

    def test_default_session_selects_matched_v11_files(self):
        command = PolicySession().command
        self.assertEqual(command[command.index("--cp") + 1], "policy/sonic_v1_1/model")
        self.assertEqual(command[command.index("--obs-config") + 1],
                         "policy/sonic_v1_1/observation_config.yaml")
        # Simulation uses training gains; hardware tuning belongs to deploy.sh.
        self.assertEqual(command[2], "sim")
        self.assertNotIn("--motor-kp-scale", command)
        self.assertNotIn("--motor-kd-scale", command)

    def test_v11_observation_dimensions_match_registered_cpp_inputs(self):
        path = ROOT / "gear_sonic_deploy/policy/sonic_v1_1/observation_config.yaml"
        if not path.is_file():
            self.skipTest("Download SONIC v1.1 first")
        config = yaml.safe_load(path.read_text())
        source = (ROOT / "gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp").read_text()
        dimensions = {name: int(size) for name, size in
                      re.findall(r'\{"([^\"]+)",\s*(\d+),\s*\[this\]', source)}
        dimensions["token_state"] = config["encoder"]["dimension"]
        for observations, expected in ((config["encoder"]["encoder_observations"], 1751),
                                       (config["observations"], 994)):
            names = [entry["name"] for entry in observations if entry["enabled"]]
            self.assertFalse(set(names) - dimensions.keys())
            self.assertEqual(sum(dimensions[name] for name in names), expected)
        names = [entry["name"] for entry in config["encoder"]["encoder_observations"]]
        self.assertIn("smpl_anchor_orientation_heading_10frame_step1", names)
        self.assertNotIn("motion_root_z_position", names)
