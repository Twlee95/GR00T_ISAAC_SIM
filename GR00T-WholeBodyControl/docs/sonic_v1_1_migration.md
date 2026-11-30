# SONIC v1.1 Deployment

The three-process launch structure is unchanged:

```bash
bash start_pico_sonic_teleop.sh
bash start_sonic_isaac_sim.sh --xr
bash start_sonic_policy.sh
```

Run each command in its own foreground terminal. The policy defaults now use
`gear_sonic_deploy/policy/sonic_v1_1/` for the encoder, decoder, and observation
configuration. Reset restarts the same v1.1 model set. The original
`policy/release/` files are retained, not overwritten.

Download the deployment set in the container:

```bash
python download_from_hf.py --sonic-v1-1 --no-planner
```

Encoder input/output: 1751/64. Decoder input/output: 994/29. All enabled
observations are supported by the local C++ registry, including heading-based
orientation targets. SMPL mode remains 2, with ten step1 reference frames.
Inference remains 50 Hz; DDS command publication remains 500 Hz.

The shared planner, PICO input, DDS transport, recording, and Reset GUI remain
unchanged. Left/right ankle-pitch Kp/Kd use the recommended v1.1 x1.5 tuning
(42.75/2.72); other gains and all effort limits retain the official baseline.
Both C++ DDS output and Isaac joint drives apply this same tuning.

`installed_manifest.json` records the installed Hugging Face revision and
officially verified model checksums. First C++ use may build new TensorRT caches;
the previous release caches are not reused for a different model.

Offline ONNX inference and input compatibility have been checked. Actual
PICO/PhysX teleoperation with this model still requires a foreground run.
The previously observed black front/robot camera frames are a separate,
unresolved rendering issue; changing the policy does not repair those images.
