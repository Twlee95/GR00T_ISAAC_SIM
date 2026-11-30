# Teleop and SONIC Docker dependencies

This image supplies Isaac Sim, Isaac Lab, Isaac Teleop, and the SONIC C++/DDS
dependencies. Teleop, SONIC, and the simulator remain separate processes; the
image does not start them or invoke the integrated runner.

## GA release environment (2026-11-03)

`Dockerfile.ga` and `docker-compose.ga.yml` build a separate release stack:

| Component | Pin |
| --- | --- |
| Isaac Sim | 6.2.0.0 (Python distribution) |
| Isaac Lab | v3.0.0, commit `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4` |
| Isaac Teleop | 1.4.145, matching Lab's release lock |
| PyTorch / torchvision | 2.11.0+cu130 / 0.26.0+cu130 |
| Newton / Warp / RSL-RL | 1.6.1 / 1.17.0 / 5.5.1 |

```bash
docker compose build teleop
# Equivalent explicit GA configuration:
docker compose -f docker-compose.ga.yml build teleop
```

The build checks release identities and SONIC native dependencies. `verify-ga.py`
can also be run inside the resulting container:

```bash
docker exec teleop python3 /usr/local/lib/verify-isaac-ga.py
docker exec teleop check-sonic-deps
```

The Unitree Python SDK is installed editable from its image-local copy to retain
namespace subdirectories that its regular wheel omits. It does not depend on
editing the host SDK. CUDA 12.8 compiler and TensorRT dependencies are retained
for the SONIC C++ runner; PyTorch uses its own CUDA 13 runtime libraries.

The final runtime reconciliation pins NumPy to 2.3.1 (compatible with Sim,
Numba and Boost), and retains HF Hub 1.16.1 plus Datasets 5.0.1 for
Transformers 5.10.4 and the GA `fsspec` version. The
verification script imports these consumers rather than checking metadata
alone. Python ONNX Runtime uses the Sim-required GPU distribution (1.26.0),
separate from the legacy SONIC C++ ONNX Runtime library.
`pip check` still reports upstream Lab/Sim overrides (`fsspec` and
`urllib3`) and the OpenCV distribution-name difference (Sim provides
`opencv-python-headless-noffmpeg`, while Unitree asks for `opencv-python`);
it is not a blanket clean-dependency claim.

`smoke-ga.py` exercises CUDA, headless Kit/PhysX, Teleop imports, and the 24-joint
tracker without starting control or recording. It reports project task-config
compatibility separately. Package installation alone does not validate headset
input, SONIC policy behavior, grasping, or dataset replay.

The GA Compose project is named `isaac-ga` and requests the `teleop` container
name. Preserve/rename the existing container before activating this project.
Its certificate mount uses an upgrade-specific directory outside the Git
repository, copied from the old container to preserve WebXR certificate trust.
The remaining workspace and asset mounts match the existing container.
Driver and OV cache directories are also persisted there so container recreation
does not discard the first-start shader compilation cache.

Project migration checkpoints include the limited `AppLauncher` adapter,
configuration schema fragment lists, observation array/quaternion boundaries,
and the Teleop 1.4 `FullBodyTracker` name (the older `FullBodyTrackerPico` has a
deprecated compatibility alias). Apply ROS message and grasp-target unit changes
only to code that actually uses those interfaces.

### Activation and verification status

The main `teleop` container now uses `isaac-teleop:6.2.0-ga`. The previous
container is preserved, stopped, as `teleop-legacy-6.0.1-20261103`; its writable
layer and original image were not deleted. The old Compose configuration is
saved in `docker-compose.6.0.1.before-ga-20261103.yml`.

Verified on this host: CUDA tensor execution, five empty PhysX simulation steps,
CloudXR/Teleop imports, construction of a 24-joint FullBodySource, and the real
Demo entry point preparing its Part3, camera, recorder and PhysX configuration.
The camera-enabled launcher also completed its initial RTX shader compilation.
These checks do not instantiate the complete task scene, establish a live PICO
session, execute a SONIC policy, or write/replay a user dataset. Success/failure
termination remains intentionally absent from the Demo task. The entry point
still uses GA's deprecated AppLauncher compatibility adapter; it is not a
complete rewrite to launch_simulation.

Start the Demo in the foreground, with live log output, when ready:

```bash
docker exec -it teleop bash -lc 'cd /workspace/wbc && exec ./start_pico_demo.sh'
```

This retains the Demo task; it does not select `start_pico_v2.sh` or switch the
controller to SONIC automatically.

### Portable scene references (2026-11-04)

The environment layers in `~/workspace/saved_usd/` now reference their sibling
`artvip_scenes/` tree with `../artvip_scenes/...`, not the legacy
`../../isaac-sim/artvip_scenes/...` layout. The existing workspace mount already
preserves this layout inside `/root/workspace`; no Compose mount changes are
required. Keep both directories together when moving the assets.

The environment camera resource is copied to `saved_usd/shared_assets/camera.usd`
to avoid a reference to another user's SDK installation. Relocated rock textures
are referenced in their existing `exr_backup/` directory. The kitchenware glass
material points to the matching collected material in the kitchen asset tree.
Legitimate repeated directory names such as `kitchen/kitchen` are not collapsed.

`scripts/repair_usd_asset_paths.py` (under WBC) supports dry-run inspection and
requires a separate backup directory for writes. Its tests cover list-op
metadata, shader assets, path safety, and host/container layout equivalence.
Originals and change manifests are outside the repository under
`~/.local/share/isaac-usd-path-repair/20261104-*`. The first snapshot
(`20261104-jhUAYM`) contains the untouched environment layers; the third
(`20261104-HmlFsj`) contains the untouched rock/kitchenware layers.

The pre-existing missing `saved_usd/pt3.usd` and
`Pristine_Metal_Black_Paint.mdl` were not replaced with unrelated assets.
The original environment's remote G1 reference is also unchanged. Static USD
composition checks do not validate live teleoperation or run behavior scripts.
Reopen an already-loaded GUI stage instead of saving its stale in-memory copy.

## Legacy 6.0.1 recipe

From this directory:

```bash
docker compose -f docker-compose.6.0.1.before-ga-20261103.yml build teleop
```

Compose supplies the `wbc` build context from `../GR00T-WholeBodyControl`.
It must contain the Unitree SDK headers, x86_64 DDS shared libraries (real
binaries, not Git LFS pointer files), and `external_dependencies/unitree_sdk2_python`.
For a direct Docker build use:

```bash
docker build --build-context wbc=../GR00T-WholeBodyControl -t isaac-teleop:6.0.1 .
```

The build installs TensorRT 10.13.3.9, ONNX Runtime C++ 1.16.3, CUDA 12.8
compiler/headers, CycloneDDS Python 0.10.2, and the repository's Unitree Python
SDK. Torch and torchvision are pinned to the versions checked in the existing
container. Additional SONIC Python pins are in `requirements-sonic.txt`;
packages already pinned in `requirements.txt` are not duplicated.

SDK DDS libraries are copied into the image, not symlinked to a runtime mount.
Rebuild when updating the repository SDK so Python and C++ use matching libraries.
The existing Isaac Lab installation recipe is preserved; its tag and unpinned
Ubuntu packages mean this is not a fully locked, byte-identical environment.

## Verify without starting control

```bash
docker run --rm --gpus all --entrypoint bash isaac-teleop:6.0.1 -lc check-sonic-deps
```

This checks imports, development files, tools, and shared-library loading only.
It does not run model inference, create DDS participants, or apply robot commands.
Building the image does not replace the running container. Do not run
`docker compose up --force-recreate` until the new image has been validated.

The project and model files remain mounted at `/workspace/wbc`. Models and C++
build outputs are intentionally not downloaded/built during image creation;
`deploy.sh` retains its existing build-and-run behavior.

`scripts/setup_sonic_isaac.sh` remains a legacy repair/setup option for older
containers. It is not required for dependencies in newly built images; it also
downloads models and builds code, so it is not invoked by this Dockerfile.
