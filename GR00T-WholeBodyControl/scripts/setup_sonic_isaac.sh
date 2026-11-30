#!/usr/bin/env bash
# Install missing SONIC dependencies inside the existing Isaac Teleop container.
# No Docker build/restart, Python environment recreation, or controller launch.
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash scripts/setup_sonic_isaac.sh [--check | --install] [options]' \
        '  --check                 Read-only local inspection (default; no network).' \
        '  --install               Explicitly install dependencies, fetch models, and build.' \
        '  --repo-root PATH        Existing repo mount (default: /workspace/wbc).' \
        '  --python PATH           Existing interpreter (default: /opt/venv/bin/python3).' \
        '  --jobs N                C++ build concurrency (default: 2).' \
        '  --hf-revision REV       NVIDIA model revision (default: main; resolved to a commit).' \
        '' \
        'Run --install as root INSIDE the existing Ubuntu 24.04 x86_64 container.' \
        'Uses its existing CUDA 12.8 runtime and Python Torch/NumPy environment.' \
        'Adds only cuda-nvcc-12-8 and cuda-cudart-dev-12-8 build packages as needed.' \
        'Build toolkit path: /usr/local/cuda-12.8; existing CUDA paths are preserved.' \
        'Downloads can exceed 5 GB (CUDA build tools, TensorRT, about 0.9 GB models).' \
        'Reserve at least 15 GB in the container and 3 GB on the repo mount.' \
        'APT prints its concrete dependency/download plan before installing.' \
        'Pins TensorRT 10.13.3.9 CUDA12 and ONNX Runtime C++ 1.16.3.' \
        'Existing nonempty assets are preserved; mismatched human metadata is refused.' \
        'No system-wide upgrade, host driver change, venv reset, or simulation startup.'
}

mode=check
repo_root=/workspace/wbc
python_bin=/opt/venv/bin/python3
jobs=2
hf_revision=main
while (($#)); do
    case "$1" in
        --check) mode=check; shift ;;
        --install) mode=install; shift ;;
        --repo-root|--python|--jobs|--hf-revision)
            (($# >= 2)) || { printf 'Missing value for %s\n' "$1" >&2; exit 2; }
            case "$1" in
                --repo-root) repo_root=$2 ;;
                --python) python_bin=$2 ;;
                --jobs) jobs=$2 ;;
                --hf-revision) hf_revision=$2 ;;
            esac
            shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { printf 'jobs must be a positive integer\n' >&2; exit 2; }
[[ -x "$python_bin" ]] || { printf 'Existing Python not found: %s\n' "$python_bin" >&2; exit 1; }
[[ -f "$repo_root/gear_sonic_deploy/CMakeLists.txt" ]] || {
    printf 'Not a SONIC checkout: %s\n' "$repo_root" >&2; exit 1;
}
repo_root=$(cd "$repo_root" && pwd -P)

if [[ $mode == check ]]; then
    "$python_bin" - "$repo_root" <<'PY'
import hashlib
import importlib.util
import pathlib
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
missing = []
nvcc = pathlib.Path("/usr/local/cuda-12.8/bin/nvcc")
if not nvcc.is_file():
    print("MISSING CUDA 12.8 NVCC: --install adds versioned compiler/header packages")
    missing.append("CUDA 12.8 compiler/headers")
else:
    print(f"OK CUDA build compiler: {nvcc}")
for name in ("torch", "numpy", "scipy", "h5py", "zmq", "cyclonedds", "unitree_sdk2py"):
    ok = importlib.util.find_spec(name) is not None
    print(f"{'OK' if ok else 'MISSING'} Python {name}")
    if not ok:
        missing.append(name)
human = root / "gear_sonic/data/human/human_joints_info.pkl"
human_ok = human.is_file() and hashlib.sha256(human.read_bytes()).hexdigest() == "4de0bae69caf31e8829a2d3e8adecd887f29115af60a0b8d59237dfbfea1c975"
print(f"{'OK' if human_ok else 'MISSING/DIFFERENT'} {human}")
if not human_ok:
    missing.append("human metadata")
for relative in ("policy/sonic_v1_1/model_encoder.onnx", "policy/sonic_v1_1/model_decoder.onnx", "policy/sonic_v1_1/observation_config.yaml", "planner/target_vel/V2/planner_sonic.onnx", "target/release/g1_deploy_onnx_ref"):
    path = root / "gear_sonic_deploy" / relative
    ok = path.is_file() and path.stat().st_size > 0
    if ok:
        with path.open("rb") as stream:
            ok = not stream.read(80).startswith(b"version https://git-lfs.github.com/spec/")
    print(f"{'OK' if ok else 'MISSING'} {path}")
    if not ok:
        missing.append(relative)
for path in (pathlib.Path("/opt/onnxruntime/include/onnxruntime_cxx_api.h"), pathlib.Path("/opt/onnxruntime/lib/libonnxruntime.so")):
    print(f"{'OK' if path.is_file() else 'MISSING'} {path}")
    if not path.is_file():
        missing.append(str(path))
query = subprocess.run(["dpkg-query", "-W", "-f=${Version}", "libnvinfer10"], capture_output=True, text=True)
version = query.stdout.strip() if query.returncode == 0 else "absent"
print(f"TensorRT C++: {version}; expected 10.13.3.9-1+cuda12.9")
if version != "10.13.3.9-1+cuda12.9":
    missing.append("TensorRT 10.13.3.9")
sys.exit(1 if missing else 0)
PY
    exit $?
fi

[[ -f /.dockerenv ]] || { printf '%s\n' '--install must run inside the existing Docker container.' >&2; exit 1; }
((EUID == 0)) || { printf 'Run --install inside the existing container as root (docker exec --user root).\n' >&2; exit 1; }
[[ $(uname -m) == x86_64 ]] || { printf 'This installer requires x86_64.\n' >&2; exit 1; }
# shellcheck source=/etc/os-release
source /etc/os-release
[[ ${ID:-} == ubuntu && ${VERSION_ID:-} == 24.04 ]] || {
    printf 'This installer requires the existing Ubuntu 24.04 container.\n' >&2; exit 1;
}
"$python_bin" -c 'import torch, numpy; print("Existing Torch:", torch.__version__, "CUDA:", torch.version.cuda, "NumPy:", numpy.__version__); assert torch.version.cuda == "12.8", "Expected the existing Torch CUDA 12.8 environment"'
sdk_root="$repo_root/gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty"
[[ -f "$sdk_root/lib/x86_64/libddsc.so" && -f "$sdk_root/include/dds/dds.h" ]] || {
    printf 'Bundled Unitree CycloneDDS library/headers are missing.\n' >&2; exit 1;
}
[[ -f "$repo_root/external_dependencies/unitree_sdk2_python/setup.py" ]] || {
    printf 'Local unitree_sdk2_python source is missing.\n' >&2; exit 1;
}
container_free_kb=$(df -Pk /opt | awk 'NR == 2 {print $4}')
repo_free_kb=$(df -Pk "$repo_root" | awk 'NR == 2 {print $4}')
((container_free_kb >= 15 * 1024 * 1024 && repo_free_kb >= 3 * 1024 * 1024)) || {
    printf 'Reserve 15 GB in the container and 3 GB on the repo mount before --install.\n' >&2; exit 1;
}
printf 'Installing into the current container: CUDA 12.8 compiler/headers, TensorRT 10.13.3.9, ORT 1.16.3, Python DDS, SONIC models.\n'
printf 'Downloads may exceed 5 GB. Python environment: %s; repository: %s\n' "$python_bin" "$repo_root"

export DEBIAN_FRONTEND=noninteractive
# Register NVIDIA's signed Ubuntu 24.04 repository BEFORE installing any build
# packages. Python's existing HTTPS client avoids needing a bootstrap curl install.
if ! grep -Rqs 'developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64' \
    /etc/apt/sources.list /etc/apt/sources.list.d 2>/dev/null; then
    keyring_deb=$(mktemp /tmp/sonic-cuda-keyring.XXXXXX.deb)
    "$python_bin" -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
        https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
        "$keyring_deb"
    dpkg -i "$keyring_deb"
    rm -f -- "$keyring_deb"
fi
apt-get update

install_build_packages() {
    local plan
    plan=$(apt-get --simulate install --no-install-recommends --no-upgrade --no-remove "$@")
    printf '%s\n' "$plan"
    # A library dependency may add another runtime library, but a driver or
    # full-stack CUDA metapackage is outside this additive compiler installation.
    if grep -Eq '^Inst (cuda-drivers([ -]|$)|nvidia-driver-|nvidia-kernel-|linux-modules-nvidia-|cuda-toolkit-[0-9]+-[0-9]+( |$)|cuda-[0-9]+-[0-9]+( |$)|cuda( |$)|cuda-runtime-|cuda-libraries(-dev)?-[0-9]+-[0-9]+( |$))' <<<"$plan"; then
        printf 'Refusing APT plan containing NVIDIA drivers or full CUDA stack metapackages.\n' >&2
        exit 1
    fi
    apt-get install -y --no-install-recommends --no-upgrade --no-remove "$@"
}

install_build_packages \
    ca-certificates curl build-essential cmake pkg-config \
    libyaml-cpp-dev libeigen3-dev libmsgpack-dev libzmq3-dev cppzmq-dev \
    nlohmann-json3-dev libgtest-dev zlib1g-dev libssl-dev \
    cuda-nvcc-12-8 cuda-cudart-dev-12-8
[[ -x /usr/local/cuda-12.8/bin/nvcc && -f /usr/local/cuda-12.8/include/cuda_runtime.h ]] || {
    printf 'CUDA 12.8 compiler/header package installation is incomplete.\n' >&2; exit 1;
}
/usr/local/cuda-12.8/bin/nvcc --version
/usr/local/cuda-12.8/bin/nvcc --version | grep -Eq 'release 12\.8,' || {
    printf 'Expected CUDA 12.8 at the versioned build-toolkit path.\n' >&2; exit 1;
}

trt_version=10.13.3.9-1+cuda12.9
trt_packages=()
for package in libnvinfer10 libnvinfer-dev libnvinfer-headers-dev \
    libnvinfer-headers-plugin-dev libnvinfer-plugin10 libnvinfer-plugin-dev \
    libnvinfer-lean10 libnvinfer-lean-dev libnvinfer-dispatch10 libnvinfer-dispatch-dev \
    libnvinfer-vc-plugin10 libnvinfer-vc-plugin-dev libnvonnxparsers10 libnvonnxparsers-dev; do
    installed=$(dpkg-query -W '-f=${Version}' "$package" 2>/dev/null || true)
    if [[ -n $installed && $installed != "$trt_version" ]]; then
        printf 'Refusing to replace existing %s %s; expected %s.\n' "$package" "$installed" "$trt_version" >&2
        exit 1
    fi
    trt_packages+=("$package=$trt_version")
done
install_build_packages "${trt_packages[@]}"

if [[ -e /opt/onnxruntime ]]; then
    [[ -f /opt/onnxruntime/include/onnxruntime_cxx_api.h && -f /opt/onnxruntime/lib/libonnxruntime.so.1.16.3 ]] || {
        printf 'Existing /opt/onnxruntime is incomplete or a different version; preserving it.\n' >&2; exit 1;
    }
else
    ort_work=$(mktemp -d /tmp/sonic-onnxruntime.XXXXXX)
    curl --fail --location --retry 3 \
        https://github.com/microsoft/onnxruntime/releases/download/v1.16.3/onnxruntime-linux-x64-1.16.3.tgz \
        --output "$ort_work/onnxruntime.tgz"
    tar -xzf "$ort_work/onnxruntime.tgz" -C "$ort_work"
    mv -T --no-clobber "$ort_work/onnxruntime-linux-x64-1.16.3" /opt/onnxruntime
    rm -f -- "$ort_work/onnxruntime.tgz"
    rmdir "$ort_work"
fi

# Reuse the repository's matching CycloneDDS C library and headers for Python.
# Prefix symlinks are new and confined to this installation; no SDK files change.
dds_prefix=/opt/sonic-isaac-deps/cyclonedds-unitree
# cyclonedds-python 0.10.2's good_directory() requires an existing bin directory
# even when the optional IDL compiler is not installed. Runtime uses libddsc.
mkdir -p "$dds_prefix/bin"
[[ -e "$dds_prefix/include" ]] || ln -s "$sdk_root/include" "$dds_prefix/include"
[[ -e "$dds_prefix/lib" ]] || ln -s "$sdk_root/lib/x86_64" "$dds_prefix/lib"
export CYCLONEDDS_HOME="$dds_prefix"
export TensorRT_ROOT=/usr
export CUDAToolkit_ROOT=/usr/local/cuda-12.8
export onnxruntime_ROOT=/opt/onnxruntime
export LD_LIBRARY_PATH="$dds_prefix/lib:/opt/onnxruntime/lib:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
# --no-deps prevents re-resolving Isaac's Torch/NumPy/OpenCV stack.
"$python_bin" -m pip install --no-deps h5py scipy pyzmq joblib easydict loguru msgpack pyyaml
"$python_bin" -m pip install --no-deps 'cyclonedds==0.10.2'
"$python_bin" -m pip install --no-deps --no-build-isolation -e "$repo_root/external_dependencies/unitree_sdk2_python"
"$python_bin" -m pip install --no-deps --no-build-isolation -e "$repo_root/gear_sonic"
"$python_bin" -c 'import h5py, scipy, zmq, cyclonedds, unitree_sdk2py; from unitree_sdk2py.core.channel import ChannelFactoryInitialize; print("Python recorder and DDS imports passed")'

# Resolve one immutable model commit and stream downloads into exclusive targets.
# The pickle is checked before it can ever be unpickled by the runtime.
"$python_bin" - "$repo_root" "$hf_revision" <<'PY'
import hashlib
import json
import os
import pathlib
import tempfile
import time
import urllib.parse
import urllib.request

root = pathlib.Path(__import__("sys").argv[1])
requested_revision = __import__("sys").argv[2]
headers = {"User-Agent": "sonic-isaac-setup/1"}

def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)

def fetch_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as source:
        return json.load(source)

manifest_dir = root / "isaac-teleop-share/sonic-deps"
manifest_dir.mkdir(parents=True, exist_ok=True)
revision_path = manifest_dir / "hf-revision.json"
if revision_path.exists():
    saved = json.loads(revision_path.read_text())
    if requested_revision not in {saved["requested_revision"], saved["resolved_revision"]}:
        raise RuntimeError(f"Existing assets use another revision; preserve/review {revision_path} first")
    revision = saved["resolved_revision"]
else:
    revision = fetch_json("https://huggingface.co/api/models/nvidia/GEAR-SONIC/revision/" + urllib.parse.quote(requested_revision, safe=""))["sha"]
    with revision_path.open("x") as output:
        json.dump({"requested_revision": requested_revision, "resolved_revision": revision}, output)
        output.write("\n")
manifest = {"hf_repo": "nvidia/GEAR-SONIC", "requested_revision": requested_revision, "resolved_revision": revision, "created_ns": time.time_ns(), "files": []}

def download(url, destination, expected_sha=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    existed = destination.exists()
    if not existed:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(prefix=".sonic-download-", dir=destination.parent, delete=False) as target:
                temporary = pathlib.Path(target.name)
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as source:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        target.write(chunk)
            digest = file_sha(temporary)
            if expected_sha is not None and digest != expected_sha:
                raise RuntimeError(f"Checksum mismatch: {destination}")
            if temporary.stat().st_size == 0:
                raise RuntimeError(f"Empty download: {destination}")
            # Public model assets must remain readable by the non-root launcher
            # and the host user when this checkout is bind-mounted.
            temporary.chmod(0o644)
            os.link(temporary, destination)  # Refuses existing destinations.
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    with destination.open("rb") as source:
        prefix = source.read(80)
    digest = file_sha(destination)
    if not prefix:
        raise RuntimeError(f"Existing empty asset preserved: {destination}")
    if prefix.startswith(b"version https://git-lfs.github.com/spec/"):
        raise RuntimeError(f"Existing Git LFS pointer needs restoring: {destination}")
    if expected_sha is not None and digest != expected_sha:
        raise RuntimeError(f"Existing asset has another checksum; preserved: {destination}")
    manifest["files"].append({"path": str(destination.relative_to(root)), "sha256": digest, "bytes": destination.stat().st_size, "source": "existing_preserved" if existed else url})
    print(f"{'Preserved' if existed else 'Downloaded'}: {destination}", flush=True)

download("https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/main/gear_sonic/data/human/human_joints_info.pkl", root / "gear_sonic/data/human/human_joints_info.pkl", "4de0bae69caf31e8829a2d3e8adecd887f29115af60a0b8d59237dfbfea1c975")
for name, relative in (("sonic_v1_1/model_encoder.onnx", "policy/sonic_v1_1/model_encoder.onnx"), ("sonic_v1_1/model_decoder.onnx", "policy/sonic_v1_1/model_decoder.onnx"), ("sonic_v1_1/observation_config.yaml", "policy/sonic_v1_1/observation_config.yaml"), ("planner_sonic.onnx", "planner/target_vel/V2/planner_sonic.onnx")):
    download(f"https://huggingface.co/nvidia/GEAR-SONIC/resolve/{revision}/{name}?download=true", root / "gear_sonic_deploy" / relative)
manifest_path = manifest_dir / f"download-manifest-{manifest['created_ns']}.json"
with manifest_path.open("x") as output:
    json.dump(manifest, output, indent=2)
    output.write("\n")
print(f"Asset manifest: {manifest_path}")
PY

cmake -S "$repo_root/gear_sonic_deploy" -B /opt/sonic-isaac-deps/build-g1 \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DTensorRT_ROOT=/usr -DTensorRT_INCLUDE_DIR=/usr/include/x86_64-linux-gnu \
    -DTENSORRT_LIBRARY_DIR=/usr/lib/x86_64-linux-gnu -DCUDAToolkit_ROOT=/usr/local/cuda-12.8
cmake --build /opt/sonic-isaac-deps/build-g1 --target g1_deploy_onnx_ref -j "$jobs"
policy_binary="$repo_root/gear_sonic_deploy/target/release/g1_deploy_onnx_ref"
[[ -x "$policy_binary" ]]
ldd "$policy_binary"
if ldd "$policy_binary" | grep -q 'not found'; then
    printf 'The built controller has unresolved shared libraries.\n' >&2; exit 1
fi
printf '\nBuilt %s; no controller or simulator was launched.\n' "$policy_binary"
printf '%s\n' \
    'Use these environment settings in the existing launcher/container session:' \
    "export CYCLONEDDS_HOME='$dds_prefix'" \
    'export TensorRT_ROOT=/usr' \
    'export CUDAToolkit_ROOT=/usr/local/cuda-12.8' \
    'export onnxruntime_ROOT=/opt/onnxruntime' \
    "export LD_LIBRARY_PATH='$dds_prefix/lib:/opt/onnxruntime/lib:/usr/local/cuda-12.8/lib64':\${LD_LIBRARY_PATH:-}"
