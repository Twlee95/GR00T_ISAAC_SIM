FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES
ARG TENSORRT_VERSION=10.13.3.9-1+cuda12.9
ARG ONNXRUNTIME_VERSION=1.16.3

RUN apt-get update && apt-get install -y \
    python3.12 python3.12-venv python3.12-dev \
    ca-certificates git git-lfs wget curl just clang build-essential cmake pkg-config \
    libyaml-cpp-dev libeigen3-dev libmsgpack-dev libzmq3-dev cppzmq-dev \
    nlohmann-json3-dev libgtest-dev zlib1g-dev libssl-dev \
    libgl1 libglu1-mesa libegl1 libglib2.0-0 libxrandr2 libxinerama1 libxcursor1 libxi6 libvulkan1 libxt6 \
 && rm -rf /var/lib/apt/lists/*

# Add compiler/headers to the existing CUDA runtime, not drivers or a full toolkit.
RUN apt-get update && apt-get install -y --no-install-recommends --no-upgrade --no-remove \
    cuda-nvcc-12-8 cuda-cudart-dev-12-8 \
    libnvinfer10=${TENSORRT_VERSION} libnvinfer-dev=${TENSORRT_VERSION} \
    libnvinfer-headers-dev=${TENSORRT_VERSION} libnvinfer-headers-plugin-dev=${TENSORRT_VERSION} \
    libnvinfer-plugin10=${TENSORRT_VERSION} libnvinfer-plugin-dev=${TENSORRT_VERSION} \
    libnvinfer-lean10=${TENSORRT_VERSION} libnvinfer-lean-dev=${TENSORRT_VERSION} \
    libnvinfer-dispatch10=${TENSORRT_VERSION} libnvinfer-dispatch-dev=${TENSORRT_VERSION} \
    libnvinfer-vc-plugin10=${TENSORRT_VERSION} libnvinfer-vc-plugin-dev=${TENSORRT_VERSION} \
    libnvonnxparsers10=${TENSORRT_VERSION} libnvonnxparsers-dev=${TENSORRT_VERSION} \
 && rm -rf /var/lib/apt/lists/*

RUN curl --fail --location --retry 3 \
    "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}.tgz" \
    --output /tmp/onnxruntime.tgz \
 && tar -xzf /tmp/onnxruntime.tgz -C /opt \
 && mv "/opt/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}" /opt/onnxruntime \
 && rm /tmp/onnxruntime.tgz

# The named context is supplied by Compose; copy the matching SDK DDS ABI.
COPY --from=wbc gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/include/ /opt/sonic-isaac-deps/cyclonedds-unitree/include/
COPY --from=wbc gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/x86_64/ /opt/sonic-isaac-deps/cyclonedds-unitree/lib/
COPY --from=wbc external_dependencies/unitree_sdk2_python/ /opt/unitree_sdk2_python/
RUN mkdir -p /opt/sonic-isaac-deps/cyclonedds-unitree/bin

ENV TensorRT_ROOT=/usr \
    CUDAToolkit_ROOT=/usr/local/cuda-12.8 \
    onnxruntime_ROOT=/opt/onnxruntime \
    CYCLONEDDS_HOME=/opt/sonic-isaac-deps/cyclonedds-unitree
ENV LD_LIBRARY_PATH=/opt/sonic-isaac-deps/cyclonedds-unitree/lib:/opt/onnxruntime/lib:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH}

RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --upgrade pip

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.10.0+cu128 torchvision==0.25.0+cu128 --index-url https://download.pytorch.org/whl/cu128

RUN git clone --branch v3.0.0-beta2 --depth 1 https://github.com/isaac-sim/IsaacLab.git /opt/IsaacLab \
 && cd /opt/IsaacLab && ./isaaclab.sh -i

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install uv==0.12.5 && uv python install 3.10

COPY requirements.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt --extra-index-url https://pypi.nvidia.com

COPY requirements-sonic.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps -r /tmp/requirements-sonic.txt \
 && pip install --no-deps --no-build-isolation /opt/unitree_sdk2_python \
 && python -c 'import cyclonedds, unitree_sdk2py; from unitree_sdk2py.core.channel import ChannelFactoryInitialize'

COPY check-sonic-deps.sh /usr/local/bin/check-sonic-deps
RUN chmod +x /usr/local/bin/check-sonic-deps && check-sonic-deps

WORKDIR /opt/IsaacLab
