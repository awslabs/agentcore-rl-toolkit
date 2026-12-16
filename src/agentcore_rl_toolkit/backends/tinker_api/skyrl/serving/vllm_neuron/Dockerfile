# syntax=docker/dockerfile:1
# Image of the vLLM-Neuron sampler: the Neuron runtime, compiler and Python environment of
# requirements.lock, vLLM-Neuron from vllm-project/vllm-neuron#131 (Qwen3.5 hybrid models with RL
# rollout support), and the serving folder (skyrl_sampler + vllm_neuron). Weights, merged
# checkpoints and the compile cache are mounted. The host still needs a compatible Neuron driver
# (validated: aws-neuronx-dkms 2.31.7.0); see README.md#container-image.
#
#   docker build -f vllm_neuron/Dockerfile -t art-vllm-neuron serving/
# (context: the serving folder). To build another vLLM-Neuron revision, set VLLM_NEURON_REPO and
# VLLM_NEURON_COMMIT (a full commit SHA), or pass a checkout with
# --build-context vllm-neuron-src=/path/to/vllm-neuron.
ARG VLLM_NEURON_REPO=https://github.com/vllm-project/vllm-neuron.git
ARG VLLM_NEURON_COMMIT=178ec60ecc52f1ff74312f30f4d4e160bf46f174

# The head commit of vllm-project/vllm-neuron#131 (refs/pull/131/head in the upstream repository);
# BuildKit checks out exactly this commit.
FROM scratch AS vllm-neuron-src
ARG VLLM_NEURON_REPO VLLM_NEURON_COMMIT
ADD ${VLLM_NEURON_REPO}#${VLLM_NEURON_COMMIT} /

FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

ARG VLLM_NEURON_REPO VLLM_NEURON_COMMIT
LABEL org.opencontainers.image.description="ART SkyRL external sampler on vLLM-Neuron" \
      vllm-neuron.source="${VLLM_NEURON_REPO}" vllm-neuron.commit="${VLLM_NEURON_COMMIT}"
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Neuron runtime and tools at the AMI's versions (Neuron SDK 2.33.0).
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
      python3.12 python3.12-venv \
    && curl -fsSL https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB \
      | gpg --dearmor -o /usr/share/keyrings/neuron.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com noble main" \
      > /etc/apt/sources.list.d/neuron.list \
    && apt-get update && apt-get install -y --no-install-recommends \
      aws-neuronx-runtime-lib=2.35.30.0-d2725ccb8 \
      aws-neuronx-collectives=2.35.43.0-354ad3064 \
      aws-neuronx-tools=2.33.38.0-f874d5618 \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:/opt/aws/neuron/bin:$PATH
COPY vllm_neuron/requirements.lock /tmp/requirements.lock
RUN python3.12 -m venv $VIRTUAL_ENV \
    && pip install --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com -r /tmp/requirements.lock \
    && rm /tmp/requirements.lock

# vLLM-Neuron, installed as a package so vLLM finds its platform plugin. It is pure Python; pip
# builds it in an isolated environment because it needs setuptools<80.
RUN --mount=type=bind,from=vllm-neuron-src,target=/tmp/vllm-neuron,rw \
    pip install --no-deps /tmp/vllm-neuron \
    && python -c "from importlib.metadata import entry_points, version; \
assert [e for e in entry_points(group='vllm.platform_plugins') if e.name == 'neuron']; \
print('vllm', version('vllm'), 'vllm-neuron', version('vllm-neuron'))"

# Shared libraries that the AMI provides and the sampler loads: libpython (torch-xla), libarchive
# (neuronx-cc), and libgomp and libtbb (numba). The build fails if the server's imports cannot load.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libpython3.12t64 libarchive13t64 libgomp1 libtbb12 \
    && rm -rf /var/lib/apt/lists/* \
    && python -c "import cv2, torch_xla, neuronxcc, peft, boto3, vllm.entrypoints.openai.api_server; \
print('cv2', cv2.__version__, 'torch_xla', torch_xla.__version__, 'peft', peft.__version__)"

COPY skyrl_sampler /opt/art/serving/skyrl_sampler
COPY vllm_neuron /opt/art/serving/vllm_neuron

# Mount points: the model and merged checkpoints (one file system) and the compile caches. Compiled
# graphs reference NKI kernel binaries by absolute path, so the NKI cache lives in /cache too.
ENV NEURON_LIBTORCH_CACHE_ROOT=/cache/neuron VLLM_CACHE_ROOT=/cache/vllm NKI_COMPILE_CACHE_URL=/cache/nki \
    HOME=/home/art
# The base image's "ubuntu" user holds UID 1000; the sampler runs as "art" with that UID.
RUN userdel --remove ubuntu && useradd --create-home --uid 1000 art && install -d -o art -g art /cache /cache/neuron /cache/vllm /cache/nki
USER art
ENTRYPOINT ["bash", "/opt/art/serving/vllm_neuron/serve.sh"]
