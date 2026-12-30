# syntax=docker/dockerfile:1
# Image of the vLLM-Neuron sampler: AWS's vLLM-Neuron container for Neuron SDK 2.34.1 (the Neuron
# runtime, compiler and vLLM 0.32.0 on Python 3.14), vLLM-Neuron from vllm-project/vllm-neuron#131
# (Qwen3.5 hybrid models with RL rollout support) in place of the container's release, ART's merge
# dependencies and the serving folder (skyrl_sampler + vllm_neuron). Weights, merged checkpoints and
# the compile cache are mounted. The host still needs a compatible Neuron driver (validated:
# aws-neuronx-dkms 2.32.27.0); see README.md#container-image.
#
#   docker build -f vllm_neuron/Dockerfile -t art-vllm-neuron serving/
# (context: the serving folder). To build another vLLM-Neuron revision, set VLLM_NEURON_REPO and
# VLLM_NEURON_COMMIT (a full commit SHA), or pass a checkout with
# --build-context vllm-neuron-src=/path/to/vllm-neuron.
ARG BASE_IMAGE=public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.4.0-neuronx-py314-sdk2.34.1-ubuntu26.04@sha256:02ac2a8daa063e42841ef2602cbf90808cdb5d07de5498d701ed66876388a453
ARG VLLM_NEURON_REPO=https://github.com/vllm-project/vllm-neuron.git
ARG VLLM_NEURON_COMMIT=b3dc962c5061558fa3103cc7a37c0efa0ede1151

# The head of vllm-project/vllm-neuron#131 that this image was validated with (refs/pull/131/head in
# the upstream repository); BuildKit checks out exactly this commit.
FROM scratch AS vllm-neuron-src
ARG VLLM_NEURON_REPO VLLM_NEURON_COMMIT
ADD ${VLLM_NEURON_REPO}#${VLLM_NEURON_COMMIT} /

FROM ${BASE_IMAGE}

ARG VLLM_NEURON_REPO VLLM_NEURON_COMMIT
LABEL org.opencontainers.image.description="ART SkyRL external sampler on vLLM-Neuron" \
      vllm-neuron.source="${VLLM_NEURON_REPO}" vllm-neuron.commit="${VLLM_NEURON_COMMIT}"
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# vLLM-Neuron, installed as a package over the container's release so vLLM finds its platform plugin.
# --no-deps keeps the container's Neuron and vLLM packages. ART's CPU merges need peft (and its
# accelerate); the build fails if the server's imports cannot load.
RUN --mount=type=bind,from=vllm-neuron-src,target=/tmp/vllm-neuron,rw \
    pip install --no-deps /tmp/vllm-neuron \
    && pip install --no-deps peft==0.18.1 accelerate==1.15.0 \
    && python -c "from importlib.metadata import entry_points, version; \
assert [e for e in entry_points(group='vllm.platform_plugins') if e.name == 'neuron']; \
import torch_xla, neuronxcc, peft, boto3, safetensors, vllm.entrypoints.openai.api_server; \
print('vllm', version('vllm'), 'vllm-neuron', version('vllm-neuron'), 'peft', peft.__version__)"

COPY skyrl_sampler /opt/art/serving/skyrl_sampler
COPY vllm_neuron /opt/art/serving/vllm_neuron

# Mount points: the model and merged checkpoints (one file system) and the compile caches. Compiled
# graphs reference NKI kernel binaries by absolute path, so the NKI cache lives in /cache too.
ENV NEURON_LIBTORCH_CACHE_ROOT=/cache/neuron VLLM_CACHE_ROOT=/cache/vllm NKI_COMPILE_CACHE_URL=/cache/nki \
    HOME=/home/art
# The sampler runs as "art" with UID 1000 (an "ubuntu" user of the base image with that UID is removed).
RUN if id -u ubuntu >/dev/null 2>&1; then userdel --remove ubuntu; fi \
    && useradd --create-home --uid 1000 art && install -d -o art -g art /cache /cache/neuron /cache/vllm /cache/nki
# The base image's health check and entrypoint are for SageMaker hosting.
HEALTHCHECK NONE
WORKDIR /home/art
USER art
ENTRYPOINT ["bash", "/opt/art/serving/vllm_neuron/serve.sh"]
CMD []
