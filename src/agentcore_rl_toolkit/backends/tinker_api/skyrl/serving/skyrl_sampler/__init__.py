"""vLLM plugins that make ``vllm serve`` SkyRL's external sampler, with LoRA refresh, on any serving hardware.

Start stock ``vllm serve`` with ``--middleware skyrl_sampler.ModelResolver`` and
``--worker-extension-cls skyrl_sampler.WeightRefreshWorker`` (this package's parent directory on
``PYTHONPATH``, so ``skyrl_sampler`` is the only name it adds),
configured by environment variables (see ``config.load_settings``).

SkyRL's ``--external-inference-url`` client samples with ``model=<model_id>_<ckpt>``.
The first request naming a new version triggers a refresh: every node downloads SkyRL's
sampler archive from S3 and merges it into its own immutable base on CPU, then every
replica stages and copies the weights. Workers retain parameter objects and compiled
graphs. Only a failure while workers copy the weights leaves serving unavailable until restart.

With multi-node data parallelism, headless nodes have no API server: one worker per
node (rank 0 of its first data-parallel engine) runs ``python -m skyrl_sampler.prepare`` as a
child process, and other workers on that node read its result file.
Merged checkpoints never leave the node that wrote them.

| Module | Runs in | Contents |
|---|---|---|
| ``config`` | Every process | Settings and shared names |
| ``merge`` | Preparation child | Delta and full LoRA merges by base checkpoint tensor name, published atomically |
| ``prepare`` | Preparation child; workers | S3 download and merge; the node leader's child process and status files |
| ``worker`` | Every vLLM worker | ``WeightRefreshWorker``: check, stage and copy weights to devices |
| ``neuron`` | Every vLLM worker | ``WeightRefreshWorker.loader`` for vLLM-Neuron: weight loading, serving checks |
| ``middleware`` | API server | ``ModelResolver``: version resolution, rollout routing, refresh orchestration |

No module is model-specific: adapters name the base checkpoint's tensors, and the resident
model's own ``load_weights`` mappings decide packing and sharding. Only ``neuron`` depends on the
serving platform; ``serving/vllm_neuron/serve.sh`` launches this package on AWS Trainium.
"""

from .config import load_settings
from .middleware import ModelResolver
from .worker import WeightRefreshWorker

__all__ = ["ModelResolver", "WeightRefreshWorker", "load_settings"]
