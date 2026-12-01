# Task compatibility limitations

## OpenThoughts-TBLite 2.0

Known environment issues in the AgentCore evaluation of OpenThoughts-TBLite 2.0.
Task sources are pinned to
[`f075e463`](https://github.com/open-thoughts/OpenThoughts-TBLite/tree/f075e463472c7790b85793b392dff1fff20cc0e3).

| Task | Attribution | Evidence and impact | Current handling |
|---|---|---|---|
| [reverse-engineer-stack-vm] | AgentCore Runtime: ARM64-only execution | The original verifier pins the SHA256 of an x86-64 validator binary. The x86-64 build matches; the ARM64 build has a different checksum and fails the integrity check. | Record as incompatible with the current platform architecture. |
| [systemd-log-monitoring] | Original task image: incomplete systemd environment | The instruction assumes systemd is preinstalled. Its `debian:bookworm-slim` Dockerfile does not install or start systemd. The evaluated container runs sandboxd as PID 1, so installing `systemctl` alone does not provide a running service manager. | Defer image changes. |

For `systemd-log-monitoring`, running a corrected image with systemd on AgentCore
has not been validated; the confirmed issue is the missing task environment.

[reverse-engineer-stack-vm]: https://github.com/open-thoughts/OpenThoughts-TBLite/tree/f075e463472c7790b85793b392dff1fff20cc0e3/reverse-engineer-stack-vm
[systemd-log-monitoring]: https://github.com/open-thoughts/OpenThoughts-TBLite/tree/f075e463472c7790b85793b392dff1fff20cc0e3/systemd-log-monitoring

## Terminal-Bench 2.0

The subsets in [`subsets/`](subsets) pin `terminal-bench/terminal-bench-2` at
dataset content hash `c6fc2e23`. They include the 61 of its 89 tasks whose
reference solution passed its verifier on an AgentCore microVM (arm64, one
container per session, sandboxd as PID 1, no added capabilities). That oracle
run used the same-named tasks from the original Terminal-Bench repository, so
a Terminal-Bench 2.0 revision of a task can still differ.

| Tasks | Reason excluded |
|---|---|
| `configure-git-webserver`, `git-multibranch`, `kv-store-grpc`, `mailman`, `nginx-request-logging`, `password-recovery`, `pypi-server`, `reshard-c4-data`, `sam-cell-seg`, `torch-tensor-parallelism`, `winning-avg-corewars` | The reference solution failed its verifier on the microVM but passed on an x86 Docker host. `mailman`, `nginx-request-logging` and `configure-git-webserver` start services through an init system. |
| `build-cython-ext`, `build-pmars`, `build-pov-ray`, `caffe-cifar-10`, `gcode-to-text`, `make-doom-for-mips`, `make-mips-interpreter`, `mcmc-sampling-stan`, `protein-assembly`, `rstan-to-pystan` | The reference solution failed its verifier on the microVM and on an x86 Docker host. |
| `mteb-leaderboard`, `mteb-retrieve` | The arm64 image was about 6.7 GB, over the 2 GB limit of platform version V1. `deploy.py` uses V2 (10 GB), but these tasks have not been validated there. |
| `qemu-alpine-ssh`, `qemu-startup` | The arm64 image build failed, and the tasks boot an x86 guest under `qemu-system-x86`. |
| `install-windows-3-11` | Boots an x86 guest under `qemu-system-x86`; not validated. |
| `fix-git`, `headless-terminal` | Not yet validated on a microVM. |

The task images carry Terminal-Bench's notice that benchmark data should not
appear in training corpora. Training on the `train` subset makes scores on
these tasks incomparable with published Terminal-Bench 2.0 results.
