"""Sandbox SDK: run programs in arbitrary Docker images on AgentCore Runtime.

Pairs with ``agentcore-sandboxd`` (see ``sandboxd/`` at the repo root), which
owns foreground/background commands and their persisted results.
"""

from .client import ExecError, ExecHandle, ExecTimeoutError, Sandbox, SandboxClient
from .preopen import ClaimedSession, SandboxPreopener, max_idle_from_lifetime
from .types import ExecResult, SandboxProtocolError

__all__ = [
    "SandboxClient",
    "Sandbox",
    "ExecResult",
    "ExecHandle",
    "ExecError",
    "ExecTimeoutError",
    "SandboxProtocolError",
    "SandboxPreopener",
    "max_idle_from_lifetime",
    "ClaimedSession",
]
