"""LiveBrowseComp's blocklist and encrypted payloads (no network)."""

import base64
import hashlib

import pytest
from search_agent.livebrowsecomp.models import InvocationRequest
from search_agent.livebrowsecomp.tasks import CANARY
from search_agent.livebrowsecomp.tools import BLOCKLIST


def encrypt(plaintext: str) -> str:  # the dataset's XOR scheme is its own inverse
    data = plaintext.encode()
    key = hashlib.sha256(CANARY.encode()).digest()
    key = key * (len(data) // 32) + key[: len(data) % 32]
    return base64.b64encode(bytes(a ^ b for a, b in zip(data, key, strict=True))).decode()


@pytest.mark.parametrize(
    "url",
    [
        "https://livebrowsecomp.github.io/",
        "https://github.com/LiveBrowseComp/LiveBrowseComp",
        "https://raw.githubusercontent.com/Forival/LiveBrowseComp/main/data.json",
        "https://arxiv.org/abs/2605.28721v2",
        "https://hf.co/datasets/Forival/LiveBrowseComp",
    ],
)
def test_benchmark_sources_are_blocked(url):
    assert BLOCKLIST.url(url)


def test_canary_and_other_pages():
    assert BLOCKLIST.text("canary GUID LiveBrowseComp:7a3f9c21-4e6b")
    assert not BLOCKLIST.url("https://en.wikipedia.org/wiki/Entity")


def test_encrypted_payloads_are_decrypted_in_memory():
    q, a = "Which river is described by these clues?", "The Danube"
    request = InvocationRequest(question=encrypt(q), gold=encrypt(a), encrypted=True, _config={"model_id": "m"})
    assert (request.question, request.gold) == (q, a)
    assert InvocationRequest(question=q, _config={"model_id": "m"}).question == q
