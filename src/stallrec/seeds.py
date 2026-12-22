"""Seeds. All arms of a stall share the policy seed of rollout j, and the seed of a policy call
depends only on the rollout and on the index of the call, not on which worker asks first."""

from __future__ import annotations

import zlib

FIRST_ONLINE = 100  # online rollout j uses index 100 + j; the timed study uses j


def policy_seed(task: str, episode: int, j: int) -> int:
    # "c4" is the internal name of the first experiment; it is part of every stored seed
    return zlib.crc32(f"c4:{task}:{episode}:{j}".encode()) & 0x7FFFFFFF


def call_seed(seed: int, call: int) -> int:
    return zlib.crc32(f"{seed}:{call}".encode()) & 0x7FFFFFFF
