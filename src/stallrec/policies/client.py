"""The workers' side of the policy server."""

from __future__ import annotations

import os
import pickle

import numpy as np

from .spec import PolicySpec


class PolicyClient:
    def __init__(self, address: str, spec: PolicySpec, timeout_s: int = 300):
        import zmq

        self.socket = zmq.Context.instance().socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_s * 1000)
        self.socket.connect(address)
        self.spec = spec
        self.stream, self.fresh = None, False

    def begin(self, stream: str) -> None:
        """Start a rollout. For a policy with a memory, the next call starts from an empty one."""
        self.stream, self.fresh = f"{stream}:{os.getpid()}", True

    def chunk(self, obs: dict, seed: int, warm: bool = False) -> list[dict]:
        """One query. warm: only rebuild the memory, the actions are dropped."""
        context = {}
        if self.spec.stateful:
            if self.stream is None:
                raise RuntimeError("begin() a rollout before the first query")
            context = {"stream": self.stream, "reset": self.fresh, "warm": warm}
            self.fresh = False
        self.socket.send(pickle.dumps((obs, seed, context)))
        reply = pickle.loads(self.socket.recv())  # zmq.Again after the timeout: the worker exits
        if isinstance(reply, BaseException):
            raise RuntimeError("policy server") from reply  # noqa: TRY004
        return [{k: np.asarray(v, dtype=np.float32) for k, v in a.items()} for a in reply]
