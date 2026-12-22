"""What the environment workers need to know about a policy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicySpec:
    chunk: int  # actions carried out per query
    stateful: bool = False  # keeps a memory over the episode
    history: int = 0  # observations per query (0: the current one only)
    stride: int = 1  # steps between them

    @property
    def window(self) -> int:
        """Steps the observation window spans."""
        return (self.history - 1) * self.stride + 1 if self.history else 0


SPECS = {
    "gr00t": PolicySpec(chunk=16),
    "pi05": PolicySpec(chunk=50),
    "reki": PolicySpec(chunk=20, stateful=True),
    "xr1": PolicySpec(chunk=16, history=4, stride=2),
}
