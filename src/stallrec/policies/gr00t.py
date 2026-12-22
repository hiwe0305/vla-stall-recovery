"""GR00T N1.5 (robocasa-benchmark/Isaac-GR00T): 16 actions per query, 4 denoising steps."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np


class Gr00t:
    def __init__(self, path: Path):
        from gr00t.experiment.data_config import DATA_CONFIG_MAP
        from gr00t.model.policy import Gr00tPolicy

        config = DATA_CONFIG_MAP["panda_omron"]
        self.policy = Gr00tPolicy(
            model_path=str(path),
            modality_config=config.modality_config(),
            modality_transform=config.transform(),
            embodiment_tag="new_embodiment",
            denoising_steps=4,
        )

    def chunk(self, obs: dict, seed: int) -> list[dict]:
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        batch = {
            k: np.asarray(v).reshape(1) if k.startswith("annotation") else np.asarray(v)[None, None]
            for k, v in obs.items()
        }
        with torch.inference_mode():
            out = {k: np.asarray(v)[0] for k, v in self.policy.get_action(batch).items()}
        return [{k: v[i] for k, v in out.items()} for i in range(len(next(iter(out.values()))))]
