"""Run stored rollouts again and keep the simulator state of every step, for the stills of Figures 1
and 5 (the stored records hold outcomes only). The stored records are read, never changed; the
output says whether the new rollout ended as the stored one did.

  python -m stallrec.sim.film --run gr00t_10p_fresh --task PreSoakPan --episode 51 \\
      --rollouts original home_0 requery_0 continue_0

Then stallrec/figures/stills.py renders the images. The rollouts need the policy server."""

from __future__ import annotations

import argparse
import json

import numpy as np

from ..config import OUTPUTS, get_run
from ..plans import CONTINUING
from ..policies.client import PolicyClient
from ..policies.spec import SPECS
from ..records import read_json
from .episode import Episode
from .replay import Replayer
from .rollouts import closes, run_continue, run_recovery
from .video import Recorder

FILM = OUTPUTS / "film"


class FilmedEpisode(Episode):
    """Logs every state. RoboCasa draws running water by changing colours, so these are kept too."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log = {k: [] for k in ("qpos", "qvel", "grip", "rgba_t", "geom_rgba", "site_rgba")}
        self._log(False)

    def _log(self, closed: bool) -> None:
        q, v = self.state()
        self.log["qpos"].append(q)
        self.log["qvel"].append(v)
        self.log["grip"].append(float(closed))
        m = self.native.sim.model._model
        for name in ("geom_rgba", "site_rgba"):
            if not self.log[name] or not np.array_equal(self.log[name][-1], getattr(m, name)):
                break
        else:
            return
        self.log["rgba_t"].append(self.t)
        self.log["geom_rgba"].append(m.geom_rgba.copy())
        self.log["site_rgba"].append(m.site_rgba.copy())

    def step(self, action: dict, render: bool = True) -> bool:
        won = super().step(action, render)
        self._log(closes(action))
        return won

    def set_state(self, qpos, qvel) -> None:
        super().set_state(qpos, qvel)
        self.log["qpos"][-1], self.log["qvel"][-1] = self.state()


class FilmingReplayer(Replayer):
    def reset(self, rec: dict, meta: dict, trace: dict):
        self.drop_env()
        self.episode = super().reset(rec, meta, trace)
        return self.episode


def main() -> None:
    import mujoco

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--rollouts", nargs="+", default=["original"], help="original, or <arm>_<j>")
    ap.add_argument("--policy", default="tcp://127.0.0.1:5555")
    args = ap.parse_args()
    run = get_run(args.run)
    replayer = FilmingReplayer(run, allow_rounding=True, episode_class=FilmedEpisode)
    name = f"{args.task}_{args.episode:03d}"
    FILM.mkdir(parents=True, exist_ok=True)
    policy = None
    for rollout in args.rollouts:
        if rollout == "original":
            rec, meta, trace = replayer.load(args.task, args.episode)
            ep = replayer.reset(rec, meta, trace)
            if ep is None:
                raise SystemExit("the rebuilt scene does not match the stored reset")
            replayer.replay(ep, trace, len(trace["actions"]))
            stored, new = rec, {"success": ep.success_step is not None, "end_step": ep.t, "recoveries": []}
            arm = "original"
        else:
            arm, j = rollout.rsplit("_", 1)
            stored = read_json(run.rollout_path(args.task, args.episode, arm, int(j)))
            item = {
                k: stored[k]
                for k in (
                    "task",
                    "episode",
                    "arm",
                    "j",
                    "start",
                    "alarm",
                    "threshold",
                    "policy_seed",
                    "original_success",
                )
            }
            item["first_call"] = stored.get("first_call", 0)
            policy = policy or PolicyClient(args.policy, SPECS[run.policy])
            function = run_continue if arm in CONTINUING else run_recovery
            new = function(run, item, policy, replayer, Recorder(False))
        ep = replayer.episode
        mujoco.mj_saveModel(ep.native.sim.model._model, str(FILM / f"{name}.mjb"), None)
        np.savez_compressed(FILM / f"{name}__{arm}.npz", **{k: np.array(v) for k, v in ep.log.items()})
        (FILM / f"{name}__{arm}.json").write_text(json.dumps(new))
        same = new["success"] == stored["success"]
        print(
            f"{name} {rollout}: success={new['success']} at step {new['end_step']}, "
            f"{'as' if same else 'NOT as'} in the record ({stored.get('end_step', stored.get('steps'))})",
            flush=True,
        )


if __name__ == "__main__":
    main()
