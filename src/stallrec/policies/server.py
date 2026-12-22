"""Policy server: one process holds the model on the GPU and answers the environment workers.

  python -m stallrec.policies.server --run gr00t_full --port 5555

Run it with the Python of the policy's own environment (docs/SIMULATION.md); the workers stay in
the simulator environment. The seed is set before each call, so the actions of a rollout do not
depend on how the requests of different workers interleave.

Messages are pickled: the server listens on 127.0.0.1 only. Do not expose the port."""

from __future__ import annotations

import argparse
import pickle

import numpy as np

from ..config import CHECKPOINTS, get_run


def load_policy(name: str, checkpoint: str):
    path = CHECKPOINTS / checkpoint
    if name == "gr00t":
        from .gr00t import Gr00t as Policy
    elif name == "pi05":
        from .pi05 import Pi05 as Policy
    elif name == "reki":
        from .reki import Reki as Policy
    elif name == "xr1":
        from .xr1 import XiaomiRobotics1 as Policy
    else:
        raise SystemExit(f"unknown policy {name!r}")
    return Policy(path)


def main() -> None:
    import zmq

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="a run of configs/runs.toml: its policy and checkpoint")
    ap.add_argument("--port", type=int, default=5555)
    args = ap.parse_args()
    run = get_run(args.run)
    policy = load_policy(run.policy, run.checkpoint)
    socket = zmq.Context.instance().socket(zmq.REP)
    socket.bind(f"tcp://127.0.0.1:{args.port}")
    print(f"ready on {args.port}", flush=True)
    while True:
        obs, seed, context = pickle.loads(socket.recv())
        try:
            # plain lists: arrays pickled under numpy 2 do not load under the workers' numpy 1
            reply = [{k: np.asarray(v).tolist() for k, v in a.items()} for a in policy.chunk(obs, seed, **context)]
        except Exception as error:  # noqa: BLE001  one bad request must not stop the server
            print(f"error: {error!r}", flush=True)
            reply = RuntimeError(repr(error))
        socket.send(pickle.dumps(reply))


if __name__ == "__main__":
    main()
