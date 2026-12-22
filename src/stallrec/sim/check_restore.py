"""Does this installation reproduce the stored records? No policy and no model weights needed.

  python -m stallrec.sim.check_restore --run gr00t_10p_fresh --task PreSoakPan --episode 51

Replays an original episode to its alarm, compares the simulator state on the way, drives the robot
home, and compares the return with the one in the stored Home rollouts."""

from __future__ import annotations

import argparse

from ..config import get_run, protocol
from ..records import load_rollouts, valid
from .motion import return_to
from .replay import Replayer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="gr00t_10p_fresh")
    ap.add_argument("--task", default="PreSoakPan")
    ap.add_argument("--episode", type=int, default=51)
    args = ap.parse_args()
    run = get_run(args.run)
    stored = next(
        (
            r
            for r in load_rollouts(run)
            if valid(r) and r["arm"] == "home" and (r["task"], r["episode"]) == (args.task, args.episode)
        ),
        None,
    )
    if stored is None:
        raise SystemExit("no stored Home rollout for this episode")
    replayer = Replayer(run, allow_rounding=True)
    rec, meta, trace = replayer.load(args.task, args.episode)
    ep = replayer.reset(rec, meta, trace)
    if ep is None:
        raise SystemExit("FAILED: the reset differs from the record (check the versions in scripts/setup_simulator.sh)")
    print("reset:", "identical" if ep.hash == rec["state_hash"] else "equal up to rounding")
    ep.limit = rec["horizon"]
    _, worst = replayer.replay(ep, trace, stored["start"])
    print(f"replay to step {stored['start']}: largest drift between stored states {worst:.2g}")
    now = return_to(ep, trace["states"][0][0], trace["actions"][stored["start"] - 1], protocol()["return"])
    before = stored["recoveries"][0]
    print(
        f"return: {now['steps']} steps, {100 * now['pos_err_m']:.1f} cm from home "
        f"(record: {before['steps']} steps, {100 * before['pos_err_m']:.1f} cm)"
    )


if __name__ == "__main__":
    main()
