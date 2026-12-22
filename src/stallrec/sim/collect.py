"""Collect the rollouts of a run. Start the policy server first (stallrec/policies/server.py).

  python -m stallrec.sim.collect --run gr00t_10p --study originals
  python -m stallrec.sim.collect --run gr00t_10p --study rollouts --worker 0/8

Every item is one file, and items with a file are skipped, so a run can be stopped and resumed and
several workers can share it. scripts/collect.sh starts the server and the workers."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
import zlib

from ..config import CONFIGS, OUTPUTS, get_run
from ..plans import CONTINUING, online_items, timed_items
from ..policies.client import PolicyClient
from ..policies.spec import SPECS
from ..records import load_episodes, read_json, write_atomic
from .replay import Replayer
from .rollouts import run_continue, run_original, run_recovery, run_timed
from .video import Recorder


def mine(task: str, episode: int, worker: tuple[int, int]) -> bool:
    """A fixed split by episode, so that a restart does not move items between workers."""
    return zlib.crc32(f"{task}:{episode}".encode()) % worker[1] == worker[0]


def collect_originals(run, args) -> int:
    from robocasa.utils.dataset_registry_utils import get_task_horizon

    seeds = read_json(CONFIGS / "seeds" / run.seeds)["tasks"]
    for task in run.tasks:
        if seeds[task]["horizon"] != get_task_horizon(task):
            sys.exit(f"{task}: the step limit of the seed file is not RoboCasa's")
    todo = [
        (t, e)
        for e in range(run.episodes)
        for t in run.tasks
        if mine(t, e, args.worker) and not (run.episodes_dir / t / f"{e:03d}.json").exists()
    ]
    print(f"{run.name} originals: {len(todo)} to do", flush=True)
    policy = PolicyClient(args.policy, SPECS[run.policy]) if todo else None
    for task, e in todo[: args.max_items or None]:
        video = Recorder(args.video)
        r = run_original(run, task, seeds[task]["episodes"][e], seeds[task]["horizon"], policy, video)
        video.save(OUTPUTS / "videos" / run.name / "episodes" / task / f"{e:03d}.mp4")
        print(f"{task} {e:03d} success={r['success']} steps={r['steps']}", flush=True)
    return len(todo)


def collect_rollouts(run, args) -> int:
    missing = [t for t in run.tasks if len(load_episodes(run).get(t, [])) < run.episodes]
    if missing:  # the alarm threshold needs all of them
        sys.exit(f"original episodes missing for {missing}: run --study originals first")
    items = online_items(run) if args.study == "rollouts" else timed_items(run)

    def path(i):
        return run.rollout_path(i["task"], i["episode"], i["arm"], i["j"], args.study)

    todo = [
        i
        for i in items
        if mine(i["task"], i["episode"], args.worker)
        and not path(i).exists()
        and (not args.arms or i["arm"] in args.arms.split(","))
    ]
    print(f"{run.name} {args.study}: {len(todo)} to do of {len(items)}", flush=True)
    policy = PolicyClient(args.policy, SPECS[run.policy]) if todo else None
    replayer = Replayer(run, args.allow_rounding)
    for item in todo[: args.max_items or None]:
        video = Recorder(args.video)
        function = run_timed if args.study == "timed" else run_continue if item["arm"] in CONTINUING else run_recovery
        try:
            r = function(run, item, policy, replayer, video)
        except Exception as error:  # noqa: BLE001  one bad item must not stop the others
            traceback.print_exc()
            replayer.drop_env()
            r = {
                **item,
                "success": False,
                "excluded": False,
                "replay_ok": False,
                "error": f"{type(error).__name__}: {error}",
            }
        write_atomic(path(item), json.dumps(r))
        video.save(OUTPUTS / "videos" / path(item).relative_to(run.dir.parent).with_suffix(".mp4"))
        print(
            f"{item['task']} {item['episode']:03d} {item['arm']} {item['j']} "
            f"success={r['success']} replay_ok={r['replay_ok']}",
            flush=True,
        )
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--study", choices=("originals", "rollouts", "timed"), required=True)
    ap.add_argument("--arms", help="only these arms, comma separated")
    ap.add_argument("--policy", default="tcp://127.0.0.1:5555", help="address of the policy server")
    ap.add_argument(
        "--worker", default="0/1", type=lambda s: tuple(int(x) for x in s.split("/")), help="i/n: worker i of n"
    )
    ap.add_argument(
        "--max-items",
        type=int,
        default=0,
        help="stop after this many with exit code 3 (robosuite leaks memory: restart)",
    )
    ap.add_argument(
        "--allow-rounding", action="store_true", help="replay on another machine than the one that recorded (replay.py)"
    )
    ap.add_argument("--video", action="store_true", help="save videos to outputs/videos (needed by render_check)")
    args = ap.parse_args()
    run = get_run(args.run)
    if args.study == "originals" and run.episodes_of:
        sys.exit(f"{run.name} uses the original episodes of {run.episodes_of}")
    n = (collect_originals if args.study == "originals" else collect_rollouts)(run, args)
    if args.max_items and n > args.max_items:
        sys.exit(3)


if __name__ == "__main__":
    main()
