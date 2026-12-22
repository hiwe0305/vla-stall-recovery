import numpy as np

from stallrec.alarms import first_alarm, gripper_events, longest_gap, scene_events, scene_moved
from stallrec.plans import next_call
from stallrec.stages import completed_by, first_incomplete, stage_start, stall_thresholds


def test_gripper_events():
    assert gripper_events(np.array([0, 0, 1, 1, 0], bool)).tolist() == [2, 4]


def test_longest_gap_counts_the_start_and_the_end():
    assert longest_gap(np.array([30, 50]), 100) == 50
    assert longest_gap(np.array([60]), 80) == 60
    assert longest_gap(np.array([90]), 80) == 80  # events after the end do not count


def test_first_alarm_is_the_first_step_beyond_the_threshold():
    events = np.array([10, 200])
    assert first_alarm(events, 100.0, 400) == 111
    assert first_alarm(events, 190.0, 400) == 391  # 200 - 10 is not more than 190
    assert first_alarm(events, 200.0, 400) is None


def test_scene_moved_ignores_the_robot_and_small_motions():
    q = np.zeros(13 + 2 + 7)
    q[-4] = 1  # unit quaternion of the only object
    robot, shifted, nudged, door, turned = (q.copy() for _ in range(5))
    robot[:13] = 1
    shifted[-7] = 0.006
    nudged[-7] = 0.004
    door[14] = 0.02
    turned[-4:] = np.cos(0.05), np.sin(0.05), 0, 0  # rotated by 0.1 rad
    assert [scene_moved(q, x, 1) for x in (robot, shifted, nudged, door, turned)] == [False, True, False, True, True]
    assert not scene_moved(q, np.r_[q[:-4], -q[-4:]], 1)  # q and -q are the same rotation
    assert scene_events([0, 10, 20], [q, q, shifted], 1).tolist() == [20]


def test_next_call():
    assert [next_call(s, 16) for s in (0, 1, 16, 17)] == [0, 16, 16, 32]


def test_stages():
    def episode(ends, success=True):
        starts = [0, *ends[:-1]]
        events = [
            {"stage_idx": i, "entered_step": a, "completed_step": b} for i, (a, b) in enumerate(zip(starts, ends))
        ]
        return {"success": success, "num_stages": 2, "horizon": 1000, "events": events}

    failed = episode([120, None], success=False)
    assert first_incomplete(failed) == 1 and stage_start(failed, 1) == 120 and completed_by(failed["events"], 120) == 1
    limits = stall_thresholds({"T": [episode([100, 300]), episode([20, 40]), failed]}, 1.5, 100)
    assert limits["T"] == [
        int(np.ceil(1.5 * np.percentile([100, 20], 90))),
        int(np.ceil(1.5 * np.percentile([200, 20], 90))),
    ]
