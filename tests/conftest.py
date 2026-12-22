import fake_sim
import pytest

from stallrec import config

needs_data = pytest.mark.skipif(
    not (config.DATA / "runs").exists(), reason="the records are not here: scripts/download_data.sh"
)


@pytest.fixture
def simulator(monkeypatch, tmp_path):
    """The fake simulator, and an empty data directory."""
    from stallrec.sim import motion

    fake_sim.install(monkeypatch)
    for name in ("hand_pose", "hand_pose_at", "sync_controllers"):
        monkeypatch.setattr(motion, name, getattr(fake_sim, name))
    monkeypatch.setattr(config, "DATA", tmp_path)
    return tmp_path
