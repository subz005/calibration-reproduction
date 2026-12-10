import dataclasses

import numpy as np
import pytest

from src import train
from src.config import ORDER, load_config, smoke_config

TINY = dataclasses.replace(smoke_config(load_config("c100_r20")), depth=8, epochs=4, checkpoint_every=1)


def test_all_configs_load_and_the_main_runs_come_first():
    cfgs = {n: load_config(n) for n in ORDER}
    assert ORDER[0] == "c100_r56"
    base = cfgs["c100_r56"]
    assert (base.depth, base.weight_decay, base.batch_size, base.momentum, base.n_val) == (56, 1e-4, 128, 0.9, 5000)
    assert base.seeds == (0, 1, 2)
    assert cfgs["c100_r56_wd0"].weight_decay == 0 and cfgs["c100_r56_wd5e-4"].weight_decay == 5e-4


def test_learning_rate_schedule():
    cfg = load_config("c100_r56")
    lrs = [train.lr_at(e, cfg) for e in (0, 1, 49, 50, 74, 75, 99)]
    assert lrs == pytest.approx([0.01, 0.1, 0.1, 0.01, 0.01, 0.001, 0.001])


def test_run_saves_both_splits(tmp_path):
    path = train.run(TINY, 0, tmp_path)
    d = np.load(path)
    assert d["logits_val"].shape == (TINY.n_val, 100)
    assert d["logits_test"].shape[0] == len(d["labels_test"]) > 0
    assert np.isfinite(d["logits_test"]).all()


def test_interrupted_run_continues_to_the_same_result(tmp_path):
    whole = np.load(train.run(TINY, 0, tmp_path / "a"))
    for _ in range(TINY.epochs - 1):  # a deadline in the past stops after one epoch each time
        assert train.run(TINY, 0, tmp_path / "b", deadline=0) is None
    resumed = np.load(train.run(TINY, 0, tmp_path / "b", deadline=0))
    np.testing.assert_allclose(resumed["logits_test"], whole["logits_test"], atol=1e-5)


def test_finished_run_is_not_repeated(tmp_path, monkeypatch):
    train.run(TINY, 0, tmp_path)
    monkeypatch.setattr(train, "load_dataset", lambda *a, **k: pytest.fail("trained again"))
    assert train.run(TINY, 0, tmp_path) is not None


def test_changed_config_never_mixes_with_old_results(tmp_path):
    train.run(TINY, 0, tmp_path)
    changed = dataclasses.replace(TINY, weight_decay=0.5)
    with pytest.raises(RuntimeError, match="different settings"):
        train.run(changed, 0, tmp_path)


def test_changed_config_never_resumes_an_old_checkpoint(tmp_path):
    train.run(TINY, 0, tmp_path, deadline=0)
    changed = dataclasses.replace(TINY, weight_decay=0.5)
    with pytest.raises(RuntimeError, match="different settings"):
        train.run(changed, 0, tmp_path)


def test_diverged_training_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="diverged"):
        train.run(dataclasses.replace(TINY, lr=1e12), 0, tmp_path)


def test_shards_cover_every_job_once():
    jobs = train.list_jobs(ORDER, None)
    assert len(jobs) == 18
    assert sorted(train.shard(jobs, "0/2") + train.shard(jobs, "1/2")) == sorted(jobs)
    assert [n for n, _ in jobs[:3]] == ["c100_r56"] * 3


def test_training_learns_and_labels_stay_aligned(tmp_path):
    """Held-out accuracy far above the 1% chance level on easy synthetic patterns."""
    cfg = dataclasses.replace(TINY, n_val=1000, epochs=12, batch_size=32)
    d = np.load(train.run(cfg, 0, tmp_path))
    for split in ("val", "test"):
        assert (d[f"logits_{split}"].argmax(1) == d[f"labels_{split}"]).mean() > 0.5
