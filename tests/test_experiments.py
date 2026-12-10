import json

import numpy as np
import pytest

from src import experiments, report
from src.metrics import softmax


def write_run(root, name, seed, sharpen=2.0, k=10, n=1500, dataset="cifar100"):
    """A stand-in for a trained model: calibrated logits multiplied by `sharpen`."""
    rng = np.random.default_rng([seed, int(sharpen * 10)])
    z = rng.normal(size=(2 * n, k)) * 2
    y = (softmax(z).cumsum(1) < rng.random(2 * n)[:, None]).sum(1).clip(max=k - 1)
    z = z * sharpen
    path = root / "logits" / f"{name}_s{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, logits_val=z[:n], labels_val=y[:n], logits_test=z[n:], labels_test=y[n:],
             settings=json.dumps({"dataset": dataset}))


def write_llm(root, n=1100, sharpen=2.0, synthetic=False):
    rng = np.random.default_rng(0)
    z = rng.normal(size=(n, 4)) * 2
    y = (softmax(z).cumsum(1) < rng.random(n)[:, None]).sum(1).clip(max=3)
    (root / "logits").mkdir(parents=True, exist_ok=True)
    np.savez(root / "logits" / "llm_arc.npz", logits=z * sharpen, labels=y, letter_mass=np.full(n, 0.9),
             model="test-model", synthetic=synthetic)


@pytest.fixture
def full(tmp_path):
    for s in (0, 1, 2):
        write_run(tmp_path, "c100_r56", s, 3)
        write_run(tmp_path, "c100_r56_wd0", s, 5)
        write_run(tmp_path, "c100_r56_wd5e-4", s, 1.5)
        write_run(tmp_path, "c100_r20", s, 1.5)
        write_run(tmp_path, "c100_r110", s, 5)
        write_run(tmp_path, "c10_r56", s, 2, dataset="cifar10")
    write_llm(tmp_path)
    return tmp_path


def test_t_interval_by_hand():
    # mean 2, sd 1, n 3: half-width = 4.3027 / sqrt(3)
    s = experiments.interval([1, 2, 3])
    assert s["mean"] == 2 and s["n"] == 3
    assert s["hi"] - s["mean"] == pytest.approx(4.302653 / 3**0.5, rel=1e-5)


def test_single_seed_has_no_interval():
    s = experiments.interval([1.5])
    assert s["mean"] == 1.5 and s["lo"] is None and s["hi"] is None


@pytest.mark.parametrize("diffs, verdict", [
    ([1.0, 1.1, 0.9], "matched"),
    ([1.0, 0.1, -0.2], "right direction, not conclusive"),
    ([-1.0, -1.1, 0.2], "wrong direction, not conclusive"),
    ([-1.0, -1.1, -0.9], "not matched"),
    ([1.0], "only 1 seed so far"),
    ([], "not run yet"),
])
def test_verdicts(diffs, verdict):
    assert experiments.claim("x", diffs)["verdict"] == verdict


def test_all_experiments_on_known_miscalibration(full):
    results = {n: experiments.run_experiment(n, full) for n in range(1, 7)}
    verdicts = {c["claim"]: c["verdict"] for r in results.values() for c in r["claims"]}
    assert verdicts["The uncalibrated network is overconfident"] == "matched"
    assert verdicts["Temperature scaling lowers ECE"] == "matched"
    assert verdicts["Temperature scaling leaves accuracy unchanged"] == "matched"
    assert verdicts["No weight decay gives higher ECE than 1e-4"] == "matched"
    assert verdicts["ResNet-110 has higher ECE than ResNet-56"] == "matched"
    assert verdicts["Extension: temperature scaling lowers the LLM's ECE"] == "yes"
    assert all((full / f).exists() for r in results.values() for f in r["figures"])


def test_temperature_is_fitted_on_validation_not_test(tmp_path):
    write_run(tmp_path, "c100_r56", 0, 3)
    path = tmp_path / "logits" / "c100_r56_s0.npz"
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    d["logits_test"] = d["logits_test"] * 10  # only a leak could make T follow this
    np.savez(path, **d)
    t = experiments.run_experiment(2, tmp_path)["temperatures"]["CIFAR-100"][0]
    assert t == pytest.approx(3, rel=0.15)


def test_partial_results_still_report_and_show_seed_counts(tmp_path):
    write_run(tmp_path, "c100_r56", 0, 3)
    for n in range(1, 7):
        experiments.run_experiment(n, tmp_path)
    text = report.build(tmp_path).read_text(encoding="utf8")
    assert "only 1 seed so far" in text and "not run yet" in text
    assert "nan" not in text.lower()


def test_report_works_with_nothing_run(tmp_path):
    assert "not run yet" in report.build(tmp_path).read_text(encoding="utf8").lower()


def test_readme_block_is_replaced_and_the_rest_kept(full, tmp_path):
    for n in range(1, 7):
        experiments.run_experiment(n, full)
    readme = tmp_path / "README.md"
    readme.write_text(f"before\n{report.START}\nstale\n{report.END}\nafter\n", encoding="utf8")
    report.update_readme(full, readme)
    text = readme.read_text(encoding="utf8")
    assert text.startswith("before") and text.endswith("after\n") and "stale" not in text
    assert "Temperature scaling" in text


def test_synthetic_results_never_reach_the_readme(tmp_path):
    write_run(tmp_path, "c100_r56", 0, 3, dataset="synthetic")
    experiments.run_experiment(1, tmp_path)
    readme = tmp_path / "README.md"
    readme.write_text(f"{report.START}\nstale\n{report.END}\n", encoding="utf8")
    with pytest.raises(RuntimeError, match="synthetic"):
        report.update_readme(tmp_path, readme)
    assert "stale" in readme.read_text(encoding="utf8")
    assert "SYNTHETIC" in report.build(tmp_path).read_text(encoding="utf8")


def test_a_second_run_that_disagrees_makes_the_verdict_more_cautious(full):
    text = "ResNet-110 has higher ECE than ResNet-56"
    assert {c["claim"]: c for c in experiments.run_experiment(4, full)["claims"]}[text]["verdict"] == "matched"
    for s, sharpen in enumerate((4, 5, 6)):  # on average as overconfident as ResNet-110
        write_run(full / "logits" / "rerun", "c100_r56", s, sharpen)
        (full / "logits" / "rerun" / "logits" / f"c100_r56_s{s}.npz").rename(
            full / "logits" / "rerun" / f"c100_r56_s{s}.npz")
    found = {c["claim"]: c for c in experiments.run_experiment(4, full)["claims"]}[text]
    assert found["verdict"] != "matched"
    assert "second run" in found["evidence"]
    assert any("second" in t["title"] for t in experiments.run_experiment(1, full)["tables"])
