"""Hand-computed cases. A wrong ECE would silently ruin every result."""
import numpy as np
import pytest

from src.metrics import ece, evaluate, mce, nll, reliability_bins, softmax


def test_perfectly_calibrated_set_has_zero_ece():
    conf = np.array([0.8] * 10 + [0.5] * 10)
    correct = np.array([1] * 8 + [0] * 2 + [1] * 5 + [0] * 5)
    assert ece(conf, correct) == pytest.approx(0.0, abs=1e-12)
    assert mce(conf, correct) == pytest.approx(0.0, abs=1e-12)


def test_always_confident_and_half_right_gives_half():
    conf, correct = np.ones(10), np.array([1, 0] * 5)
    assert ece(conf, correct) == pytest.approx(0.5)
    assert mce(conf, correct) == pytest.approx(0.5)


def test_two_bins_by_hand():
    # Bin (0.2, 0.3333]: 1 sample, confidence 0.3, right -> gap 0.7
    # Bin (0.8667, 0.9333]: 3 samples, confidence 0.9, 2 right -> gap 0.9 - 2/3
    conf, correct = np.array([0.3, 0.9, 0.9, 0.9]), np.array([1, 1, 1, 0])
    assert ece(conf, correct) == pytest.approx(0.25 * 0.7 + 0.75 * (0.9 - 2 / 3))
    assert mce(conf, correct) == pytest.approx(0.7)


def test_gaps_in_different_bins_do_not_cancel():
    conf = np.array([0.25, 0.75])
    correct = np.array([1, 0])
    assert ece(conf, correct, n_bins=2) == pytest.approx(0.75)


def test_bins_are_closed_on_the_right_as_in_the_paper():
    bins = reliability_bins(np.array([0.5, 0.5000001]), np.array([1, 1]), n_bins=2)
    assert bins.count.tolist() == [1, 1]


@pytest.mark.parametrize("n_bins", [10, 15, 20])
def test_every_sample_is_counted_once_including_zero_and_one(n_bins):
    conf = np.concatenate([np.linspace(0, 1, 101), np.arange(n_bins + 1) / n_bins])
    bins = reliability_bins(conf, np.ones_like(conf), n_bins)
    assert bins.count.sum() == len(conf)
    assert bins.count[0] >= 1 and bins.count[-1] >= 1


def test_empty_bins_do_not_produce_nan():
    bins = reliability_bins(np.array([0.9]), np.array([1]))
    assert np.isfinite(bins.accuracy).all() and np.isfinite(bins.confidence).all()


def test_ece_rejects_values_that_are_not_probabilities():
    with pytest.raises(ValueError):
        ece(np.array([1.2]), np.array([1]))
    with pytest.raises(ValueError):
        ece(np.array([np.nan]), np.array([1]))


def test_softmax_is_stable_for_huge_logits():
    p = softmax(np.array([[1e4, 0.0], [0.0, 0.0]]))
    np.testing.assert_allclose(p, [[1, 0], [0.5, 0.5]])


def test_nll_by_hand():
    probs = np.array([[0.25, 0.75], [0.5, 0.5]])
    assert nll(probs, np.array([1, 0])) == pytest.approx(-(np.log(0.75) + np.log(0.5)) / 2)


def test_nll_stays_finite_when_the_true_class_got_zero():
    assert np.isfinite(nll(np.array([[1.0, 0.0]]), np.array([1])))


def test_evaluate_collects_everything():
    out = evaluate(np.array([[0.9, 0.1], [0.8, 0.2]]), np.array([0, 1]))
    assert out["error"] == 0.5 and out["accuracy"] == 0.5
    assert out["mean_confidence"] == pytest.approx(0.85)
    assert set(out) == {"accuracy", "error", "mean_confidence", "nll", "ece", "mce"}
