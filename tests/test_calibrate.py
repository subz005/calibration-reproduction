import numpy as np
import pytest

from src.calibrate import METHODS, HistogramBinning, Isotonic, Temperature, VectorScaling
from src.metrics import ece, nll, softmax


def sample(n=4000, k=5, sharpen=1.0, seed=0):
    """Labels drawn from softmax(z); returned logits are z * sharpen, so the right T is `sharpen`."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, k)) * 1.5
    u = rng.random(n)[:, None]
    labels = (softmax(z).cumsum(1) < u).sum(1).clip(max=k - 1)
    return z * sharpen, labels


def top_label_ece(probs, labels):
    return ece(probs.max(1), probs.argmax(1) == labels)


def test_temperature_one_is_identity():
    z, _ = sample()
    np.testing.assert_allclose(Temperature(1.0).predict_proba(z), softmax(z))


def test_temperature_preserves_the_prediction():
    z, y = sample(sharpen=3)
    probs = Temperature().fit(z, y).predict_proba(z)
    np.testing.assert_array_equal(probs.argmax(1), z.argmax(1))


@pytest.mark.parametrize("true_t", [0.5, 1.0, 3.0])
def test_temperature_recovers_a_known_value(true_t):
    assert Temperature().fit(*sample(n=20000, sharpen=true_t)).T == pytest.approx(true_t, rel=0.05)


def test_vector_scaling_recovers_class_scale_and_bias():
    z, y = sample(n=20000)
    scale, bias = np.array([1, 2, 1, 0.5, 1]), np.array([0, 1, -1, 0, 0])
    fitted = VectorScaling().fit((z - bias) / scale, y)
    assert nll(fitted.predict_proba((z - bias) / scale), y) <= nll(softmax(z), y) + 1e-4
    np.testing.assert_allclose(fitted.w, scale, rtol=0.1)


def test_histogram_binning_replaces_confidence_with_observed_frequency():
    # One-vs-all, 2 bins. Class 0: p <= .5 -> positive 1 of 2; p > .5 -> positive 2 of 2.
    p0 = np.array([0.4, 0.4, 0.9, 0.9])
    logits = np.log(np.stack([p0, 1 - p0], 1))
    h = HistogramBinning(n_bins=2).fit(logits, np.array([0, 1, 0, 0]))
    np.testing.assert_allclose(h.theta, [[0.5, 1.0], [0.0, 0.5]])
    np.testing.assert_allclose(h.predict_proba(logits), [[0.5, 0.5]] * 2 + [[1, 0]] * 2)


@pytest.mark.parametrize("name", [m for m in METHODS if m != "uncalibrated"])
def test_each_method_fixes_overconfidence_on_held_out_data(name):
    val, test = sample(sharpen=3, seed=1), sample(sharpen=3, seed=2)
    before = top_label_ece(softmax(test[0]), test[1])
    probs = METHODS[name]().fit(*val).predict_proba(test[0])
    np.testing.assert_allclose(probs.sum(1), 1)
    assert np.isfinite(probs).all() and (probs >= 0).all()
    assert top_label_ece(probs, test[1]) < before / 3


@pytest.mark.parametrize("cls", [HistogramBinning, Isotonic])
def test_row_with_no_support_falls_back_to_the_uncalibrated_probabilities(cls):
    # Each class's test probability was only ever seen on validation samples of another class,
    # so all three map to 0 and dividing by the sum would give NaN.
    val = np.log(np.array([[0.5, 0.2, 0.3], [0.2, 0.3, 0.5], [0.3, 0.5, 0.2]]))
    cal = cls().fit(val, np.array([2, 2, 1]))
    test_row = np.array([[0.5, 0.3, 0.2]])
    assert cal._map_classes(softmax(np.log(test_row))).sum() == 0
    np.testing.assert_allclose(cal.predict_proba(np.log(test_row)), test_row)


def test_fit_rejects_mismatched_or_non_finite_input():
    with pytest.raises(ValueError):
        Temperature().fit(np.zeros((3, 2)), np.zeros(2, int))
    with pytest.raises(ValueError):
        Temperature().fit(np.full((2, 2), np.nan), np.zeros(2, int))


def test_equal_size_bins_by_hand():
    # Four class-0 probabilities in 2 equal-size bins: {0.1, 0.2} -> 0 of 2 positive, {0.3, 0.6} -> 1 of 2.
    p0 = np.array([0.1, 0.2, 0.3, 0.6])
    logits = np.log(np.stack([p0, 1 - p0], 1))
    h = HistogramBinning(n_bins=2, equal_size=True).fit(logits, np.array([1, 1, 1, 0]))
    np.testing.assert_allclose(h.theta[0], [0.0, 0.5])
    np.testing.assert_allclose(h._map_classes(softmax(logits))[:, 0], [0, 0, 0.5, 0.5])
