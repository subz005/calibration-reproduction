"""Post-hoc calibrators. Each is fitted on validation logits and applied to test logits.

    probs_test = Temperature().fit(logits_val, labels_val).predict_proba(logits_test)
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax
from sklearn.isotonic import IsotonicRegression

from src.metrics import N_BINS, bin_index, softmax


def _check(logits, labels):
    logits, labels = np.asarray(logits, np.float64), np.asarray(labels)
    if logits.ndim != 2 or labels.shape != (len(logits),) or len(labels) == 0:
        raise ValueError(f"need logits (N, K) and labels (N,), got {logits.shape} and {labels.shape}")
    if not np.isfinite(logits).all():
        raise ValueError("logits contain NaN or infinity")
    return logits, labels


class Uncalibrated:
    def fit(self, logits, labels):
        return self

    def predict_proba(self, logits):
        return softmax(logits)


class Temperature:
    """softmax(z / T), with T minimising validation NLL."""

    def __init__(self, T=1.0):
        self.T = T

    def fit(self, logits, labels):
        z, y = _check(logits, labels)
        rows = np.arange(len(y))

        def loss(log_t):
            return -log_softmax(z / np.exp(log_t), axis=1)[rows, y].mean()

        # NLL is convex in 1/T, so it has a single minimum over log T.
        best = minimize_scalar(loss, bounds=(-5, 5), method="bounded", options={"xatol": 1e-6})
        self.T = float(np.exp(best.x))
        return self

    def predict_proba(self, logits):
        return softmax(np.asarray(logits, np.float64) / self.T)


class VectorScaling:
    """softmax(w * z + b), with one scale and one bias per class."""

    def fit(self, logits, labels):
        z, y = _check(logits, labels)
        n, k = z.shape
        rows = np.arange(n)

        def loss(params):
            w, b = params[:k], params[k:]
            logp = log_softmax(z * w + b, axis=1)
            g = np.exp(logp)
            g[rows, y] -= 1  # d NLL / d (scaled logits)
            return -logp[rows, y].mean(), np.concatenate([(g * z).mean(0), g.mean(0)])

        start = np.concatenate([np.ones(k), np.zeros(k)])
        best = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 1000})
        self.w, self.b = best.x[:k], best.x[k:]
        return self

    def predict_proba(self, logits):
        return softmax(np.asarray(logits, np.float64) * self.w + self.b)


class _OneVsAll:
    """The paper's multiclass extension of binary methods (section 4.2).

    Calibrate each class's probability against "is it this class?", then divide by the sum.
    The prediction is the argmax of the result, so accuracy can change.
    """

    def fit(self, logits, labels):
        z, y = _check(logits, labels)
        p = softmax(z)
        self._fit_classes(p, y[:, None] == np.arange(p.shape[1]))
        return self

    def predict_proba(self, logits):
        p = softmax(logits)
        q = self._map_classes(p)
        total = q.sum(axis=1, keepdims=True)
        # If every class maps to 0 there is nothing to normalise: keep the original row.
        return np.where(total > 0, q / np.where(total > 0, total, 1), p)


class HistogramBinning(_OneVsAll):
    """Each probability becomes the validation frequency of its equal-width bin."""

    def __init__(self, n_bins=N_BINS):
        self.n_bins = n_bins

    def _fit_classes(self, p, is_class):
        m = self.n_bins
        midpoints = (np.arange(m) + 0.5) / m  # used for bins with no validation samples
        self.theta = np.empty((p.shape[1], m))
        for k in range(p.shape[1]):
            idx = bin_index(p[:, k], m)
            count = np.bincount(idx, minlength=m)
            hits = np.bincount(idx, is_class[:, k].astype(float), m)
            self.theta[k] = np.where(count > 0, hits / np.maximum(count, 1), midpoints)

    def _map_classes(self, p):
        return np.stack([t[bin_index(p[:, k], self.n_bins)] for k, t in enumerate(self.theta)], axis=1)


class Isotonic(_OneVsAll):
    """Each probability goes through a fitted non-decreasing function."""

    def _fit_classes(self, p, is_class):
        self.maps = [
            IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p[:, k], is_class[:, k].astype(float))
            for k in range(p.shape[1])
        ]

    def _map_classes(self, p):
        return np.stack([f.predict(p[:, k]) for k, f in enumerate(self.maps)], axis=1)


METHODS = {
    "uncalibrated": Uncalibrated,
    "temperature": Temperature,
    "vector": VectorScaling,
    "histogram": HistogramBinning,
    "isotonic": Isotonic,
}
