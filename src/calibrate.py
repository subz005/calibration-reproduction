"""Post-hoc calibrators. Each is fitted on validation logits and applied to test logits.

    probs_test = Temperature().fit(logits_val, labels_val).predict_proba(logits_test)
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax
from sklearn.isotonic import IsotonicRegression

from src.metrics import N_BINS, softmax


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
    """Each probability becomes the validation frequency of its bin.

    Bins have equal width, or hold equal numbers of validation samples if equal_size is set.
    The paper describes both and does not say which it used.
    """

    def __init__(self, n_bins=N_BINS, equal_size=False):
        self.n_bins, self.equal_size = n_bins, equal_size

    def _fit_classes(self, p, is_class):
        m, k = self.n_bins, p.shape[1]
        steps = np.arange(m + 1) / m
        self.edges = np.quantile(p, steps, axis=0).T if self.equal_size else np.tile(steps, (k, 1))
        midpoints = (self.edges[:, :-1] + self.edges[:, 1:]) / 2  # used for bins with no validation samples
        self.theta = np.empty((k, m))
        for j in range(k):
            idx = self._bin(p[:, j], j)
            count = np.bincount(idx, minlength=m)
            hits = np.bincount(idx, is_class[:, j].astype(float), m)
            self.theta[j] = np.where(count > 0, hits / np.maximum(count, 1), midpoints[j])

    def _bin(self, p, j):
        return np.digitize(p, self.edges[j, 1:-1], right=True)  # (lower, upper], as in the paper

    def _map_classes(self, p):
        return np.stack([t[self._bin(p[:, j], j)] for j, t in enumerate(self.theta)], axis=1)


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
    "histogram_equal_size": lambda: HistogramBinning(equal_size=True),
    "isotonic": Isotonic,
}
