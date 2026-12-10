"""Calibration metrics: ECE, MCE, NLL and the bins behind a reliability diagram."""
from dataclasses import dataclass

import numpy as np

N_BINS = 15  # the paper's setting
EPS = 1e-12  # floor for log(p): binning methods can give the true class exactly 0


@dataclass
class Bins:
    edges: np.ndarray  # n_bins + 1 values from 0 to 1
    count: np.ndarray
    accuracy: np.ndarray  # 0 where the bin is empty
    confidence: np.ndarray  # mean confidence, 0 where the bin is empty


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def bin_index(p, n_bins):
    """Equal-width bins ((m-1)/M, m/M], as in the paper, with 0 placed in the first bin."""
    return np.digitize(p, (np.arange(n_bins + 1) / n_bins)[1:-1], right=True)


def reliability_bins(conf, correct, n_bins=N_BINS):
    conf, correct = np.asarray(conf, np.float64), np.asarray(correct, np.float64)
    if conf.shape != correct.shape or conf.ndim != 1 or len(conf) == 0:
        raise ValueError(f"need two equal, non-empty 1-D arrays, got {conf.shape} and {correct.shape}")
    if not ((conf >= 0) & (conf <= 1 + 1e-9)).all():  # also catches NaN
        raise ValueError("confidences must lie in [0, 1]")
    idx = bin_index(conf, n_bins)
    count = np.bincount(idx, minlength=n_bins)
    safe = np.maximum(count, 1)
    return Bins(
        edges=np.arange(n_bins + 1) / n_bins,
        count=count,
        accuracy=np.bincount(idx, correct, n_bins) / safe,
        confidence=np.bincount(idx, conf, n_bins) / safe,
    )


def ece(conf, correct, n_bins=N_BINS):
    """Average |accuracy - confidence| over bins, weighted by bin size."""
    b = reliability_bins(conf, correct, n_bins)
    return float((b.count * np.abs(b.accuracy - b.confidence)).sum() / b.count.sum())


def mce(conf, correct, n_bins=N_BINS):
    """Largest |accuracy - confidence| over the non-empty bins."""
    b = reliability_bins(conf, correct, n_bins)
    return float(np.abs(b.accuracy - b.confidence).max())


def nll(probs, labels):
    return float(-np.log(np.maximum(probs[np.arange(len(labels)), labels], EPS)).mean())


def evaluate(probs, labels, n_bins=N_BINS):
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == labels
    accuracy = float(correct.mean())
    return {
        "accuracy": accuracy,
        "error": 1 - accuracy,
        "mean_confidence": float(conf.mean()),
        "nll": nll(probs, labels),
        "ece": ece(conf, correct, n_bins),
        "mce": mce(conf, correct, n_bins),
    }
