"""
feature_engineering.py
-----------------------
Converts the raw 1-D moisture stream into a tabular feature matrix
that a scikit-learn classifier can consume.

Strategy: for every sample i, extract statistics from the surrounding
window [i - half_w, i + half_w].  Samples at the edges (where the
window would extend beyond the array) are dropped.
"""

import numpy as np
from scipy.stats import skew, kurtosis


# Feature names — must stay in sync with _window_features() below.
FEATURE_NAMES = [
    "mean",
    "std",
    "min",
    "max",
    "range",
    "mad",             # mean absolute deviation from the mean
    "rms",             # root-mean-square energy
    "skewness",
    "kurtosis",
    "rate_of_change",  # (last - first) / window_size  →  local slope
    "zcr",             # zero-crossing rate of the de-meaned window
    "energy",          # sum-of-squares normalised by window length
]


def _window_features(w: np.ndarray) -> np.ndarray:
    """Return a fixed-length feature vector for a single window w."""
    n      = len(w)
    mu     = np.mean(w)
    sig    = np.std(w)

    # De-mean the window to compute zero-crossing rate
    centred = w - mu
    zcr = np.sum(np.diff(np.sign(centred)) != 0) / n

    # Normalise to [0, 1] relative to the full ADC range before
    # computing energy/RMS so the large absolute values (0–1500) don't
    # dominate all other features in the tree splits.
    ADC_RANGE = 1500.0
    w_norm = w / ADC_RANGE

    return np.array([
        mu,
        sig,
        np.min(w),
        np.max(w),
        np.max(w) - np.min(w),          # range
        np.mean(np.abs(centred)),        # MAD
        np.sqrt(np.mean(w_norm ** 2)),   # RMS (scale-normalised)
        # Near-constant windows (e.g. stuck fault) yield undefined skew/kurtosis;
        # clamp to 0 so the tree still gets a valid numeric value.
        float(skew(w)) if sig > 1e-6 else 0.0,
        float(kurtosis(w)) if sig > 1e-6 else 0.0,
        (w[-1] - w[0]) / n,             # rate of change (ADC units / sample)
        zcr,
        np.sum(w_norm ** 2) / n,        # energy (scale-normalised)
    ], dtype=float)


def extract_features(
    signal: np.ndarray,
    labels: np.ndarray,
    window_size: int = 20,
) -> tuple:
    """
    Slide a fixed-length window over the signal and compute features
    for every centre sample.

    Parameters
    ----------
    signal      : raw moisture readings, shape [N]
    labels      : per-sample fault class, shape [N]
    window_size : number of samples per window (should be even)

    Returns
    -------
    X             : feature matrix, shape [M, n_features]
    y             : label at each window centre, shape [M]
    valid_indices : original signal indices for each row in X, shape [M]
    """
    half = window_size // 2
    n    = len(signal)

    rows, ys, idxs = [], [], []

    for i in range(half, n - half):
        w = signal[i - half : i + half]
        rows.append(_window_features(w))
        ys.append(labels[i])      # label of the centre sample is the target
        idxs.append(i)

    X             = np.array(rows, dtype=float)
    y             = np.array(ys, dtype=int)
    valid_indices = np.array(idxs, dtype=int)

    return X, y, valid_indices
