"""
data_simulator.py
-----------------
Generates synthetic soil-moisture sensor data and injects four types of
sensor faults so we have labelled examples for the classifier.

Sensor model
  The sensor outputs a raw analogue-to-digital (ADC) value in [0, 1500].
  HIGH value  →  DRY soil   (less moisture, more resistance)
  LOW  value  →  WET soil   (more moisture, less resistance)

  Typical operating ranges
    200  – 500  : saturated / very wet
    500  – 900  : adequate moisture
    900  – 1200 : getting dry, irrigation recommended
    1200 – 1500 : very dry / sensor in air

Fault labels
  0 – Normal
  1 – Stuck   (sensor freezes at a constant ADC value)
  2 – Spike   (brief extreme excursion toward 0 or 1500)
  3 – Drift   (reading drifts slowly away from truth)
  4 – Noise   (excessive random noise on top of the signal)
"""

import numpy as np
import pandas as pd


# ── Constants ─────────────────────────────────────────────────────────────────

RANDOM_SEED = 42

ADC_MIN = 0
ADC_MAX = 1500

# Fraction of the total timeline occupied by each fault category
FAULT_FRACTIONS = {
    "stuck": 0.08,
    "spike": 0.05,
    "drift": 0.08,
    "noise": 0.08,
}

LABEL      = {"normal": 0, "stuck": 1, "spike": 2, "drift": 3, "noise": 4}
LABEL_NAMES = {v: k for k, v in LABEL.items()}   # {0: 'normal', 1: 'stuck', …}


# ── Main factory function ─────────────────────────────────────────────────────

def generate_dataset(n_samples: int = 2000) -> pd.DataFrame:
    """
    Build a DataFrame with columns:
      timestamp, true_signal, moisture, label

    'moisture'    is the (possibly corrupted) sensor ADC reading [0, 1500].
    'true_signal' is the clean underlying reading (kept for reference plots).
    'label'       is the ground-truth fault class (0 = normal).
    """
    rng = np.random.default_rng(RANDOM_SEED)

    # --- 1. Realistic "true" soil-moisture ADC signal -----------------------
    #
    # Model a slow daily cycle (soil dries during the day, re-wets at night)
    # centred around a moderate moisture level (~750 ADC).
    # A second, faster sinusoid adds shorter-term variation.
    t = np.linspace(0, 4 * np.pi, n_samples)   # two full daily cycles

    # Higher ADC = drier, so daytime peak → higher values
    daily     = 200 * np.sin(t) + 750           # oscillates ~550 – 950
    sub_daily = 80  * np.sin(t * 6)             # faster ripple ±80 ADC
    noise     = rng.normal(0, 15, n_samples)    # small measurement noise

    true_signal = np.clip(daily + sub_daily + noise, ADC_MIN, ADC_MAX)

    # Start every sample as "normal"
    sensor_reading = true_signal.copy()
    labels = np.zeros(n_samples, dtype=int)

    # --- 2. Inject faults at random, non-overlapping windows ----------------
    used = np.zeros(n_samples, dtype=bool)

    for fault_name, fraction in FAULT_FRACTIONS.items():
        fault_label = LABEL[fault_name]
        budget      = int(n_samples * fraction)

        while budget > 0:
            # Fault segment length: 5–40 samples, but never more than budget
            max_len = min(40, budget)
            if max_len < 5:
                break                          # not enough budget for a segment
            length = rng.integers(5, max_len + 1)

            # Pick a random start that leaves room for the full segment
            free = np.where(~used)[0]
            eligible = free[free <= n_samples - length]
            if len(eligible) == 0:
                break

            start = int(rng.choice(eligible))
            window = slice(start, start + length)

            if used[window].any():             # double-check for overlap
                continue

            _inject(sensor_reading, true_signal, window, fault_name, rng)

            labels[window] = fault_label
            used[window]   = True
            budget        -= length

    # --- 3. Pack into a DataFrame with datetime timestamps ------------------
    #
    # 30-minute sampling interval → 2000 samples ≈ 42 days
    timestamps = pd.date_range("2024-01-01", periods=n_samples, freq="30min")

    return pd.DataFrame({
        "timestamp":   timestamps,
        "true_signal": true_signal,
        "moisture":    sensor_reading,
        "label":       labels,
    })


# ── Fault injection helpers ───────────────────────────────────────────────────

def _inject(signal, true_signal, window, fault_name, rng):
    """Mutate signal[window] in-place to simulate the requested fault."""
    seg_len = window.stop - window.start

    if fault_name == "stuck":
        # Sensor freezes: all readings locked to the onset ADC value
        signal[window] = signal[window.start]

    elif fault_name == "spike":
        # 1–3 sudden extreme excursions toward the sensor limits
        n_spikes  = rng.integers(1, 4)
        positions = rng.choice(seg_len, size=n_spikes, replace=False)
        # Spikes push toward 0 (very wet) or 1500 (very dry)
        for pos in positions:
            idx       = window.start + pos
            direction = rng.choice([-1, 1])          # -1 → wet spike, +1 → dry spike
            magnitude = rng.uniform(400, 600)
            signal[idx] = np.clip(signal[idx] + direction * magnitude, ADC_MIN, ADC_MAX)

    elif fault_name == "drift":
        # Reading drifts linearly away from the true value (sensor degrading)
        drift_mag   = rng.uniform(150, 350) * rng.choice([-1, 1])
        drift_curve = np.linspace(0, drift_mag, seg_len)
        signal[window] = np.clip(true_signal[window] + drift_curve, ADC_MIN, ADC_MAX)

    elif fault_name == "noise":
        # Sensor produces high-variance random output (loose connection, EMI…)
        extra_noise  = rng.normal(0, 120, seg_len)
        signal[window] = np.clip(true_signal[window] + extra_noise, ADC_MIN, ADC_MAX)
