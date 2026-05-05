# Soil Moisture Sensor Fault Detection

A machine-learning pipeline that simulates a capacitive soil-moisture sensor, injects realistic faults, and trains a **Random Forest classifier** to detect them in real time.

![Diagnostic plot](fault_detection_results.png)

---

## Overview

Capacitive soil-moisture sensors output a raw **ADC value between 0 and 1500**:

| ADC range | Soil condition |
|-----------|---------------|
| 0 – 400   | Saturated / very wet |
| 400 – 700 | Adequate moisture |
| 700 – 1000 | Getting dry |
| 1000 – 1500 | Very dry / sensor in air |

> **Higher value = drier soil.** This is the inverse of a moisture percentage.

The pipeline generates a labelled dataset, extracts sliding-window features, and classifies each reading as one of five states:

| Label | Fault | Description |
|-------|-------|-------------|
| 0 | **Normal** | Clean sensor reading |
| 1 | **Stuck** | Sensor freezes at a constant value |
| 2 | **Spike** | Sudden extreme excursion toward 0 or 1500 |
| 3 | **Drift** | Reading drifts gradually away from truth |
| 4 | **Noise** | Excessive high-variance fluctuations |

---

## Project Structure

```
sensor-fault-detection/
├── data_simulator.py       # Synthetic signal generation + fault injection
├── feature_engineering.py  # Sliding-window statistical features
├── fault_detector.py       # Random Forest classifier (train / evaluate)
├── visualizer.py           # Matplotlib 2×2 diagnostic figure
├── main.py                 # Pipeline entry point
├── requirements.txt        # Python dependencies
└── fault_detection_results.png  # Output figure (generated on run)
```

---

## Pipeline

```
Raw ADC stream (0–1500)
        │
        ▼
 Fault injection          data_simulator.py
 (Stuck / Spike /
  Drift / Noise)
        │
        ▼
 Sliding-window           feature_engineering.py
 feature extraction
 (12 features, w=20)
        │
        ▼
 Random Forest            fault_detector.py
 classifier
 (200 trees, balanced)
        │
        ▼
 Evaluation &             visualizer.py
 diagnostic plots
```

### Features extracted per window (20 samples)

`mean` · `std` · `min` · `max` · `range` · `mad` · `rms` · `skewness` · `kurtosis` · `rate_of_change` · `zero_crossing_rate` · `energy`

---

## Results

Evaluated on a held-out 25 % test set (stratified split):

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Normal | 0.96 | 0.95 | 0.96 |
| Stuck | 0.97 | 0.85 | 0.90 |
| Spike | 0.72 | 0.88 | 0.79 |
| Drift | 0.92 | 0.90 | 0.91 |
| Noise | 0.88 | 0.93 | 0.90 |
| **Overall** | | | **0.94** |

`std` and `mad` are the top two predictors — drift and noise faults are primarily betrayed by their variance signature. Spike is the hardest class because individual spike samples are rare and brief.

---

## Installation

```bash
git clone https://github.com/<your-username>/sensor-fault-detection.git
cd sensor-fault-detection
pip install -r requirements.txt
```

**Requirements:** Python 3.10+

---

## Usage

```bash
python main.py
```

The script will:
1. Print a class-distribution table and a classification report to the terminal
2. Save `fault_detection_results.png` in the project directory
3. Display an interactive matplotlib window with four diagnostic panels

### Adjustable parameters

| Location | Parameter | Default | Effect |
|----------|-----------|---------|--------|
| `main.py` | `WINDOW_SIZE` | `20` | Sliding-window length (samples) |
| `data_simulator.py` | `FAULT_FRACTIONS` | see file | Controls how much of the signal is faulty |
| `data_simulator.py` | `RANDOM_SEED` | `42` | Reproducibility seed |
| `fault_detector.py` | `n_estimators` | `200` | Number of trees in the forest |

---

## How Each Fault Is Simulated

**Stuck** — the sensor value is frozen at the reading recorded at fault onset, mimicking a broken wire or saturated ADC latch.

**Spike** — 1–3 samples within the segment jump ±400–600 ADC units toward 0 or 1500, simulating electrical interference or a momentary short circuit.

**Drift** — a linearly growing offset (±150–350 ADC) is added across the segment, mimicking gradual sensor fouling or calibration loss.

**Noise** — Gaussian noise with σ ≈ 120 ADC is superimposed, mimicking a loose connector, EMI, or power-supply ripple.

---

## License

MIT
