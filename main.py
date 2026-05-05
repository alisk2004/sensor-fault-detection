"""
main.py
-------
Entry point for the Soil Moisture Sensor Fault Detection pipeline.

Steps
-----
1. Generate a synthetic soil-moisture time series and inject random faults.
2. Extract statistical features from sliding windows over the raw signal.
3. Split the labelled dataset into training and test sets.
4. Train a Random Forest classifier and evaluate it on the held-out test set.
5. Predict fault labels across the full signal.
6. Print a classification report and save a 2×2 diagnostic figure.

Run
---
    python main.py
"""

import numpy as np
from sklearn.model_selection import train_test_split

from data_simulator import generate_dataset, LABEL_NAMES
from feature_engineering import extract_features
from fault_detector import SensorFaultDetector
from visualizer import plot_all_results


def main() -> None:

    # ── 1. Simulate sensor data ───────────────────────────────────────────────
    print("=" * 60)
    print("  Soil Moisture Sensor Fault Detection")
    print("=" * 60)
    print("\n[1/5] Generating simulated sensor data ...")

    df = generate_dataset(n_samples=2000)

    # Pull the numpy arrays out of the DataFrame for the ML pipeline
    signal = df["moisture"].to_numpy()
    labels = df["label"].to_numpy()

    # Show the class distribution so we know the class balance
    print("  Class distribution:")
    for fid in sorted(LABEL_NAMES):
        count = int((labels == fid).sum())
        pct   = 100 * count / len(labels)
        print(f"    {LABEL_NAMES[fid].capitalize():8s} ({fid}): {count:4d} samples  ({pct:.1f} %)")

    # ── 2. Feature extraction ─────────────────────────────────────────────────
    print("\n[2/5] Extracting sliding-window features ...")
    WINDOW_SIZE = 20   # 20 samples = 10 hours at 30-min sampling rate

    X, y, valid_indices = extract_features(signal, labels, window_size=WINDOW_SIZE)
    print(f"  Feature matrix : {X.shape[0]} windows × {X.shape[1]} features")

    # ── 3. Train / test split ─────────────────────────────────────────────────
    print("\n[3/5] Splitting into train / test sets (75 % / 25 %) ...")

    # stratify=y preserves the class distribution in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"  Train : {len(y_train):4d} windows")
    print(f"  Test  : {len(y_test):4d} windows")

    # ── 4. Train & evaluate ───────────────────────────────────────────────────
    print("\n[4/5] Training Random Forest (200 trees) ...")

    detector = SensorFaultDetector(n_estimators=200, random_state=42)
    detector.fit(X_train, y_train)

    results = detector.evaluate(X_test, y_test)
    print(f"  Test accuracy : {results['accuracy']:.4f}")
    print("\nClassification report:\n")
    print(results["report"])

    # ── 5. Full-signal predictions & plots ────────────────────────────────────
    print("[5/5] Generating plots ...")

    # Predict the fault class for every window in the full series
    y_pred_all = detector.predict(X)

    plot_all_results(
        signal        = signal,
        labels        = labels,
        valid_indices = valid_indices,
        y_pred_all    = y_pred_all,
        results       = results,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
