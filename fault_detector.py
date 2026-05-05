"""
fault_detector.py
-----------------
Wraps a scikit-learn RandomForestClassifier with train / evaluate logic
tailored to the sensor-fault detection problem.

Why Random Forest?
  - Handles mixed-scale features (no normalisation needed)
  - Naturally multi-class (no one-vs-rest wrappers required)
  - Exposes feature_importances_ for free diagnostics
  - class_weight='balanced' compensates for class imbalance without
    manual sample weighting
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from data_simulator import LABEL_NAMES   # {0: 'normal', 1: 'stuck', ...}


class SensorFaultDetector:
    """
    Random Forest classifier that identifies four sensor fault types
    (Stuck, Spike, Drift, Noise) against Normal operation.
    """

    def __init__(self, n_estimators: int = 200, random_state: int = 42) -> None:
        # n_jobs=-1 uses all available CPU cores for parallel tree building
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=None,           # grow trees to full depth
            min_samples_leaf=2,       # slight regularisation to avoid over-fitting
            class_weight="balanced",  # up-weight rare fault classes automatically
            random_state=random_state,
            n_jobs=-1,
        )
        # Ordered list of class integers and their display names
        self.classes     = sorted(LABEL_NAMES.keys())
        self.class_names = [LABEL_NAMES[c].capitalize() for c in self.classes]

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SensorFaultDetector":
        """Fit the Random Forest on labelled feature vectors."""
        self.clf.fit(X, y)
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the predicted fault class for each row in X."""
        return self.clf.predict(X)

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Run predictions on the test set and assemble evaluation metrics.

        Returns
        -------
        dict with keys
          y_pred_test      : predicted labels for the test set
          accuracy         : overall accuracy (float)
          report           : full classification report (str)
          confusion         : confusion matrix, shape [n_classes, n_classes]
          feature_importances : mean decrease in impurity per feature
        """
        y_pred = self.predict(X_test)

        return {
            "y_pred_test":        y_pred,
            "accuracy":           accuracy_score(y_test, y_pred),
            "report":             classification_report(
                                      y_test, y_pred,
                                      target_names=self.class_names,
                                      zero_division=0,
                                  ),
            "confusion":          confusion_matrix(
                                      y_test, y_pred,
                                      labels=self.classes,
                                  ),
            "feature_importances": self.clf.feature_importances_,
        }
