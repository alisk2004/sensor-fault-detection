"""
visualizer.py
-------------
All matplotlib plotting lives here so the other modules stay data-focused.

Produces a single 2×2 figure:
  [0,0]  Raw sensor stream coloured by *true* fault label
  [0,1]  Sensor stream coloured by *predicted* fault label
  [1,0]  Random Forest feature importances (horizontal bar chart)
  [1,1]  Confusion matrix heatmap (test set only)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import ConfusionMatrixDisplay

from data_simulator import LABEL_NAMES
from feature_engineering import FEATURE_NAMES


# One colour per fault class — consistent across all subplots
FAULT_PALETTE = {
    0: "#2ecc71",   # green  – Normal
    1: "#3498db",   # blue   – Stuck
    2: "#e74c3c",   # red    – Spike
    3: "#f39c12",   # orange – Drift
    4: "#9b59b6",   # purple – Noise
}

CLASS_NAMES = {k: v.capitalize() for k, v in LABEL_NAMES.items()}


# ── Internal helpers ──────────────────────────────────────────────────────────

def _legend_patches() -> list:
    """Build one coloured patch per fault class for matplotlib legends."""
    return [
        mpatches.Patch(color=FAULT_PALETTE[fid], label=CLASS_NAMES[fid])
        for fid in sorted(FAULT_PALETTE)
    ]


def _scatter_by_class(ax, x, y_vals, class_labels) -> None:
    """
    Draw a scatter plot where each point is coloured by its fault class.
    Uses small dot size (s=2) so dense time series remain readable.
    """
    for fid, color in FAULT_PALETTE.items():
        mask = class_labels == fid
        if mask.any():
            ax.scatter(x[mask], y_vals[mask], s=2, c=color, zorder=2)


# ── Sub-plot renderers ────────────────────────────────────────────────────────

def _plot_raw_signal(ax, signal: np.ndarray, labels: np.ndarray) -> None:
    """
    Show the full moisture stream with each sample coloured by its true
    fault class.  This is the ground-truth view — what we're asking the
    classifier to reproduce.
    """
    t = np.arange(len(signal))
    _scatter_by_class(ax, t, signal, labels)
    ax.set_title("(a) Raw Signal — True Fault Labels", fontweight="bold")
    ax.set_xlabel("Time (samples)")
    ax.set_ylabel("ADC Reading  [0=wet ... dry=1500]")
    ax.legend(handles=_legend_patches(), loc="upper right", markerscale=6, fontsize=8)
    ax.grid(True, alpha=0.25)


def _plot_predictions(
    ax,
    signal: np.ndarray,
    valid_indices: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """
    Thin grey baseline = full raw stream.
    Coloured dots at window-centre positions = classifier output.
    Comparing this plot with (a) reveals where the model makes mistakes.
    """
    t = np.arange(len(signal))
    # Draw the full signal as a faint reference
    ax.plot(t, signal, color="lightgrey", linewidth=0.5, zorder=1)
    # Overlay coloured predictions at window centres
    _scatter_by_class(ax, valid_indices, signal[valid_indices], y_pred)
    ax.set_title("(b) Predicted Fault Types", fontweight="bold")
    ax.set_xlabel("Time (samples)")
    ax.set_ylabel("ADC Reading  [0=wet ... dry=1500]")
    ax.legend(handles=_legend_patches(), loc="upper right", markerscale=6, fontsize=8)
    ax.grid(True, alpha=0.25)


def _plot_feature_importance(ax, importances: np.ndarray) -> None:
    """
    Horizontal bar chart of Random Forest feature importances, sorted
    from highest (top) to lowest (bottom).  Reveals which statistical
    properties of the signal the model relies on most.
    """
    # Sort ascending so the most important feature appears at the top
    order = np.argsort(importances)
    names = [FEATURE_NAMES[i] for i in order]
    vals  = importances[order]

    bars = ax.barh(range(len(vals)), vals, align="center", color="steelblue", edgecolor="white")
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_title("(c) Feature Importances", fontweight="bold")
    ax.set_xlabel("Mean Decrease in Impurity")
    ax.grid(True, axis="x", alpha=0.25)

    # Label each bar with its value
    for bar, val in zip(bars, vals):
        ax.text(
            val + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=7,
        )


def _plot_confusion_matrix(ax, confusion: np.ndarray) -> None:
    """
    Annotated heatmap of the confusion matrix on the held-out test set.
    Rows = true class, columns = predicted class.
    """
    class_names = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES)]
    disp = ConfusionMatrixDisplay(confusion_matrix=confusion, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap="Blues", xticks_rotation=30)
    ax.set_title("(d) Confusion Matrix — Test Set", fontweight="bold")


# ── Public entry point ────────────────────────────────────────────────────────

def plot_all_results(
    signal: np.ndarray,
    labels: np.ndarray,
    valid_indices: np.ndarray,
    y_pred_all: np.ndarray,
    results: dict,
    out_path: str = "fault_detection_results.png",
) -> None:
    """
    Render all four diagnostic plots into a single figure and save to disk.

    Parameters
    ----------
    signal        : full moisture time series, shape [N]
    labels        : true per-sample fault labels, shape [N]
    valid_indices : original indices of window centres, shape [M]
    y_pred_all    : classifier predictions for every window, shape [M]
    results       : evaluation dict returned by SensorFaultDetector.evaluate()
    out_path      : file path for the saved PNG
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        "Soil Moisture Sensor Fault Detection — Random Forest",
        fontsize=13, fontweight="bold", y=1.01,
    )

    _plot_raw_signal(axes[0, 0], signal, labels)
    _plot_predictions(axes[0, 1], signal, valid_indices, y_pred_all)
    _plot_feature_importance(axes[1, 0], results["feature_importances"])
    _plot_confusion_matrix(axes[1, 1], results["confusion"])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved -> {out_path}")
    plt.show()
