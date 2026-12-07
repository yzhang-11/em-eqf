"""Shared ROC and precision–recall figures for the classifier baseline notebooks."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

from src.utils.classifier_compare_utils import build_rf_em_window_ci_cache, window_model_rows


def classification_curves(labels, probabilities):
    """Return each curve and its score computed from the same probabilities."""
    fpr, tpr, _ = roc_curve(labels, probabilities)
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    return {"roc": (fpr, tpr, auc(fpr, tpr)),
            "pr": (recall, precision, average_precision_score(labels, probabilities))}


def plot_classifier_facets(windows, *, bootstrap_preset, classifier_name="EM-EQF",
                           use_hierarchical_seed_sample=True, include_combined=False):
    """Plot seed-ensemble curves with matching point estimates and paired bootstrap intervals."""
    if not 1 <= len(windows) <= 6:
        raise ValueError("A 2 × 3 figure requires one to six forecast windows")
    intervals = build_rf_em_window_ci_cache(
        windows, bootstrap_preset=bootstrap_preset, left_model_name="RF", right_model_name=classifier_name,
        use_hierarchical_seed_sample=use_hierarchical_seed_sample, seed_aggregation="mean",
        point_estimate_mode="ensemble",
    )
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "font.size": 9.6, "axes.labelsize": 9.4,
        "legend.fontsize": 8.8, "xtick.labelsize": 8.4, "ytick.labelsize": 8.4, "axes.linewidth": .9,
    }
    with plt.rc_context(style):
        figures, grids = {}, {}
        for curve in ("roc", "pr"):
            figures[curve], grids[curve] = plt.subplots(2, 3, figsize=(11.4, 7.6))
        if include_combined:
            figures["combined"], paired_axes = plt.subplots(len(windows), 2, squeeze=False,
                                                            figsize=(9, 2.6 * len(windows)),
                                                            layout="constrained")
        for i, (window, ci) in enumerate(zip(windows, intervals)):
            models = window_model_rows(window, right_model_name=classifier_name)
            curves = {name: classification_curves(model["y_true"], model["y_prob"])
                      for name, model in models.items()}
            prevalence = np.mean(models["RF"]["y_true"])
            title = rf"$M_{{th}}$={window['Mf']:.1f}, $W_f$={window['Tfore']}"
            for col, curve in enumerate(("roc", "pr")):
                ax = grids[curve].flat[i]
                _plot_panel(ax, curve, title, curves, ci, prevalence, classifier_name)
                ax.text(.02, .98, f"({chr(ord('a') + i)})", transform=ax.transAxes, va="top",
                        fontsize=10.1, bbox=dict(boxstyle="round,pad=.15", facecolor="white", edgecolor=".8"))
                if include_combined:
                    _plot_panel(paired_axes[i, col], curve, title, curves, ci, prevalence, classifier_name)
        for curve, grid in grids.items():
            for ax in grid.flat[len(windows):]:
                ax.set_axis_off()
            parent = grid.flat[-1] if len(windows) < grid.size else figures[curve]
            parent.legend(handles=_legend(classifier_name, curve), loc="lower right", frameon=False)
            figures[curve].subplots_adjust(top=.91, bottom=.08, left=.07, right=.98, hspace=.44, wspace=.32)
        if include_combined:
            figures["combined"].legend(handles=_legend(classifier_name, "roc")[:-1],
                                       loc="outside upper center", ncols=4, frameon=False)
        return figures


# Colors and line styles follow section 10 of the original single-window notebook.
_STYLES = (("rf", "#3E5C76", "#AFC2D6", "--", 1.8), ("em", "#5B4F45", "#D7C4B6", "-", 2.0))


def _plot_panel(ax, curve, title, curves, ci, prevalence, classifier_name):
    roc = curve == "roc"
    metric = "AUC" if roc else "AP"
    notes = []
    for name, (suffix, color, band, ls, width) in zip(("RF", classifier_name), _STYLES):
        x, y, score = curves[name][curve]
        grid, low, high = ci[f"{curve}_{suffix}"]
        ax.fill_between(grid, low, high, color=band, edgecolor=color, alpha=.18, linewidth=.2)
        if roc:
            ax.plot(x, y, color=color, ls=ls, lw=width)
        else:
            # sklearn returns decreasing recall. Hold each precision until the next recall.
            ax.step(x, y, where="post", color=color, ls=ls, lw=width)
        lo, hi = ci[f"{metric.lower()}_ci_{suffix}"]
        notes.append(f"{metric} {name}={score:.3f} [{lo:.3f}, {hi:.3f}]")
    if roc:
        ax.plot([0, 1], [0, 1], color=".55", lw=.9, ls=":")
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate")
    else:
        ax.hlines(prevalence, 0, 1, colors=".45", linestyles=":", linewidth=1.)
        ax.set(xlabel="Recall", ylabel="Precision")
        notes.append(f"Random baseline (p = {prevalence:.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    ax.set_title(title, fontsize=9.3, pad=8)
    ax.grid(True, linestyle="--", linewidth=.45, alpha=.25)
    ax.tick_params(direction="in", length=3.3, width=.8)
    ax.text(.97 if roc else .03, .03, "\n".join(notes), transform=ax.transAxes,
            ha="right" if roc else "left", va="bottom", fontsize=7.9,
            bbox=dict(boxstyle="round,pad=.2", facecolor="white", edgecolor=".65", alpha=.92))


def _legend(classifier_name, curve):
    lines, bands = [], []
    for name, (_, color, band, ls, width) in zip(("RF", classifier_name), _STYLES):
        lines.append(Line2D([], [], color=color, lw=width, ls=ls, label=name))
        bands.append(Patch(facecolor=band, edgecolor="none", alpha=.18, label=f"{name} 95% CI"))
    baseline = "Random baseline" if curve == "roc" else "PR baseline"
    return [*lines, *bands, Line2D([], [], color=".5", lw=.9, ls=":", label=baseline)]
