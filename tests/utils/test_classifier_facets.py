import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.metrics import auc, average_precision_score, roc_auc_score

from src.utils.bootstrap_presets import PairedBootstrapPreset
from src.utils.classifier_facets import plot_classifier_facets


def test_annotations_match_drawn_ensemble_curves_when_seed_scores_disagree():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([[.86, .71, .20, .76], [.78, .38, .51, .58]])
    ensemble = scores.mean(axis=0)
    seed_auc = np.mean([roc_auc_score(labels, p) for p in scores])
    assert seed_auc != roc_auc_score(labels, ensemble)
    data = {"y_true": labels, "y_prob": ensemble, "seed_probs": scores,
            "metrics": {"auc": seed_auc, "pr_auc": np.mean([average_precision_score(labels, p) for p in scores])}}
    windows = [{"Tfore": 90, "Mf": 5.5, "models": {"RF": data, "EM-EQF": data}}]
    figures = plot_classifier_facets(windows, classifier_name="EM-EQF",
                                     bootstrap_preset=PairedBootstrapPreset(n_resamples_curve=12, n_resamples_metric=12))
    for kind, metric, expected in [("roc", "AUC", roc_auc_score(labels, ensemble)),
                                   ("pr", "AP", average_precision_score(labels, ensemble))]:
        fig = figures[kind]
        ax = fig.axes[0]
        vertices = ax.lines[1].get_path().vertices
        assert auc(vertices[:, 0], vertices[:, 1]) == pytest.approx(expected)
        assert any(f"{metric} EM-EQF={expected:.3f}" in text.get_text() for text in ax.texts)
        assert len(fig.axes) == 6
        plt.close(fig)


def test_ensemble_band_rebuilds_probabilities_for_each_bootstrap_draw():
    from sklearn.metrics import precision_recall_curve, roc_curve
    from src.utils.bootstrap_ci import BootstrapConfig, bootstrap_multi_model_curve_ci_hierarchical

    labels = np.array([0, 0, 1, 1])
    seeds = np.array([[.3, .2, .4, .8], [.55, .45, .3, .1]])
    config = BootstrapConfig(n_resamples=1, seed=2)
    rng = np.random.default_rng(config.seed)
    sampled_seeds = rng.integers(0, len(seeds), size=len(seeds))
    origins = rng.integers(0, len(labels), size=len(labels))
    score = seeds[sampled_seeds][:, origins].mean(axis=0)
    for curve in ("roc", "pr"):
        band = bootstrap_multi_model_curve_ci_hierarchical(
            labels, {"EM-EQF": seeds}, curve=curve, config=config, point_estimate_mode="ensemble",
        ).model_results["EM-EQF"]
        if curve == "roc":
            fpr, tpr, _ = roc_curve(labels[origins], score)
            expected = np.interp(band.grid, fpr, tpr)
            expected[0], expected[-1] = 0., 1.
        else:
            precision, recall, _ = precision_recall_curve(labels[origins], score)
            expected = [precision[np.flatnonzero(recall >= r)[-1]] for r in band.grid]
        np.testing.assert_allclose(band.ci_low, expected)
        np.testing.assert_allclose(band.ci_high, expected)
