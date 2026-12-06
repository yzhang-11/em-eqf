"""Diagnostics for exceedance probability and magnitude on nonempty windows."""

import numpy as np
from sklearn.metrics import average_precision_score


def score_extreme_windows(output):
    extreme = output["is_extreme"]
    probability = output["extreme_probability"]
    scores = dict(window_count=len(extreme), extreme_count=int(extreme.sum()),
                  extreme_brier=float(np.mean((probability - extreme) ** 2)),
                  extreme_average_precision=None, extreme_mae=None, extreme_rmse=None,
                  extreme_bias=None, tail_head_mae=None)
    if extreme.any():
        target = output["target"][extreme]
        error = output["prediction"][extreme] - target
        scores.update(extreme_average_precision=float(average_precision_score(extreme, probability)),
                      extreme_mae=float(np.abs(error).mean()),
                      extreme_rmse=float(np.sqrt(np.mean(error ** 2))),
                      extreme_bias=float(error.mean()),
                      tail_head_mae=float(np.abs(output["extreme_magnitude"][extreme] - target).mean()))
    return scores
