#!/usr/bin/env python3
"""Compatibility entry point for the original reg_mixer_attnpl grid reports."""

from functools import partial

if __package__:
    from . import summarize_grid
else:
    import summarize_grid

DEFAULT_METRIC_KEYS = summarize_grid.REGRESSION_METRIC_KEYS
collect_per_run_rows = partial(summarize_grid.collect_per_run_rows, legacy=True, include_test_ckpt_selects=False)
group_rows = summarize_grid.group_rows
group_best_rows = summarize_grid.group_best_rows

main = partial(
    summarize_grid.main,
    default_metrics=DEFAULT_METRIC_KEYS,
    default_best_metric="RMSE",
    report_prefix="reg_grid",
    legacy=True,
    include_test_ckpt_selects=False,
)

if __name__ == "__main__":
    main()
