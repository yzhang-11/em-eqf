#!/usr/bin/env python3
"""Compatibility entry point for the original mixer_tpp grid reports."""

from functools import partial

if __package__:
    from . import summarize_grid
else:
    import summarize_grid

DEFAULT_METRIC_KEYS = summarize_grid.TPP_METRIC_KEYS
collect_per_run_rows = partial(summarize_grid.collect_per_run_rows, legacy=True)
group_rows = summarize_grid.group_rows
group_best_rows = summarize_grid.group_best_rows

main = partial(
    summarize_grid.main,
    default_metrics=DEFAULT_METRIC_KEYS,
    default_best_metric="nll_test_total",
    report_prefix="mixer_tpp_grid",
    legacy=True,
)

if __name__ == "__main__":
    main()
