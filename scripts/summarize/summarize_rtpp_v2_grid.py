#!/usr/bin/env python3
"""Compatibility entry point for the original rtpp_v2 grid reports."""

from functools import partial

if __package__:
    from . import summarize_grid
else:
    import summarize_grid

DEFAULT_METRIC_KEYS = summarize_grid.TPP_METRIC_KEYS
collect_per_run_rows = partial(summarize_grid.collect_per_run_rows, legacy=True, variant_only=True)
group_rows = partial(summarize_grid.group_rows, variant_only=True)
group_best_rows = partial(summarize_grid.group_best_rows, variant_only=True)

main = partial(
    summarize_grid.main,
    default_metrics=DEFAULT_METRIC_KEYS,
    default_best_metric="nll_test_total",
    report_prefix="rtpp_v2_grid",
    legacy=True,
    variant_only=True,
)

if __name__ == "__main__":
    main()
