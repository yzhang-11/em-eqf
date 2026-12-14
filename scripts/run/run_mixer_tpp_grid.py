#!/usr/bin/env python3
"""Compatibility entry point with the original mixer_tpp defaults."""

from functools import partial

if __package__:
    from . import run_grid
else:
    import run_grid

main = partial(
    run_grid.main,
    defaults={
        "model": "mixer_tpp",
        "base_config": "config/mixer_tpp.yaml",
        "attn_layers": "1,2",
    },
    default_name_prefix="mixer_tpp_grid",
)

if __name__ == "__main__":
    main()
