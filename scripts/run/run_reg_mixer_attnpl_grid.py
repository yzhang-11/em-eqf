#!/usr/bin/env python3
"""Compatibility entry point with the original reg_mixer_attnpl defaults."""

from functools import partial

if __package__:
    from . import run_grid
else:
    import run_grid

main = partial(
    run_grid.main,
    defaults={
        "model": "reg_mixer_attnpl_t",
        "base_config": "config/reg_mixer_attnpl_t.yaml",
        "attn_layers": "1,2",
        "load_strategies": (
            "none:none,load_3:input_layer0_layer1,input:input_layer,layer0:layer0,"
            "layer1:layer1,load_l1:layer0_input,load_l2:layer1_input"
        ),
    },
    default_name_prefix="reg_mixer_attnpl_grid",
)

if __name__ == "__main__":
    main()
