## Automation Modules

This folder contains shared automation logic used by experiment runners under `scripts/` (primarily `scripts/run/`).

- `experiment_layout.py`: experiment folder/bootstrap helpers (workspace creation, snapshots, JSON writes, GPU parallel caps, resume summary loading).
- `grid_common.py`: shared grid-runner execution utilities (exp-config overrides, parsing, train/test task execution, parallel scheduling).
- `optuna_common.py`: shared Optuna profile runner utilities.
- `grid_script_utils.py`: shared runner-script helpers (run-name normalization, grid-point expansion, load-strategy parsing, encoder-load strategy apply).
- `summary_script_utils.py`: shared summarizer helpers (seed suffix parse, summary dedupe, cfg-path resolve, tf/mf group-mode inference, per-run row collection template and common group-key builders).

Import shared modules directly from `automation`; invoke scripts in their functional subdirectory.

## Experiment grids

`run_grid.py` runs the model named in an experiment YAML. Use `grid.points` for named variants. Shared settings belong in `grid.common.overrides` and per-variant settings in each point's `overrides`.

```bash
python scripts/run/run_grid.py \
  --exp_config config/experiments/clf_mixer_multiwindow_pretrain_v1.yaml
```

`summarize_grid.py` reads an experiment's `summary.json` and aggregates the requested test metrics across seeds.

```bash
python scripts/summarize/summarize_grid.py \
  --exp_dir experiments/clf_mixer_multiwindow_pretrain_v1_bce \
  --ckpt_select best \
  --metrics pr_auc,auc,f1,brier,bce \
  --best_metric pr_auc \
  --best_mode max
```

Reports use the `grid_metrics_*` prefix under the experiment's `shared/reports` directory. The explicit `best` and `last` selections count missing metrics as missing. Use `--ckpt_select auto` to accept any saved test report. The original Mixer, ETAS, and RTPP summary commands retain their default metrics and report filenames.
