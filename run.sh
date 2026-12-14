#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-/opt/anaconda3/envs/fa_mamba_clean/bin/python}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

regression_metrics=RMSE,MAE,MSE,MAPE,R2,PearsonR,PearsonR_diff,DA,SpearmanR,SpearmanR_diff,DTW,DTW_normalized
classification_metrics=pr_auc,auc,f1,brier,bce

show_run_commands() {
  cat <<'HELP'
用法  bash run.sh <命令> [Python 脚本参数]
可用 PYTHON_BIN=python 指定 Python 解释器。

回归
  reg-mixer                 Mixer 回归 9-seed 实验
  reg-mixer-summary         汇总 Mixer 回归的 last 指标
  reg-mixer-ablation        Mixer 回归消融网格
  reg-pretrain-summary      汇总 Mixer 回归预训练来源对照
  lstm-reg                  与 Mixer 数据切分对齐的 LSTM 9-seed 实验
  lstm-reg-summary          汇总 LSTM 回归的 last 指标
  lstm-grid                 LSTM 的预测窗与震级阈值网格

分类
  clf-multiwindow           多窗口分类预训练对照
  clf-multiwindow-summary   汇总多窗口分类的 best 指标
  clf-grid                  单窗口分类网格
  clf-pretrain-grid         单窗口分类预训练对照

时间点过程
  tpp-pretrain              Mixer TPP 预训练网格
  tpp-scedc                 SCEDC Mixer TPP 网格
  tpp-scedc-summary         汇总 SCEDC Mixer TPP 的 best 指标
  etas-grid                 多数据集 ETAS 网格
  rtpp-grid                 多数据集 RTPP 网格
  oracle-grid               多数据集 Oracle 网格

通用入口
  train / test              单次训练或测试，参数传给 main.py
  grid                      传入 --exp_config 启动其他实验网格
  summarize                 传入 --exp_dir 和 --metrics 汇总其他网格
  reg-optuna                Mixer 回归 Optuna profiles
  reg-backfill              补跑回归网格测试，传入 --exp_dir
  optuna-backfill           补跑 Optuna trial 测试，传入 --run_root
  sliding-test              按 seed 评估滑动窗，传入 --runs-dir 和 --seeds
  sliding-summary           汇总滑动窗指标，传入 --exp_dir
  sliding-by-split          按起始切分汇总滑动窗指标，传入实验目录

示例
  bash run.sh reg-mixer-summary
  bash run.sh lstm-reg-summary --seeds 0,1,2
  bash run.sh test --model lstm --checkpoint_dir checkpoints/lstm_20261204-165050 --ckpt_select last
  bash run.sh sliding-test --runs-dir experiments/netas/etas/split_0p7/runs --seeds 0 1 2 --dry-run -- --eval-range test
HELP
}

run_configured_grid() {
  local exp_config="$1"
  shift
  "$python_bin" scripts/run/run_grid.py --exp_config "$exp_config" "$@"
}

summarize_regression_experiment() {
  local exp_dir="$1"
  local ckpt_select="$2"
  shift 2
  "$python_bin" scripts/summarize/summarize_grid.py \
    --exp_dir "$exp_dir" --ckpt_select "$ckpt_select" \
    --metrics "$regression_metrics" --best_metric RMSE --best_mode min "$@"
}

action="${1:-help}"
if (( $# > 0 )); then
  shift
fi

case "$action" in
  help|-h|--help)
    show_run_commands
    ;;

  # 回归
  reg-mixer)
    run_configured_grid config/experiments/reg_mixer_attnpl_full_conv_multiseed.yaml "$@"
    ;;
  reg-mixer-summary)
    summarize_regression_experiment experiments/reg_mixer_full_conv_233001_9_seeds last "$@"
    ;;
  reg-mixer-ablation)
    run_configured_grid config/experiments/reg_mixer_attnpl_grid.yaml "$@"
    ;;
  reg-pretrain-summary)
    summarize_regression_experiment experiments/reg_mixer_pretrain_sources_6_seeds best "$@"
    ;;
  lstm-reg)
    "$python_bin" scripts/run/run_lstm_mf_tf_grid.py \
      --exp_config config/experiments/lstm_chuandian_regression_multiseed.yaml "$@"
    ;;
  lstm-reg-summary)
    summarize_regression_experiment experiments/lstm_chuandian_regression_9_seeds last "$@"
    ;;
  lstm-grid)
    "$python_bin" scripts/run/run_lstm_mf_tf_grid.py \
      --exp_config config/experiments/lstm_mf_tf_grid.yaml "$@"
    ;;

  # 分类
  clf-multiwindow)
    run_configured_grid config/experiments/clf_mixer_multiwindow_pretrain_v1.yaml "$@"
    ;;
  clf-multiwindow-summary)
    "$python_bin" scripts/summarize/summarize_grid.py \
      --exp_dir experiments/clf_mixer_multiwindow_pretrain_v1_bce --ckpt_select best \
      --metrics "$classification_metrics" --best_metric pr_auc --best_mode max "$@"
    ;;
  clf-grid)
    "$python_bin" scripts/run/run_clf_mf_tf_grid.py \
      --exp_config config/experiments/clf_mf_tf_grid.yaml --exp_name clf_grid_parallel_0 "$@"
    ;;
  clf-pretrain-grid)
    "$python_bin" scripts/run/run_clf_mf_tf_grid.py \
      --exp_config config/experiments/clf_single_window_pretrain.yaml "$@"
    ;;

  # 时间点过程
  tpp-pretrain)
    run_configured_grid config/experiments/mixer_tpp_pre_v1.yaml --resume_exp --skip_done "$@"
    ;;
  tpp-scedc)
    run_configured_grid config/experiments/mixer_tpp_grid.yaml "$@"
    ;;
  tpp-scedc-summary)
    "$python_bin" scripts/summarize/summarize_grid.py \
      --exp_dir checkpoints_v2/scedc/mixer_tpp_scedc_3seeds_equal --ckpt_select best \
      --metrics nll_test_total,nll_test_time,nll_test_mag,nll_test_b,nll_test_b_smooth,num_events_test \
      --best_metric nll_test_total --best_mode min "$@"
    ;;
  etas-grid)
    "$python_bin" scripts/run/run_etas_grid.py --exp_config config/experiments/etas_multi_ds_bg.yaml "$@"
    ;;
  rtpp-grid)
    "$python_bin" scripts/run/run_rtpp_v2_grid.py --exp_config config/experiments/rtpp_v2_multi_ds_bg.yaml "$@"
    ;;
  oracle-grid)
    "$python_bin" scripts/run/run_oracle_grid.py --exp_config config/experiments/oracle_multi_dataset.yaml "$@"
    ;;

  # 通用入口与维护
  train|test)
    "$python_bin" main.py --mode "$action" "$@"
    ;;
  grid)
    "$python_bin" scripts/run/run_grid.py "$@"
    ;;
  summarize)
    "$python_bin" scripts/summarize/summarize_grid.py "$@"
    ;;
  reg-optuna)
    "$python_bin" scripts/run/run_reg_mixer_attnpl_t_optuna_profiles.py \
      --profiles auto --optuna_trials 20 --out_dir experiments/reg_mixer_attnpl_t_optuna "$@"
    ;;
  reg-backfill)
    "$python_bin" scripts/maintenance/backfill_reg_grid_tests.py "$@"
    ;;
  optuna-backfill)
    "$python_bin" scripts/maintenance/backfill_optuna_trial_tests.py "$@"
    ;;
  sliding-test)
    "$python_bin" scripts/run/run_sliding_window_forecast_for_seeds.py "$@"
    ;;
  sliding-summary)
    "$python_bin" scripts/summarize/summarize_sliding_window_eval.py "$@"
    ;;
  sliding-by-split)
    "$python_bin" scripts/summarize/summarize_sliding_window_eval_by_split_start.py "$@"
    ;;
  *)
    printf '未知命令 %s\n\n' "$action" >&2
    show_run_commands >&2
    exit 2
    ;;
esac
