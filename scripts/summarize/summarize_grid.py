#!/usr/bin/env python3
"""Summarize per-run test metrics and aggregate them by experiment variant."""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Sequence

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from automation import (
    build_variant_or_matrix_group_key,
    build_group_best_rows,
    build_group_stats_rows,
    group_by_key,
    resolve_best_metric_name,
    safe_mapping,
    split_seed_suffix,
    sort_group_type_name_key,
    collect_per_run_summary_rows,
    write_csv,
    write_json,
)


ROOT = Path(__file__).resolve().parents[2]

# Defaults retained by the original command-line entry points.
REGRESSION_METRIC_KEYS = (
    "RMSE",
    "MAE",
    "MSE",
    "MAPE",
    "R2",
    "PearsonR",
    "PearsonR_diff",
    "DA",
    "SpearmanR",
    "SpearmanR_diff",
    "DTW",
    "DTW_normalized",
)

TPP_METRIC_KEYS = (
    "nll_train_time",
    "nll_train_mag",
    "nll_train_total",
    "nll_train_b_smooth",
    "nll_train_b",
    "nll_val_time",
    "nll_val_mag",
    "nll_val_total",
    "nll_val_b_smooth",
    "nll_val_b",
    "nll_test_time",
    "nll_test_mag",
    "nll_test_total",
    "nll_test_b_smooth",
    "nll_test_b",
    "num_events_train",
    "num_events_val",
    "num_events_test",
)


def _parse_csv_text(raw: str) -> List[str]:
    return [token.strip() for token in str(raw).split(",") if token.strip()]


def _to_seed_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _resolve_target_seeds(seed_value, seeds_csv: str | None) -> List[int] | None:
    raw_tokens: List[str] = []
    if seeds_csv:
        raw_tokens.extend(_parse_csv_text(seeds_csv))
    if seed_value is not None:
        raw_tokens.append(str(seed_value))
    if not raw_tokens:
        return None

    out: List[int] = []
    seen = set()
    for token in raw_tokens:
        seed_int = _to_seed_int(token)
        if seed_int is None:
            raise ValueError(f"Invalid seed value: {token!r}")
        if seed_int in seen:
            continue
        seen.add(seed_int)
        out.append(seed_int)
    return sorted(out)


def _filter_rows_by_seeds(rows: Sequence[Dict], seeds: Sequence[int] | None) -> List[Dict]:
    if seeds is None:
        return list(rows)
    seed_set = {int(seed) for seed in seeds}
    return [
        row
        for row in rows
        if _to_seed_int(row.get("seed")) in seed_set
    ]


def _seed_report_dir_name(seeds: Sequence[int] | None) -> str | None:
    if seeds is None:
        return None
    if len(seeds) == 1:
        return f"seed_{int(seeds[0])}"
    return "seeds_" + "_".join(str(int(seed)) for seed in seeds)


def collect_per_run_rows(
    exp_dir: Path,
    metric_keys: Sequence[str],
    ckpt_select: str = "best",
    *,
    variant_only: bool = False,
    include_test_ckpt_selects: bool = True,
    legacy: bool = False,
) -> List[Dict]:
    def _row_extra_builder(item, run_name, **_):
        seed_only_variant = exp_dir.name if variant_only or not legacy else ""
        variant_name, seed_from_run_name = split_seed_suffix(run_name, seed_only_variant=seed_only_variant)
        is_matrix = not variant_only and seed_from_run_name is None and (
            legacy or (item.get("attn_layer_idx") is not None and item.get("load_strategy") is not None)
        )
        row_seed = item.get("seed")
        if row_seed is None:
            row_seed = seed_from_run_name
        row = {"variant_name": "" if is_matrix else variant_name}
        if not variant_only:
            variant_source = safe_mapping(item.get("variant_source"))
            row.update({
                "group_type": "matrix" if is_matrix else "variant",
                "source_run": variant_source.get("run"),
                "source_profile": variant_source.get("profile"),
                "source_trial": variant_source.get("trial"),
                "attn_layer_idx": item.get("attn_layer_idx"),
                "load_strategy": item.get("load_strategy"),
                "load_strategy_value": item.get("load_strategy_value"),
            })
        row.update({
            "seed": row_seed,
            "cuda_id": item.get("cuda_id"),
            "train_returncode": item.get("train_returncode"),
            "test_returncode": item.get("test_returncode"),
            "test_skipped_reason": item.get("test_skipped_reason"),
        })
        if include_test_ckpt_selects:
            row["test_ckpt_selects"] = item.get("test_ckpt_selects")
        return row

    return collect_per_run_summary_rows(
        exp_dir=exp_dir,
        metric_keys=metric_keys,
        ckpt_select=ckpt_select,
        strict_ckpt_select=not legacy,
        row_extra_builder=_row_extra_builder,
        sort_key_fn=lambda row: (
            str(row.get("variant_name") or ""),
            int(row["attn_layer_idx"]) if row.get("attn_layer_idx") is not None else 10**9,
            str(row.get("load_strategy") or ""),
            int(row["seed"]) if row.get("seed") is not None else 10**9,
            str(row["run"]),
        ),
    )


def _group_metadata(group_key, items, variant_only):
    first = items[0]
    if variant_only:
        return {"variant_name": group_key[1]}
    return {
        "group_type": first.get("group_type"),
        "group_name": group_key[1],
        "variant_name": first.get("variant_name"),
        "source_run": first.get("source_run"),
        "source_profile": first.get("source_profile"),
        "source_trial": first.get("source_trial"),
        "attn_layer_idx": first.get("attn_layer_idx"),
        "load_strategy": first.get("load_strategy"),
    }


def group_rows(rows: Sequence[Dict], metric_keys: Sequence[str], *, variant_only: bool = False) -> List[Dict]:
    def _base_row_builder(group_key, items):
        row = _group_metadata(group_key, items, variant_only)
        if not variant_only:
            row["load_strategy_value"] = items[0].get("load_strategy_value")
        return row

    return build_group_stats_rows(
        grouped=group_by_key(rows, build_variant_or_matrix_group_key),
        metric_keys=metric_keys,
        base_row_builder=_base_row_builder,
        sort_key_fn=sort_group_type_name_key,
    )


def group_best_rows(
    rows: Sequence[Dict], metric: str, maximize: bool, *, variant_only: bool = False,
) -> List[Dict]:
    grouped = group_by_key(rows, build_variant_or_matrix_group_key)
    has_best_run = any(row.get(metric) is not None for items in grouped.values() for row in items)

    def _base_row_builder(group_key, items, best):
        row = _group_metadata(group_key, items, variant_only)
        if has_best_run:
            result = best or {}
            row.update({key: result.get(key) for key in ("run_dir", "metrics_path", "status_ok")})
        return row

    return build_group_best_rows(
        grouped=grouped,
        metric=metric,
        maximize=maximize,
        base_row_builder=_base_row_builder,
        sort_key_fn=sort_group_type_name_key,
    )


def parse_args(default_metrics=None, default_best_metric=None, *, legacy=False):
    parser = argparse.ArgumentParser(description="Summarize test metrics from an experiment grid.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Single seed to summarize, e.g. 0. If omitted with --seeds, all seeds are included.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seeds to summarize, e.g. 0,1,2. Can be combined with --seed.",
    )
    parser.add_argument(
        "--exp_dir",
        type=str,
        required=True,
        help="Experiment directory containing summary.json and per-run test metrics.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help=(
            "Output directory. Defaults to <exp_dir>/shared/reports, "
            "with a subdirectory when --seed/--seeds is provided."
        ),
    )
    parser.add_argument(
        "--metrics",
        type=str,
        default=",".join(default_metrics) if default_metrics else None,
        required=default_metrics is None,
        help="Comma-separated metric keys to collect and aggregate.",
    )
    parser.add_argument(
        "--best_metric",
        type=str,
        default=default_best_metric,
        help="Metric used to select the best run in each group. Defaults to the first metric.",
    )
    parser.add_argument(
        "--best_mode",
        type=str,
        choices=["max", "min"],
        default="min",
        help="Whether best metric is maximized or minimized.",
    )
    parser.add_argument(
        "--ckpt_select",
        type=str,
        choices=["best", "last", "auto"],
        default="best",
        help=("Select best or last test metrics. Use auto to accept any test metrics file."
              + (" Missing best or last metrics fall back to another test file." if legacy else "")),
    )
    return parser.parse_args()


def main(
    *,
    default_metrics=None,
    default_best_metric=None,
    report_prefix="grid",
    variant_only=False,
    include_test_ckpt_selects=True,
    legacy=False,
):
    args = parse_args(default_metrics, default_best_metric, legacy=legacy)
    target_seeds = _resolve_target_seeds(args.seed, args.seeds)

    exp_dir = Path(args.exp_dir)
    if not exp_dir.is_absolute():
        exp_dir = (ROOT / exp_dir).resolve()
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment dir not found: {exp_dir}")

    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
    else:
        seed_dir_name = _seed_report_dir_name(target_seeds)
        out_dir = exp_dir / "shared/reports" / seed_dir_name if seed_dir_name else exp_dir / "shared/reports"

    metric_keys = _parse_csv_text(args.metrics)
    if not metric_keys:
        raise ValueError("--metrics must contain at least one key")
    best_metric = args.best_metric or metric_keys[0]
    if not legacy and best_metric.lower() not in {key.lower() for key in metric_keys}:
        raise ValueError("--best_metric must be included in --metrics")

    per_run_rows = collect_per_run_rows(
        exp_dir, metric_keys, ckpt_select=args.ckpt_select,
        variant_only=variant_only, include_test_ckpt_selects=include_test_ckpt_selects, legacy=legacy,
    )
    per_run_rows = _filter_rows_by_seeds(per_run_rows, target_seeds)
    group_stats = group_rows(per_run_rows, metric_keys, variant_only=variant_only)
    best_rows = group_best_rows(
        per_run_rows,
        metric=resolve_best_metric_name(per_run_rows, best_metric),
        maximize=(args.best_mode == "max"),
        variant_only=variant_only,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    per_run_csv = out_dir / f"{report_prefix}_metrics_per_run.csv"
    group_csv = out_dir / f"{report_prefix}_metrics_group_mean_std.csv"
    best_csv = out_dir / f"{report_prefix}_metrics_group_best.csv"
    summary_json = out_dir / f"{report_prefix}_metrics_summary.json"

    write_csv(per_run_csv, per_run_rows)
    write_csv(group_csv, group_stats)
    write_csv(best_csv, best_rows)

    payload = {
        "exp_dir": str(exp_dir),
        "out_dir": str(out_dir),
        "seed": int(target_seeds[0]) if target_seeds is not None and len(target_seeds) == 1 else None,
        "seeds": target_seeds,
        "n_runs": len(per_run_rows),
        "metric_keys": metric_keys,
        "best_metric": best_metric,
        "best_mode": args.best_mode,
        "ckpt_select": args.ckpt_select,
        "files": {
            "per_run_csv": str(per_run_csv),
            "group_mean_std_csv": str(group_csv),
            "group_best_csv": str(best_csv),
        },
    }
    write_json(summary_json, payload)

    if target_seeds is not None:
        print(f"[OK] seeds: {target_seeds}")
    print(f"[OK] per-run rows: {len(per_run_rows)}")
    print(f"[OK] group rows: {len(group_stats)}")
    print(f"[OK] best rows: {len(best_rows)}")
    print(f"[OUT] {per_run_csv}")
    print(f"[OUT] {group_csv}")
    print(f"[OUT] {best_csv}")
    print(f"[OUT] {summary_json}")


if __name__ == "__main__":
    main()
