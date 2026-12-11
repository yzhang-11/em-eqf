import json

import pytest

from scripts.summarize import summarize_etas_grid, summarize_rtpp_v2_grid


@pytest.mark.parametrize("summarizer", [summarize_etas_grid, summarize_rtpp_v2_grid])
def test_seed_only_runs_share_a_group(summarizer, tmp_path):
    scores = {"seed_0": 1.0, "seed_1": 2.0, "seed_2": 3.0, "variant_seed_0": 4.0}
    for run_name, score in scores.items():
        run_dir = tmp_path / "runs" / run_name
        run_dir.mkdir(parents=True)
        (run_dir / "metrics_test_best_1.json").write_text(json.dumps({"nll_test_time": score}))
    (tmp_path / "summary.json").write_text(json.dumps([{"run": name} for name in scores]))

    rows = summarizer.collect_per_run_rows(tmp_path, ["nll_test_time"])
    groups = {row["variant_name"]: row for row in summarizer.group_rows(rows, ["nll_test_time"])}

    assert {row["run"]: row["seed"] for row in rows} == {
        "seed_0": 0, "seed_1": 1, "seed_2": 2, "variant_seed_0": 0,
    }
    assert set(groups) == {tmp_path.name, "variant"}
    assert groups[tmp_path.name]["n_runs"] == 3
    assert groups[tmp_path.name]["nll_test_time_mean"] == 2.0
    assert groups[tmp_path.name]["nll_test_time_std"] == 1.0
    assert groups["variant"]["n_runs"] == 1
