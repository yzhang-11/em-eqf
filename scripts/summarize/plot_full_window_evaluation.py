"""Recompute M-tests and render paper figures from frozen calibration reports."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.bootstrap_ci import _make_block_sampler
from src.utils.catalog_tests import compute_magnitude_distribution, magnitude_test_from_counts

LEVELS = (80, 90, 95)
REGIONS = {'swc': 'SWC', 'scsn': 'SCSN'}
METRICS = [
    *(f'count_coverage_{level}' for level in LEVELS),
    'mean_width_95', 'median_width_95', 'm_valid_windows', 'm_reject_rate',
]


def subsample_upper_tails(simulations, observed, sampling_seed):
    rng = np.random.default_rng(sampling_seed)
    tails = []
    for _ in range(8):
        subset = rng.choice(len(simulations), size=256, replace=False)
        result = magnitude_test_from_counts(
            simulations[subset], observed, get_counts=np.asarray,
            verbose=False, debug=False, return_quantiles=True,
        )
        if result['delta_1'] is not None:
            tails.append(result['delta_1'])
    return dict(m_256_valid=len(tails), m_256_rejections=sum(x < .05 for x in tails),
                m_256_tail_min=min(tails, default=np.nan), m_256_tail_max=max(tails, default=np.nan))


def score_archived_windows(archive, observations):
    """Use archived N metrics and replay M with consistently binned observations."""
    frame = pd.read_csv(archive / 'calibration/window_scores.csv')
    if set(frame.region) != set(REGIONS):
        raise ValueError('The calibration archive must include SWC and SCSN.')
    rows, examples = [], {}
    for region, regional in frame.groupby('region', sort=False):
        times, mags, test_start, test_end, mc = observations[region]
        seeds = sorted(regional.seed.unique())
        if seeds != list(range(5)):
            raise ValueError(f'{region}: expected all five frozen seeds, found {seeds}.')
        for seed, fit in regional.groupby('seed', sort=True):
            fit = fit.sort_values('window')
            bounds = fit[['start', 'end']].to_numpy()
            np.testing.assert_allclose(bounds[:-1, 1], bounds[1:, 0], atol=1e-8, rtol=0)
            np.testing.assert_allclose(
                [bounds[0, 0], bounds[-1, 1]], [test_start, test_end], atol=1e-6, rtol=0,
            )
            durations = bounds[:, 1] - bounds[:, 0]
            np.testing.assert_allclose(durations[~fit.partial_window], 30, atol=1e-8, rtol=0)
            np.testing.assert_array_equal(durations < 30 - 1e-8, fit.partial_window)
            np.testing.assert_array_equal(fit.window, np.arange(len(fit)))
            full = fit.loc[~fit.partial_window, 'window'].tolist()
            if not full:
                raise ValueError(f'{region} seed {seed}: no complete windows.')
            selected = {full[0], full[(len(full) - 1) // 2], full[-1]} if seed == seeds[0] else set()
            with np.load(archive / f'calibration/{region}_seed_{seed}.npz') as counts:
                for column in ('start', 'end', 'observed_count'):
                    np.testing.assert_allclose(counts[column], fit[column], atol=1e-8, rtol=0)
                count_draws = counts['sim_count']
                for index, row in enumerate(fit.to_dict('records')):
                    window = row['window']
                    left, right = np.searchsorted(times, [row['start'], row['end']], side='left')
                    # Use the archived draws' float32 magnitude precision at bin edges.
                    bins, observed = compute_magnitude_distribution(
                        mags[left:right].astype(np.float32), min_mw=mc, max_mw=10, dmw=.1,
                    )
                    with np.load(archive / f'magnitude_test/windows/{region}_seed_{seed}/{window:04d}.npz') as saved:
                        np.testing.assert_allclose(
                            [saved['start'], saved['end']], bounds[index], atol=1e-8, rtol=0,
                        )
                        np.testing.assert_array_equal(saved['magnitude_bins'], bins)
                        simulations = saved['simulation_histograms']
                    draws = count_draws[index]
                    np.testing.assert_array_equal(simulations.sum(axis=1), draws)
                    if len(draws) != 512 or int(observed.sum()) != row['observed_count']:
                        raise ValueError(f'{region} seed {seed} window {window}: archive/catalog mismatch.')
                    result = magnitude_test_from_counts(
                        simulations, observed, get_counts=np.asarray,
                        verbose=False, debug=False, return_quantiles=True,
                    )
                    null = np.asarray(result['test_distribution'])
                    upper = result['delta_1']
                    row.update(m_upper_tail=upper, m_valid_draws=len(null),
                               m_mc_low=np.nan, m_mc_high=np.nan, m_reject=np.nan,
                               m_status='empty observation' if not observed.any() else 'empty simulation')
                    if upper is not None:
                        exceed = np.count_nonzero(null >= result['obs_d_statistic'])
                        interval = binomtest(exceed, len(null)).proportion_ci(method='wilson')
                        row.update(m_mc_low=interval.low, m_mc_high=interval.high,
                                   m_reject=float(upper < .05), m_status='valid')
                        if interval.low <= .05 <= interval.high:
                            row.update(subsample_upper_tails(simulations, observed, 20261102 + 1000 * seed + window))
                    rows.append(row)
                    if window in selected:
                        examples.setdefault(region, []).append((window, draws.copy(), row, null,
                                                                result['obs_d_statistic']))
    return pd.DataFrame(rows), examples


def fit_metrics(rows):
    width = rows['count_width_95']
    return np.array([
        *(rows[f'count_coverage_{level}'].mean() for level in LEVELS),
        width.mean(), width.median(), rows.m_reject.count(), rows.m_reject.mean(),
    ])


def summarize(frame, block_size, repeats):
    fit_rows, summaries = [], []
    for region, regional in frame.loc[~frame.partial_window].groupby('region'):
        fits = [fit.sort_values('window') for _, fit in regional.groupby('seed')]
        reference = fits[0][['start', 'end', 'observed_count']].to_numpy()
        for fit in fits:
            np.testing.assert_array_equal(fit[['start', 'end', 'observed_count']], reference)
            fit_rows.append(dict(region=region, seed=fit.seed.iloc[0], windows=len(fit),
                                 **dict(zip(METRICS, fit_metrics(fit)))))
        n = len(reference)
        rng = np.random.default_rng(20261102)
        sample = _make_block_sampler(n, block_size=block_size, circular_block=True)
        values = np.array([fit_metrics(fit) for fit in fits])
        coverage = np.stack([fit[[f'count_coverage_{level}' for level in LEVELS]].to_numpy(float)
                             for fit in fits])
        widths = np.stack([fit.count_width_95.to_numpy(float) for fit in fits])
        rejects = np.stack([fit.m_reject.to_numpy(float) for fit in fits])
        indices = np.stack([sample(rng) for _ in range(repeats)])
        fit_indices = rng.integers(len(fits), size=(repeats, len(fits), 1))
        shared = indices[:, None, :]
        w = widths[fit_indices, shared]
        r = rejects[fit_indices, shared]
        valid = np.isfinite(r).sum(axis=2)
        rates = np.full(valid.shape, np.nan)
        np.divide(np.nansum(r, axis=2), valid, out=rates, where=valid > 0)
        boot = np.column_stack([
            coverage[fit_indices, shared].mean(axis=2).mean(axis=1),
            w.mean(axis=2).mean(axis=1),
            np.median(w, axis=2).mean(axis=1),
            valid.mean(axis=1),
            pd.DataFrame(rates).mean(axis=1),
        ])
        point = pd.DataFrame(values).mean(axis=0)
        low, high = pd.DataFrame(boot).quantile([.025, .975]).to_numpy()
        summaries.extend(dict(region=region, windows=n, seeds=len(fits), metric=metric,
                              estimate=estimate, low95=a, high95=b, block_windows=block_size,
                              bootstrap_replicates=repeats)
                         for metric, estimate, a, b in zip(METRICS, point, low, high))
    return pd.DataFrame(fit_rows), pd.DataFrame(summaries)


def render_figures(frame, summary, examples, out=None):
    figures = {}
    full = frame.loc[~frame.partial_window]
    fig, (coverage_ax, magnitude_ax) = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    coverage_ax.plot([78, 98], [78, 98], '--', color='.55', label='Nominal')
    for offset, (region, label) in zip((-.3, .3), REGIONS.items()):
        color = {'swc': 'tab:blue', 'scsn': 'tab:orange'}[region]
        selected = summary.loc[summary.region == region].set_index('metric')
        coverage = selected.loc[[f'count_coverage_{level}' for level in LEVELS]]
        x = np.array(LEVELS) + offset
        coverage_ax.vlines(x, coverage.low95 * 100, coverage.high95 * 100, color=color)
        coverage_ax.scatter(x, coverage.estimate * 100, color=color, label=label)
        tails = np.sort(full.loc[full.region == region, 'm_upper_tail'].dropna())
        if tails.size:
            magnitude_ax.step(np.r_[0, tails, 1], np.r_[0, np.arange(1, tails.size + 1) / tails.size, 1],
                              where='post', color=color, label=label)
    coverage_ax.set(xlabel='Nominal count coverage (%)', ylabel='Observed coverage (%)', xticks=LEVELS,
                    title='A   Event count')
    magnitude_ax.axvline(.05, color='.55', linestyle='--', label='5% threshold')
    magnitude_ax.set(xlabel='M-test upper-tail probability', ylabel='Cumulative fraction',
                     xlim=(0, 1), ylim=(0, 1.02), title='B   Magnitude distribution')
    for ax in (coverage_ax, magnitude_ax):
        ax.legend(frameon=False)
    figures['main_calibration'] = fig

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout='constrained')
    for ax, (region, label) in zip(axes, REGIONS.items()):
        ranks = full.loc[full.region == region, 'count_rank']
        heights, edges = np.histogram(ranks, bins=np.linspace(0, 1, 11))
        ax.stairs(heights / len(ranks), edges, fill=True, alpha=.6)
        ax.axhline(.1, color='.4', linestyle='--')
        ax.set(title=label, xlabel='Randomized observed-count rank', ylabel='Fraction of fit-windows')
    figures['supplement_count_ranks'] = fig

    for region, windows in examples.items():
        fig, axes = plt.subplots(len(windows), 2, squeeze=False, figsize=(9, 2.6 * len(windows)),
                                 layout='constrained')
        for (count_ax, m_ax), (window, draws, row, null, statistic) in zip(axes, windows):
            count_ax.hist(draws, bins=25)
            count_ax.axvline(row['observed_count'], color='black', label='Observed')
            count_ax.set(title=f'Window {window + 1}, days {row["start"]:g}–{row["end"]:g}',
                         xlabel='Earthquake count', ylabel='Simulated catalogs')
            count_ax.legend(frameon=False)
            if len(null):
                m_ax.hist(null, bins=25)
                m_ax.axvline(statistic, color='black', label='Observed')
                m_ax.legend(frameon=False)
            else:
                m_ax.text(.5, .5, row['m_status'].capitalize(), ha='center', transform=m_ax.transAxes)
            m_ax.set(xlabel='Magnitude discrepancy D', ylabel='Simulated catalogs')
        fig.suptitle(f'{REGIONS[region]} | First, lower-middle, and last complete windows')
        figures[f'supplement_examples_{region}'] = fig

    if out is not None:
        for name, figure in figures.items():
            figure.savefig(out / f'{name}.pdf')
            plt.close(figure)
    return figures


def load_observations(config_dir, data_dir):
    from omegaconf import OmegaConf
    from src.utils.tpp_experiments import load_tpp_catalog

    observations = {}
    for region in REGIONS:
        cfg = OmegaConf.load(config_dir / f'generation_{region}_main_seed_0.yaml')
        catalog, _, _ = load_tpp_catalog(
            cfg.dataset, base_dir=data_dir / cfg.dataset, catalog_cfg=cfg.catalog_cfg,
        )
        seq = catalog.test[0]
        observations[region] = (
            seq.arrival_times.numpy(), seq.mag.numpy().reshape(-1), seq.t_nll_start, seq.t_end,
            float(catalog.metadata['mag_completeness']),
        )
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='Directory with calibration/ and magnitude_test/.')
    parser.add_argument('--configs', type=Path, required=True, help='Frozen generation config directory.')
    parser.add_argument('--data', type=Path, default=ROOT / 'data', help='Frozen catalog data root.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--block-windows', type=int, default=4)
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    args = parser.parse_args()

    frame, examples = score_archived_windows(args.archive, load_observations(args.configs, args.data))
    fits, summary = summarize(frame, args.block_windows, args.bootstrap_repeats)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / 'window_scores_corrected.csv', index=False)
    fits.to_csv(args.out / 'paper_table_by_seed.csv', index=False)
    summary.to_csv(args.out / 'paper_table.csv', index=False)
    frame.loc[frame.partial_window].to_csv(args.out / 'tail_windows.csv', index=False)
    # Wilson intervals screen Monte Carlo uncertainty at fixed discrepancy reference.
    near = frame.m_mc_low.le(.05) & frame.m_mc_high.ge(.05)
    frame.loc[near].to_csv(args.out / 'm_test_threshold_sensitivity.csv', index=False)
    render_figures(frame, summary, examples, args.out)


if __name__ == '__main__':
    main()
