"""Process-isolated sampling at independent, fixed forecast origins."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from functools import lru_cache
from itertools import zip_longest
from multiprocessing import get_context

import numpy as np
import torch

from src.models.tpp.etas import ETAS
from src.train.config_setup import load_and_prepare_model
from src.utils.catalog_tests import (
    compute_magnitude_distribution,
    magnitude_test_from_counts,
    run_number_test_result,
)
from src.utils.tpp_experiments import load_tpp_catalog, sample_tpp_forecasts
from src.utils.utils import set_seed


def history_before(sequence, origin):
    # get_subsequence includes its right endpoint. Step back by one
    # representable timestamp in the same dtype as the catalog.
    boundary = sequence.arrival_times.new_tensor(origin)
    cutoff = boundary.item()
    if cutoff >= origin:
        cutoff = torch.nextafter(boundary, boundary.new_tensor(-torch.inf)).item()
    past = sequence.get_subsequence(sequence.t_start, cutoff, reset_t_nll_to_end=True)
    last_time = past.arrival_times[-1].item() if len(past) else past.t_start
    past.inter_times[-1] = origin - last_time
    past.t_end = origin
    past.t_nll_start = past.t_start
    return past


def _initialize_worker(device):
    torch.set_num_threads(1)
    if torch.device(device).type == 'cuda':
        torch.cuda.set_device(device)


@lru_cache(maxsize=2)
def _load_worker_inputs(checkpoint, dataset, data_dir, device, max_magnitude):
    model, args = load_and_prepare_model(checkpoint, torch.device(device), compile=False)
    if args.dataset != dataset:
        raise ValueError(f'Checkpoint dataset {args.dataset!r} does not match {dataset!r}.')
    if hasattr(model, 'M_m'):
        model.M_m = torch.as_tensor(max_magnitude, device=device, dtype=model.M_m.dtype)
    catalog_cfg = dict((getattr(args, 'catalog_cfg_by_dataset', None) or {}).get(dataset, {}))
    catalog_cfg.update(getattr(args, 'catalog_cfg', None) or {})
    catalog, _, _ = load_tpp_catalog(
        dataset, base_dir=data_dir / dataset, catalog_cfg=catalog_cfg,
    )
    mc = catalog.metadata['mag_completeness']
    if float(getattr(args, 'mag_completeness', mc)) != float(mc):
        raise ValueError(f'{checkpoint}: magnitude threshold mismatch')
    return model, catalog.test[0], mc


def _sample_window(
    checkpoint, dataset, data_dir, device, start, end, seed, *,
    num_samples, samples_per_batch, max_sample_len, max_magnitude, retain_example,
):
    model, test, min_mw = _load_worker_inputs(checkpoint, dataset, data_dir, device, max_magnitude)
    if start < test.t_nll_start or end > test.t_end + 1e-6:
        raise ValueError(f'{checkpoint}: forecast outside the test split')
    arrivals = test.arrival_times.numpy()
    left, right = np.searchsorted(arrivals, [start, end], side='left')
    observed = test.mag.numpy().reshape(-1)[left:right]
    past = history_before(test, start)
    if not isinstance(model, ETAS):
        if next(model.parameters()).dtype == torch.float32:
            past.float()
        past.to(device)
    if len(past) != left:
        raise ValueError(f'History for {dataset} at day {start:g} crosses the forecast origin.')

    set_seed(seed)
    with torch.inference_mode():
        if isinstance(model, ETAS):
            # ETAS resets its NumPy stream on every call. Draw the window once
            # and parallelize across origins instead of nesting joblib workers.
            forecasts = model.sample(
                batch_size=num_samples, duration=end - start, past_seq=past,
                random_state=seed, max_length=max_sample_len, n_jobs=1, return_sequences=True,
            )
        else:
            forecasts = sample_tpp_forecasts(
                model, past, duration=end - start, num_samples=num_samples,
                samples_per_batch=samples_per_batch, sample_max_length=max_sample_len,
            )
    if len(forecasts) != num_samples:
        raise RuntimeError(f'{dataset} day {start:g}: got {len(forecasts)} simulated catalogs.')

    counts = np.fromiter((len(fc) for fc in forecasts), dtype=np.int64)
    rank_rng = np.random.default_rng(seed)
    rank = (np.count_nonzero(counts < len(observed)) +
            rank_rng.random() * (np.count_nonzero(counts == len(observed)) + 1)) / (len(counts) + 1)
    n_test = run_number_test_result(counts, len(observed), min_mw=min_mw, plot=False)

    def magnitude_counts(mags):
        return compute_magnitude_distribution(
            mags.astype(np.float32), min_mw=min_mw, max_mw=max_magnitude, dmw=.1,
        )[1]

    m_delta_1 = m_delta_2 = np.nan
    null, statistic = np.array([]), None
    if observed.size:
        simulated_mags = [fc.mag.detach().cpu().numpy().reshape(-1) for fc in forecasts]
        m_test = magnitude_test_from_counts(
            simulated_mags, observed, get_counts=magnitude_counts,
            return_quantiles=True, verbose=False, debug=False,
        )
        m_delta_1, m_delta_2 = m_test['delta_1'], m_test['delta_2']
        null = np.asarray(m_test['test_distribution'])
        statistic = m_test['obs_d_statistic']
    row = dict(
        sampling_seed=seed, observed_count=len(observed), mean_count=counts.mean(), count_rank=rank,
        n_test_delta_1=n_test.quantile[0], n_test_delta_2=n_test.quantile[1],
        m_test_delta_1=m_delta_1, m_test_delta_2=m_delta_2,
        m_status='valid' if null.size else ('empty observation' if not observed.size else 'empty simulation'),
        m_reject=float(m_delta_1 < .05) if null.size else np.nan,
    )
    return row, counts, (null, statistic) if retain_example else None


def sample_windows_parallel(
    runs, devices, data_dir, *, seed, num_samples, samples_per_batch, max_sample_len, max_magnitude,
    group_by_run=False,
):
    """Dispatch independent windows across spawned workers and restore calendar order."""
    if not devices:
        raise ValueError('At least one sampling worker device is required.')
    if num_samples <= 0:
        raise ValueError('At least one simulated catalog per window is required.')

    tasks_by_catalog = []
    for catalog_index, (label, (dataset, checkpoint, windows)) in enumerate(runs.items()):
        example_indices = {0, (len(windows) - 1) // 2, len(windows) - 1}
        tasks_by_catalog.append([
            (label, index, dataset, checkpoint, window,
             int(window.sampling_seed) if hasattr(window, 'sampling_seed') else
             int(np.random.SeedSequence([seed, catalog_index, index]).generate_state(1)[0]),
             index in example_indices)
            for index, window in enumerate(windows.itertuples(index=False))
        ])

    samples = {label: {} for label in runs}
    context = get_context('spawn')
    with ExitStack() as stack:
        pools = [
            stack.enter_context(ProcessPoolExecutor(
                max_workers=1, mp_context=context, initializer=_initialize_worker,
                initargs=(device,),
            ))
            for device in devices
        ]
        tasks = (task for batch in zip_longest(*tasks_by_catalog) for task in batch if task is not None)
        if group_by_run:
            # Keep consecutive origins on the same checkpoints for the worker cache.
            tasks = (task for group in tasks_by_catalog for task in group)
        futures = {}

        def submit_next(worker):
            task = next(tasks, None)
            if task is None:
                return
            label, index, dataset, checkpoint, window, window_seed, retain_example = task
            future = pools[worker].submit(
                _sample_window, checkpoint, dataset, data_dir, devices[worker],
                window.start_day, window.end_day, window_seed,
                num_samples=num_samples, samples_per_batch=samples_per_batch,
                max_sample_len=max_sample_len, max_magnitude=max_magnitude,
                retain_example=retain_example,
            )
            futures[future] = (worker, label, index, window.start.date())

        try:
            for worker in range(len(pools)):
                submit_next(worker)
            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    worker, label, index, date = futures.pop(future)
                    try:
                        samples[label][index] = future.result()
                    except Exception as error:
                        raise RuntimeError(f'Sampling failed for {label} window {index + 1} ({date}).') from error
                    print(f'{label} window {index + 1} ({date}) | {devices[worker]} | '
                          f'{len(samples[label])}/{len(runs[label][2])} complete', flush=True)
                    submit_next(worker)
        finally:
            for future in futures:
                future.cancel()

    return {label: [by_index[index] for index in range(len(by_index))]
            for label, by_index in samples.items()}
