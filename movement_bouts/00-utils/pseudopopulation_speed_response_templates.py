"""Fit, mirror and sample speed-dependent count templates around movement onset."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from neural_extraction import window_bin_offsets
from psth import prepare_psth_rates
from pseudopopulation_matching import CONDITIONS, ROW_NAMES
from pseudopopulation_psth import _speed_colors


def _mirror_expected_counts(expected, speed):
    """Reverse speed ranks, averaging ties while preserving the pooled expectation."""
    order = np.argsort(speed, kind="stable")
    mirrored = np.empty_like(expected)
    mirrored[order] = expected[order[::-1]]
    for members in pd.Series(speed).groupby(speed, sort=False).indices.values():
        if len(members) > 1:
            mirrored[members] = mirrored[members].mean(axis=0)
    return mirrored


def calibrate_speed_response_templates(population, *, prepared, parameters, target_column="early_speed_median",
                                       sample_bin_width_s=.025, psth_sigma_s=.035, speed_sigma=.18,
                                       sign_window_s=(-.5, 0), signal_scale=1.,
                                       activity_mode="baseline_subtracted"):
    """Calibrate full-window count templates and shared session gain trajectories."""
    dt = parameters["DT"]
    old_edges = window_bin_offsets(parameters["window_s"], dt)
    new_edges = window_bin_offsets(parameters["window_s"], sample_bin_width_s)
    if psth_sigma_s <= 0 or speed_sigma <= 0 or not np.isfinite(signal_scale) or signal_scale < 0:
        raise ValueError("Smoothing widths must be positive and signal scale must be finite and nonnegative.")
    factor = int(window_bin_offsets((0, sample_bin_width_s), dt)[1])
    n_bins = int(new_edges[1] - new_edges[0])
    if factor < 1 or n_bins * factor != old_edges[1] - old_edges[0]:
        raise ValueError("The simulation bin must divide the full extraction into complete bins.")
    window_bin_offsets((0, prepared["settings"]["bin_width_s"]), sample_bin_width_s)
    if activity_mode not in prepared["data"]:
        raise ValueError(f"Activity mode {activity_mode!r} is unavailable in the prepared run.")
    decoder_baseline = prepared["settings"]["baseline_window_s"]
    baseline_bins = None
    if decoder_baseline is not None:
        edge = window_bin_offsets(decoder_baseline, sample_bin_width_s) - new_edges[0]
        baseline_bins = slice(*edge)
    sign_bins = window_bin_offsets(sign_window_s, sample_bin_width_s) - new_edges[0]
    if sign_bins[0] < 0 or sign_bins[1] > n_bins:
        raise ValueError("The sign reference interval must lie inside the full extraction.")
    sample_parameters = dict(parameters, DT=sample_bin_width_s, n_time_bins=n_bins)
    times = (np.arange(new_edges[0], new_edges[1]) + .5) * sample_bin_width_s
    axis = prepared["neuron_axis"]
    sessions, names = pd.factorize(axis["idx"], sort=False)
    labels = prepared["labels"]
    first = labels.xs(labels.index.get_level_values("bin_start_s").min(), level="bin_start_s")
    data = population.set_index(ROW_NAMES, verify_integrity=True)["spike_counts"]
    if len(first) != len(data) or not first.index.isin(data.index).all():
        raise ValueError("The recorded spike windows must match the prepared pseudobouts.")
    groups = {}
    for condition, part in first.groupby(level="condition", sort=False):
        counts = np.stack([x.reshape(len(axis), n_bins, factor).sum(axis=2)
                           for x in data.loc[part.index]]).astype(np.int32)
        speed = part[target_column].to_numpy(dtype=float)
        percentile = (pd.Series(speed).rank().to_numpy() - .5) / len(speed)
        anchors = np.linspace(0, 1, 7)
        kernel = np.exp(-.5 * ((anchors[:, None] - percentile) / speed_sigma) ** 2)
        kernel /= kernel.sum(axis=1, keepdims=True)
        template = (kernel.astype(np.float32) @ counts.reshape(len(speed), -1).astype(np.float32))
        template = gaussian_filter1d(template.reshape(-1, len(axis), n_bins),
                                     psth_sigma_s / sample_bin_width_s, axis=2, mode="nearest")
        # Linear interpolation of the speed-smoothed knots, at the exact recorded speeds.
        index = np.minimum(np.searchsorted(anchors, percentile, side="right") - 1, len(anchors) - 2)
        fraction = ((percentile - anchors[index]) / (anchors[index + 1] - anchors[index])).astype(np.float32)
        expected = ((1 - fraction[:, None, None]) * template[index]
                    + fraction[:, None, None] * template[index + 1]).astype(np.float32)
        mirrored = _mirror_expected_counts(expected, speed)
        reference = expected[:, :, sign_bins[0]:sign_bins[1]].mean(axis=2)
        if activity_mode == "baseline_subtracted":
            reference -= expected[:, :, baseline_bins].mean(axis=2)
        association = (percentile - percentile.mean()) @ reference
        positive = np.where(association[None, :, None] >= 0, expected, mirrored)
        # Keep the pooled PSTH level when changing tuning contrast.
        if signal_scale != 1:
            peak = positive.max(axis=0)
            ratio = np.divide(positive, peak, out=np.ones_like(positive), where=peak > 0) ** signal_scale
            positive = (ratio * (positive.mean(axis=0) / ratio.mean(axis=0))).astype(np.float32)
        negative = _mirror_expected_counts(positive, speed)
        neutral = positive.mean(axis=0)
        actual_session = np.stack([counts[:, sessions == i].sum(axis=1) for i in range(len(names))], axis=1)
        expected_session = np.stack([expected[:, sessions == i].sum(axis=1) for i in range(len(names))], axis=1)
        gain_sigma = .05 / sample_bin_width_s
        prior = sample_bin_width_s / .1  # one prior spike per 100 ms of pooled session activity
        smooth_actual = gaussian_filter1d(actual_session.astype(np.float32), gain_sigma, axis=2, mode="nearest")
        smooth_expected = gaussian_filter1d(expected_session, gain_sigma, axis=2, mode="nearest")
        gain = (smooth_actual + prior) / (smooth_expected + prior)
        gain /= gain.mean(axis=0)
        expected_totals = np.empty((len(speed), len(axis)), dtype=np.float64)
        for start in range(0, len(speed), 12):
            stop = min(start + 12, len(speed))
            expected_totals[start:stop] = np.einsum("bnt,bnt->bn", expected[start:stop],
                                                   gain[start:stop, sessions], dtype=np.float64)
        # Match remaining whole-bout count variance with an independent mean-one gain.
        extra = counts.sum(axis=2).var(axis=0) - expected_totals.var(axis=0) - expected_totals.mean(axis=0)
        squared_expected = np.mean(expected_totals ** 2, axis=0)
        unit_gain_variance = np.divide(extra, squared_expected, out=np.zeros_like(extra),
                                       where=squared_expected > 0).clip(0, 1)
        groups[condition] = dict(keys=part.index, speed=speed, counts=counts, positive=positive, negative=negative,
                                 neutral=neutral, gain=gain, unit_gain_variance=unit_gain_variance,
                                 template_association=association, sessions=sessions)
    return dict(groups=groups, parameters=sample_parameters, times=times, neuron_axis=axis,
                sign_window_s=sign_window_s, activity_mode=activity_mode,
                baseline_window_s=decoder_baseline, baseline_bins=baseline_bins)


def sample_response_counts(group, signs, rng, gain_order, *, neuron_columns=slice(None)):
    """Draw count trajectories with shared session gains and independent whole-bout unit gains."""
    columns = np.arange(len(signs))[neuron_columns]
    n_bins = group["neutral"].shape[-1]
    counts = np.empty((len(group["speed"]), len(columns), n_bins), dtype=np.int32)
    variance = group["unit_gain_variance"][columns]
    noisy = variance > 0
    unit_gain = np.ones(counts.shape[:2], dtype=np.float32)
    unit_gain[:, noisy] = rng.gamma(1 / variance[noisy], variance[noisy], size=(len(counts), noisy.sum()))
    chosen_templates = [(np.flatnonzero(signs[columns] == sign), template)
                        for sign, template in [(1, "positive"), (-1, "negative")]]
    for start in range(0, len(counts), 12):
        stop = min(start + 12, len(counts))
        rates = np.broadcast_to(group["neutral"][columns], (stop - start, len(columns), n_bins)).copy()
        for chosen, template in chosen_templates:
            rates[:, chosen] = group[template][start:stop, columns[chosen]]
        rates *= group["gain"][gain_order[start:stop, None], group["sessions"][columns]]
        rates *= unit_gain[start:stop, :, None]
        counts[start:stop] = rng.poisson(rates)
    return counts


def plot_response_template_check(calibration, *, condition=0, neuron_column=None, random_state=42):
    """Show a recorded neuron and the expected and sampled PSTHs of its three archetypes."""
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata

    group = calibration["groups"][condition]
    if neuron_column is None:
        association = group["template_association"]
        positive = np.flatnonzero(association > 0)
        candidates = positive if len(positive) else np.arange(len(association))
        order = np.argsort(np.abs(association[candidates]), kind="stable")
        neuron_column = int(candidates[order[int(.75 * len(candidates))]])
    time = calibration["times"]
    dt = calibration["parameters"]["DT"]
    corrected = calibration["activity_mode"] == "baseline_subtracted"
    rate_settings = dict(dt=dt, window_s=calibration["parameters"]["window_s"], bin_width_s=dt,
                         baseline_window_s=calibration["baseline_window_s"] if corrected else None)
    n_bouts, n_neurons = group["counts"].shape[:2]
    quantile = (rankdata(group["speed"]) - .5) / n_bouts
    speed_groups = np.minimum((quantile * 3).astype(int), 2)
    colors = _speed_colors({"n_groups": 3}, "coolwarm")
    rng = np.random.default_rng(random_state)
    gains = rng.permutation(n_bouts)
    neutral = np.broadcast_to(group["neutral"][neuron_column], (n_bouts, len(time)))
    panels = [
        ("Recorded", None, group["counts"][:, neuron_column]),
        ("Positive template", group["positive"][:, neuron_column], 1),
        ("Mirrored negative", group["negative"][:, neuron_column], -1),
        ("Neutral template", neutral, 0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True, layout="constrained")
    sign_vector = np.zeros(n_neurons, dtype=int)
    for ax, (title, expectation, observed) in zip(axes.flat, panels):
        if expectation is not None:
            sign_vector[neuron_column] = observed
            observed = sample_response_counts(group, sign_vector, rng, gains, neuron_columns=[neuron_column])[:, 0]
            expected_rates, _ = prepare_psth_rates(expectation, **rate_settings)
        sampled_rates, _ = prepare_psth_rates(observed, smoothing_sigma_s=.025, **rate_settings)
        for i, (color, label) in enumerate(zip(colors, ("Slow", "Middle", "Fast"))):
            mask = speed_groups == i
            if mask.any():
                ax.plot(time, sampled_rates[mask].mean(axis=0), color=color,
                        linestyle="--" if expectation is not None else "-",
                        linewidth=1.25, label=f"{label} (n={mask.sum()})")
                if expectation is not None:
                    ax.plot(time, expected_rates[mask].mean(axis=0), color=color, linewidth=1.8)
        ax.axvline(0, color=".7", linewidth=1, zorder=0)
        if corrected:
            ax.axhline(0, color=".8", linewidth=1, zorder=0)
        ax.set_title(title)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("Time from movement onset (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Baseline-corrected rate (Hz)" if corrected else "Firing rate (Hz)")
    fig.suptitle(f"{CONDITIONS[condition].title()} · {calibration['neuron_axis'].iloc[neuron_column]['neuron_id']}")
    return fig


def check_response_template_counts(calibration, *, random_state=42):
    """Compare recorded and generated full-window activity and check the mirror identity."""
    records = []
    for condition, group in calibration["groups"].items():
        rng = np.random.default_rng(np.random.SeedSequence([random_state, int(condition)]))
        signs = np.resize([1, 0, -1], group["counts"].shape[1])
        rng.shuffle(signs)
        sampled = sample_response_counts(group, signs, rng, rng.permutation(len(group["speed"])))
        up, down, neutral = group["positive"], group["negative"], group["neutral"]
        pooled = np.stack([up.mean(axis=0), down.mean(axis=0), neutral])
        if calibration["activity_mode"] == "baseline_subtracted":
            pooled -= pooled[..., calibration["baseline_bins"]].mean(axis=-1, keepdims=True)
        deviation = np.ptp(pooled, axis=0).max()
        if not np.allclose(pooled[0], pooled[1], rtol=2e-6, atol=4e-6):
            raise ValueError("Mirrored templates changed the pooled PSTH.")
        for name, counts in [("Recorded", group["counts"]), ("Simulated", sampled)]:
            total = counts.sum(axis=2)
            mean = total.mean(axis=0)
            firing = mean > 0
            fano = total[:, firing].var(axis=0, ddof=1) / mean[firing]
            dt = calibration["parameters"]["DT"]
            baseline = calibration["baseline_bins"]
            count_mean = counts.mean()
            corrected_mean = (count_mean - counts[..., baseline].mean()) / dt if baseline is not None else np.nan
            records.append(dict(condition=CONDITIONS[condition].title(), activity=name,
                                mean_baseline_corrected_hz=corrected_mean, mean_count_rate_hz=count_mean / dt,
                                zero_bin_fraction=(counts == 0).mean(),
                                median_bout_count_fano=np.median(fano) if len(fano) else np.nan,
                                max_pooled_template_gap_hz=float(deviation) / dt))
    return pd.DataFrame(records).set_index(["condition", "activity"])
