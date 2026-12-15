"""Explore how true speed-response signs map to rank-restricted ridge decoding."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pseudopopulation_latent import prepare_population_windows
from pseudopopulation_matching import CONDITIONS, ROW_NAMES
from pseudopopulation_ridge import _validate_inputs
from pseudopopulation_ridge_exploration import MODEL_KEY, MODE_NAMES
from pseudopopulation_ridge_statistics import _ridge_cv_fit
from pseudopopulation_speed_response_templates import sample_response_counts


READOUTS = ("full", "top_rank", "bottom_rank", "known_negative")


def _covering_splits(assignments, keys, speed, inner_folds):
    """Choose saved splits greedily for complete held-out coverage, breaking ties by repeat."""
    splits = {}
    for repeat, rows in assignments.groupby("repeat", sort=True):
        mapped = rows.set_index(ROW_NAMES, verify_integrity=True).reindex(keys)
        if (not mapped.partition.isin(["train", "test"]).all()
                or not np.allclose(mapped.speed_true, speed, rtol=0, atol=1e-12)):
            raise ValueError("Saved splits must cover the original pseudobouts and their speeds.")
        train = np.flatnonzero(mapped.partition.eq("train"))
        test = np.flatnonzero(mapped.partition.eq("test"))
        valid = mapped.inner_validation_fold.to_numpy()[train]
        if not len(test) or not np.array_equal(np.unique(valid), np.arange(inner_folds)):
            raise ValueError("Saved splits need a test set and every inner fold.")
        inner = [(np.flatnonzero(valid != fold), np.flatnonzero(valid == fold)) for fold in range(inner_folds)]
        splits[int(repeat)] = (train, test, inner)
    remaining = set(range(len(keys)))
    chosen = {}
    while remaining and splits:
        repeat = max(splits, key=lambda repeat: len(remaining.intersection(splits[repeat][1])))
        chosen[repeat] = splits.pop(repeat)
        remaining.difference_update(chosen[repeat][1])
    if remaining:
        raise ValueError("The saved test splits do not cover every pseudobout.")
    return chosen


def _responder_counts(mixtures, n_neurons):
    counts = {}
    for name, fractions in mixtures.items():
        parts = np.asarray(fractions, dtype=float)
        if (parts.shape != (3,) or not np.isfinite(parts).all() or (parts < 0).any()
                or not np.isclose(parts.sum(), 1, atol=1e-10, rtol=0)):
            raise ValueError("Mixtures need fractions (positive, neutral, negative) summing to one.")
        expected = n_neurons * parts
        rounded = np.floor(expected).astype(int)
        rounded[np.argsort(rounded - expected, kind="stable")[:n_neurons - rounded.sum()]] += 1
        counts[name] = rounded
    return counts


def _fit_fixed_penalties(x_train, x_test, speed, alphas):
    """Train the time-bin fits together with the same scaling and ridge objective."""
    mean = x_train.mean(axis=1, keepdims=True)
    variance = x_train.var(axis=1, keepdims=True)
    eps = np.finfo(x_train.dtype).eps
    n_train = x_train.shape[1]
    # Match StandardScaler's guard for features indistinguishable from constants.
    constant = variance <= n_train * eps * variance + (n_train * eps * mean) ** 2
    scale = np.sqrt(np.where(constant, 1, variance))
    z_train, z_test = (x_train - mean) / scale, (x_test - mean) / scale
    offset = z_train.mean(axis=1, keepdims=True)
    centered = z_train - offset
    mean_speed = speed.mean()
    centered_speed = speed - mean_speed
    transpose = centered.swapaxes(1, 2)
    dual = n_train < centered.shape[2]
    if dual:
        gram = centered @ transpose
        rhs = np.broadcast_to(centered_speed[None, :, None], (len(centered), n_train, 1))
    else:
        gram = transpose @ centered
        rhs = transpose @ centered_speed[:, None]
    diag = np.arange(gram.shape[1])
    gram[:, diag, diag] += np.asarray(alphas)[:, None]
    solution = np.linalg.solve(gram, rhs)
    weights = (transpose @ solution if dual else solution).squeeze(axis=2)
    intercepts = mean_speed - np.einsum("tn,tn->t", offset[:, 0], weights)
    return z_train, z_test, weights, intercepts


def _evaluate_rank_readouts(x, speed, splits, alphas, rank_size, true_negative=None, saved_alphas=None):
    """Evaluate matched fixed-weight ablations and a truth-guided negative aggregate."""
    errors = np.zeros((*x.shape[:2], len(READOUTS)))
    n_test = np.zeros(len(speed), dtype=int)
    recovery = np.zeros(len(x))
    has_oracle = true_negative is not None and true_negative.any()
    if not has_oracle:
        errors[:, :, -1] = np.nan
    for repeat, (train, test, inner) in splits.items():
        n_test[test] += 1
        y_train, y_test = speed[train], speed[test]
        mean_y = y_train.mean()
        if saved_alphas is None:
            response = []
            for data in x:
                x_train, x_test = data[train], data[test]
                scaler, model, _ = _ridge_cv_fit(x_train, y_train, inner, alphas)
                response.append((scaler.transform(x_train), scaler.transform(x_test), model.coef_, model.intercept_))
        else:
            response = zip(*_fit_fixed_penalties(x[:, train], x[:, test], y_train, saved_alphas[repeat]))
        for i, (z_train, z_test, w, intercept) in enumerate(response):
            order = np.argsort(-w, kind="stable")
            top, bottom = order[:rank_size], order[-rank_size:]
            pred = [intercept + z_test @ w, intercept + z_test[:, top] @ w[top],
                    intercept + z_test[:, bottom] @ w[bottom]]
            if has_oracle:
                aggregate_train = z_train[:, true_negative].mean(axis=1)
                aggregate_test = z_test[:, true_negative].mean(axis=1)
                center = aggregate_train.mean()
                centered = aggregate_train - center
                sum_sq = centered @ centered
                slope = centered @ (y_train - mean_y) / sum_sq if sum_sq > 0 else 0
                pred.append(mean_y + (aggregate_test - center) * slope)
                recovery[i] += true_negative[bottom].mean()
            errors[i, test, :len(pred)] += (np.stack(pred, axis=1) - y_test[:, None]) ** 2
    r2 = 1 - (errors / n_test[None, :, None]).mean(axis=1) / speed.var()
    curves = pd.DataFrame(r2, columns=[f"{readout}_r2" for readout in READOUTS])
    curves["negative_fraction_in_bottom"] = recovery / len(splits) if true_negative is not None else np.nan
    return curves


def simulate_speed_ridge_mixtures(prepared, saved_run, mixtures, *, calibration, activity_mode="baseline_subtracted",
                                 rank_size=200, n_realizations=3, random_state=42, retune_alpha=True,
                                 progress=None):
    """Sample full count trajectories and compare rank readouts on common splits."""
    settings = saved_run["settings"]
    if (not settings["standardize_neurons"] or not prepared["neuron_axis"].equals(saved_run["neuron_axis"])
            or not prepared["neuron_axis"].equals(calibration["neuron_axis"])
            or prepared["settings"] != saved_run["preparation_settings"]):
        raise ValueError("Prepared activity must match the saved standardized ridge run.")
    if (not mixtures or "Observed" in mixtures or activity_mode not in prepared["data"]
            or isinstance(rank_size, (bool, np.bool_)) or not isinstance(rank_size, (int, np.integer))
            or not 1 <= rank_size <= len(prepared["neuron_axis"]) // 2
            or isinstance(n_realizations, (bool, np.bool_)) or not isinstance(n_realizations, (int, np.integer))
            or n_realizations < 1):
        raise ValueError("Use named mixtures, an available activity mode, disjoint rank groups and valid settings.")
    target = settings["target_column"]
    selected, keys, bins = _validate_inputs(prepared, settings["analysis_window_s"], target)
    scores = saved_run["scores"].query("fit_kind == 'real' and partition == 'test'").set_index(MODEL_KEY)
    condition_ids = keys.get_level_values("condition")
    data = prepared["data"][activity_mode]
    n_neurons = data.shape[1]
    counts = _responder_counts(mixtures, n_neurons)
    mix_table = pd.DataFrame.from_dict(counts, orient="index", columns=["positive", "neutral", "negative"])
    mix_table.index.name = "mixture"
    curves, repeat_ids = [], {}
    with threadpool_limits(limits=1):
        for condition in condition_ids.unique():
            condition_keys = keys[condition_ids == condition]
            speed = selected.xs(bins[0], level="bin_start_s").loc[condition_keys, target].to_numpy(dtype=float)
            if len(speed) < 3 or speed.std() == 0:
                raise ValueError("Calibration needs at least three pseudobouts with speed variation.")
            templates = calibration["groups"][condition]
            if not templates["keys"].equals(condition_keys) or not np.array_equal(templates["speed"], speed):
                raise ValueError("Response templates must use the original pseudobout order and speeds.")
            split_data = saved_run["splits"].loc[lambda table: table.condition.eq(condition)]
            splits = _covering_splits(split_data, condition_keys, speed, settings["inner_folds"])
            repeat_ids[condition] = list(splits)
            x = np.stack([data.xs(start, level="bin_start_s").loc[condition_keys].to_numpy(dtype=float)
                          for start in bins])
            bin_ends = selected.loc[condition].reset_index().groupby("bin_start_s").bin_end_s.first().loc[bins]
            common = dict(condition=condition, bin_start_s=bins, bin_end_s=bin_ends.to_numpy())
            observed_alphas = {repeat: [scores.loc[condition, activity_mode, start, repeat].alpha for start in bins]
                               for repeat in splits}
            observed = _evaluate_rank_readouts(x, speed, splits, settings["alphas"], rank_size,
                                               saved_alphas=observed_alphas)
            curves.append(observed.assign(**common, mixture="Observed", realization=-1))
            for realization in range(n_realizations):
                units_rng = np.random.default_rng(np.random.SeedSequence([random_state, realization, 0]))
                gain_rng = np.random.default_rng(np.random.SeedSequence([random_state, realization, 1, int(condition)]))
                order = units_rng.permutation(n_neurons)
                gain_order = gain_rng.permutation(len(speed))
                for mixture, (_, neutral, negative) in counts.items():
                    signs = np.zeros(n_neurons)
                    signs[order[neutral:neutral + negative]] = -1
                    signs[order[neutral + negative:]] = 1
                    draw_seed = np.random.SeedSequence([random_state, realization, 2, int(condition)])
                    rng = np.random.default_rng(draw_seed)
                    sampled = sample_response_counts(templates, signs, rng, gain_order)
                    bouts = condition_keys.to_frame(index=False).assign(spike_counts=list(sampled))
                    synthetic = prepare_population_windows(
                        bouts, parameters=calibration["parameters"], neuron_axis=prepared["neuron_axis"],
                        bin_width_s=prepared["settings"]["bin_width_s"],
                        baseline_window_s=prepared["settings"]["baseline_window_s"],
                    )["data"][activity_mode]
                    simulated = np.stack([synthetic.xs(start, level="bin_start_s").to_numpy(dtype=float)
                                          for start in bins])
                    scored = _evaluate_rank_readouts(simulated, speed, splits, settings["alphas"], rank_size,
                                                     true_negative=signs < 0,
                                                     saved_alphas=None if retune_alpha else observed_alphas)
                    curves.append(scored.assign(**common, mixture=mixture, realization=realization))
                    if progress is not None:
                        progress()
    return dict(curves=pd.concat(curves, ignore_index=True), mixture_counts=mix_table, split_ids=repeat_ids,
                rank_size=rank_size, activity_mode=activity_mode)


def plot_ridge_mixture_simulation(result, *, condition):
    """Compare observed and simulated time courses on a common pooled-R² scale."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, StrMethodFormatter

    curves = result["curves"].loc[lambda table: table.condition.eq(condition)]
    scenarios = curves.mixture.unique()
    n_cols = min(len(scenarios), 3)
    n_rows = (len(scenarios) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.3 * n_cols, 3.2 * n_rows),
                             squeeze=False, sharey=True, sharex=True, layout="constrained")
    size = result["rank_size"]
    styles = [
        ("full", "Full ridge", {0: "red", 1: "black"}[condition], "-"),
        ("top_rank", f"Highest {size}", "#157c67", "-"),
        ("bottom_rank", f"Lowest {size}", "#7056a2", "-"),
        ("known_negative", "Known-negative aggregate", "#99672c", "--"),
    ]
    for ax, name in zip(axes.flat, scenarios):
        part = curves.loc[curves.mixture.eq(name)]
        center = part.groupby("bin_start_s").bin_end_s.first()
        time = (center.index.to_numpy() + center.to_numpy()) / 2
        for readout, label, color, line in styles:
            values = part.groupby("bin_start_s")[f"{readout}_r2"]
            ax.plot(time, values.mean(), color=color, linestyle=line, label=label)
            if part.realization.nunique() > 1:
                ax.fill_between(time, values.quantile(.16), values.quantile(.84), color=color, alpha=.12, linewidth=0)
        ax.axhline(0, color=".7", linewidth=1, zorder=0)
        ax.axvline(0, color=".7", linewidth=1, zorder=0)
        ax.set_title(name)
    for ax in list(axes.flat)[len(scenarios):]:
        ax.set_visible(False)
    if curves[[f"{name}_r2" for name in READOUTS]].min().min() < -1.5:
        # Leave room for near-zero differences while showing large held-out errors.
        axes.flat[0].set_yscale("symlog", linthresh=.5, linscale=1.5)
        axes.flat[0].yaxis.set_major_locator(FixedLocator([-100, -30, -10, -3, -1, -.5, 0, .5, 1]))
        axes.flat[0].yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    for ax in axes[-1]:
        if ax.get_visible():
            ax.set_xlabel("Time from movement onset (s)")
    fig.suptitle(f"{CONDITIONS[condition].title()} · {MODE_NAMES[result['activity_mode']]}")
    fig.supylabel("Pooled held-out R²")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    return fig
