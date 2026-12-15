"""Compare ridge readouts on saved splits and inspect unit responses."""

from html import escape

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from psth import prepare_psth_rates
from pseudopopulation_matching import CONDITIONS, ROW_NAMES
from pseudopopulation_psth import _speed_colors
from pseudopopulation_ridge import _validate_inputs


MODEL_KEY = ["condition", "mode", "bin_start_s", "repeat"]
PREDICTION_MODELS = ("full", "equal_weight", "positive_only", "negative_only", "top_rank", "bottom_rank")
MODE_NAMES = {"raw": "Raw", "baseline_subtracted": "Baseline-subtracted"}


def _equal_weight_alpha(x, y, folds, alphas, direction):
    """Train and validate one slope per alpha along the all-ones direction."""
    errors = np.zeros(len(alphas))
    for fit, validation in folds:
        scaler = StandardScaler().fit(x[fit])
        train = scaler.transform(x[fit]) @ direction
        valid = scaler.transform(x[validation]) @ direction
        center = train.mean()
        train -= center
        mean_y = y[fit].mean()
        # Closed-form scalar ridge with an unpenalized intercept.
        slopes = (train @ (y[fit] - mean_y)) / (train @ train + alphas)
        predicted = mean_y + (valid - center)[:, None] * slopes
        errors += np.abs(predicted - y[validation, None]).mean(axis=0)
    return float(alphas[np.argmin(errors)])


def _pooled_held_out_r2(predictions, n_bouts_by_condition):
    """Average squared errors within pseudobout before computing pooled R²."""
    models = [model for model in PREDICTION_MODELS if model in predictions]
    cell_key = MODEL_KEY[:-1] + ["bin_end_s"]
    bout_key = cell_key + ROW_NAMES[1:] + ["speed_true"]
    loss = predictions[models].sub(predictions["speed_true"], axis=0).pow(2)
    bout_errors = pd.concat([predictions[bout_key], loss], axis=1).groupby(bout_key, sort=False).mean()
    pooled = []
    for cell, errors in bout_errors.groupby(level=cell_key, sort=False):
        y = errors.index.get_level_values("speed_true").to_numpy()
        variance = y.var()
        scores = 1 - errors.mean() / variance if variance > 0 else pd.Series(np.nan, index=models)
        pooled.append(dict(zip(cell_key, cell), **{f"{model}_r2": value for model, value in scores.items()},
                           n_bouts_scored=len(y), n_bouts_total=int(n_bouts_by_condition.loc[cell[0]])))
    return pd.DataFrame(pooled).set_index(MODEL_KEY[:-1]).sort_index()


def compare_equal_weight_ridge(prepared, saved_run, *, rank_group_size=None, progress=None):
    """Fit the control and evaluate restricted versions of the recovered full model."""
    settings = saved_run["settings"]
    if (not settings["standardize_neurons"] or not prepared["neuron_axis"].equals(saved_run["neuron_axis"])
            or prepared["settings"] != saved_run["preparation_settings"]):
        raise ValueError("Prepared activity must match the saved standardized ridge run.")
    target = settings["target_column"]
    selected, keys, bins = _validate_inputs(prepared, settings["analysis_window_s"], target)
    alphas = np.asarray(settings["alphas"], dtype=float)
    splits = saved_run["splits"]
    full_scores = saved_run["scores"].query("fit_kind == 'real' and partition == 'test'")
    full_scores = full_scores.set_index(MODEL_KEY, verify_integrity=True)
    neuron_axis = prepared["neuron_axis"]
    if rank_group_size is not None and (
        isinstance(rank_group_size, (bool, np.bool_))
        or not isinstance(rank_group_size, (int, np.integer))
        or not 1 <= rank_group_size <= len(neuron_axis) // 2
    ):
        raise ValueError("Rank group size must be a positive integer allowing two disjoint groups.")
    direction = np.full(len(neuron_axis), 1 / np.sqrt(len(neuron_axis)))
    repeats = range(settings["n_repeats"])
    conditions = keys.get_level_values("condition").unique()
    expected_cells = pd.MultiIndex.from_product(
        [conditions, prepared["data"], bins, repeats], names=MODEL_KEY)
    if len(full_scores) != len(expected_cells) or not expected_cells.isin(full_scores.index).all():
        raise ValueError("Saved real scores must cover every condition, mode, bin and split.")
    first = selected.xs(bins[0], level="bin_start_s")
    weights, scores, predicted = [], [], []
    with threadpool_limits(limits=1):
        for condition in conditions:
            condition_keys = keys[keys.get_level_values("condition") == condition]
            activity = {(mode, start): data.xs(start, level="bin_start_s").loc[condition_keys].to_numpy(dtype=float)
                        for mode, data in prepared["data"].items() for start in bins}
            for repeat in repeats:
                # Preserve the row order used in the original sklearn fits.
                assignment = splits.loc[splits.condition.eq(condition) & splits.repeat.eq(repeat)]
                assignment = assignment.set_index(ROW_NAMES, verify_integrity=True)
                if len(assignment) != len(condition_keys) or not condition_keys.isin(assignment.index).all():
                    raise ValueError("Saved split assignments must cover the original pseudobouts.")
                positions = condition_keys.get_indexer(assignment.index)
                y = first.loc[assignment.index, target].to_numpy(dtype=float)
                if not np.allclose(y, assignment.speed_true, atol=1e-12, rtol=0):
                    raise ValueError("Saved split targets disagree with prepared speeds.")
                train = assignment.partition.eq("train").to_numpy()
                test = assignment.partition.eq("test").to_numpy()
                validation_ids = assignment.loc[train, "inner_validation_fold"].to_numpy()
                if (not np.all(train | test) or not (train.any() and test.any())
                        or not np.array_equal(np.unique(validation_ids), np.arange(settings["inner_folds"]))):
                    raise ValueError("Saved train/test partitions or inner folds are incomplete.")
                folds = [(validation_ids != fold, validation_ids == fold)
                         for fold in range(settings["inner_folds"])]
                test_bouts = assignment.index[test].to_frame(index=False)
                for (mode, start), data in activity.items():
                    cell = (condition, mode, start, repeat)
                    original = full_scores.loc[cell]
                    x = data[positions]
                    x_train, x_test = x[train], x[test]
                    y_train, y_test = y[train], y[test]
                    scaler = StandardScaler().fit(x_train)
                    z_train, z_test = scaler.transform(x_train), scaler.transform(x_test)
                    full = Ridge(alpha=original.alpha, solver="cholesky").fit(z_train, y_train)
                    full_pred = full.predict(z_test)
                    actual = [r2_score(y_test, full_pred), mean_absolute_error(y_test, full_pred)]
                    if not np.allclose(actual, [original.r2, original.mae], rtol=1e-8, atol=1e-10):
                        raise ValueError(f"Recovered full model disagrees with saved held-out scores at {cell}.")
                    alpha = _equal_weight_alpha(x_train, y_train, folds, alphas, direction)
                    summed_train = (z_train @ direction).reshape(-1, 1)
                    summed_test = (z_test @ direction).reshape(-1, 1)
                    control = Ridge(alpha=alpha, solver="cholesky").fit(summed_train, y_train)
                    control_pred = control.predict(summed_test)
                    coef = full.coef_
                    restricted = dict(
                        positive_only=full.intercept_ + z_test @ np.maximum(coef, 0),
                        negative_only=full.intercept_ + z_test @ np.minimum(coef, 0),
                    )
                    if rank_group_size is not None:
                        order = np.argsort(-coef, kind="stable")
                        top, bottom = order[:rank_group_size], order[-rank_group_size:]
                        restricted["top_rank"] = full.intercept_ + z_test[:, top] @ coef[top]
                        restricted["bottom_rank"] = full.intercept_ + z_test[:, bottom] @ coef[bottom]
                    control_r2 = r2_score(y_test, control_pred)
                    weights.append(coef)
                    bin_end = float(original.bin_end_s)
                    scores.append(dict(zip(MODEL_KEY, cell), bin_end_s=bin_end,
                                       full_r2=float(original.r2), equal_weight_r2=control_r2,
                                       r2_difference=float(original.r2) - control_r2,
                                       full_alpha=float(original.alpha), equal_weight_alpha=alpha,
                                       n_positive=int((coef > 0).sum()), n_negative=int((coef < 0).sum()),
                                       **{f"{name}_r2": r2_score(y_test, pred) for name, pred in restricted.items()}))
                    predicted.append(test_bouts.assign(
                        mode=mode, bin_start_s=start, bin_end_s=bin_end, repeat=repeat, speed_true=y_test,
                        full=full_pred, equal_weight=control_pred, **restricted))
                if progress is not None:
                    progress()
    scores = pd.DataFrame(scores).set_index(MODEL_KEY)
    coefficients = pd.DataFrame(np.stack(weights), index=scores.index, columns=neuron_axis.index)
    held_out = pd.concat(predicted, ignore_index=True)
    n_bouts = keys.get_level_values("condition").value_counts()
    return dict(scores=scores, weights=coefficients, neuron_axis=neuron_axis.copy(), rank_group_size=rank_group_size,
                held_out_predictions=held_out, pooled_r2=_pooled_held_out_r2(held_out, n_bouts))


def plot_equal_weight_comparison(comparison):
    """Held-out R² and paired differences, with descriptive split ranges."""
    import matplotlib.pyplot as plt

    scores = comparison["scores"].reset_index()
    modes = scores["mode"].unique()
    conditions = scores["condition"].unique()
    fig, axes = plt.subplots(2 * len(modes), len(conditions), figsize=(6 * len(conditions), 4.7 * len(modes)),
                             squeeze=False, sharex=True, sharey="row", layout="constrained")
    for row, mode in enumerate(modes):
        for col, condition in enumerate(conditions):
            part = scores.loc[scores["mode"].eq(mode) & scores.condition.eq(condition)]
            center = part.groupby("bin_start_s")["bin_end_s"].first()
            time = (center.index.to_numpy() + center.to_numpy()) / 2
            color = {0: "red", 1: "black"}[condition]
            score_ax, gap_ax = axes[2 * row:2 * row + 2, col]
            for ax, metric, hue, label in [
                (score_ax, "full_r2", color, "Full ridge"),
                (score_ax, "equal_weight_r2", ".45", "Equal weights"),
                (gap_ax, "r2_difference", color, "Full − equal"),
            ]:
                across_splits = part.groupby("bin_start_s")[metric]
                ax.plot(time, across_splits.mean(), color=hue, label=label)
                ax.fill_between(time, across_splits.quantile(.16), across_splits.quantile(.84),
                                color=hue, alpha=.12, linewidth=0)
            for ax in (score_ax, gap_ax):
                ax.axhline(0, color=".75", linewidth=1, zorder=0)
                ax.axvline(0, color=".75", linewidth=1, zorder=0)
            score_ax.set(title=f"{CONDITIONS[condition].title()} · {MODE_NAMES[mode]}", ylabel="Held-out R²")
            score_ax.legend(loc="best")
            gap_ax.set(ylabel="Paired ΔR²\nFull − equal")
    for ax in axes[-1]:
        ax.set_xlabel("Time from movement onset (s)")
    return fig


def plot_ridge_weight_sign_comparison(comparison):
    """Pooled held-out R² for full, positive-only and negative-only weights."""
    return _plot_pooled_ridge_readouts(comparison, [
        ("positive_only", "Positive weights only", "#157c67"),
        ("negative_only", "Negative weights only", "#7056a2"),
    ])


def plot_ridge_weight_rank_comparison(comparison):
    """Pooled held-out R² for the highest and lowest equally sized weight groups."""
    size = comparison.get("rank_group_size")
    if size is None:
        raise ValueError("Run the comparison with a rank group size before plotting rank-restricted curves.")
    return _plot_pooled_ridge_readouts(comparison, [
        ("top_rank", f"Highest {size} weights", "#157c67"),
        ("bottom_rank", f"Lowest {size} weights", "#7056a2"),
    ])


def _plot_pooled_ridge_readouts(comparison, restricted_readouts):
    import matplotlib.pyplot as plt

    scores = comparison["pooled_r2"].reset_index()
    modes = scores["mode"].unique()
    conditions = scores["condition"].unique()
    fig, axes = plt.subplots(len(modes), len(conditions), figsize=(5.4 * len(conditions), 3.2 * len(modes)),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    for row, mode in enumerate(modes):
        for col, condition in enumerate(conditions):
            ax = axes[row, col]
            part = scores.loc[scores["mode"].eq(mode) & scores.condition.eq(condition)]
            center = (part.bin_start_s + part.bin_end_s) / 2
            for model, label, color in [
                ("full", "Full ridge", {0: "red", 1: "black"}[condition]),
                *restricted_readouts,
            ]:
                ax.plot(center, part[f"{model}_r2"], color=color, label=label)
            ax.axhline(0, color=".75", linewidth=1, zorder=0)
            ax.axvline(0, color=".75", linewidth=1, zorder=0)
            ax.set_title(f"{CONDITIONS[condition].title()} · {MODE_NAMES[mode]}")
            if col == 0:
                ax.set_ylabel("Pooled held-out R²")
    axes[0, 0].legend(loc="best")
    for ax in axes[-1]:
        ax.set_xlabel("Time from movement onset (s)")
    return fig


def prepare_ridge_unit_psths(population, grouping, *, parameters, neuron_axis,
                            baseline_window_s, smoothing_sigma_s=.01):
    """Cache per-neuron traces pooling both matching categories within each condition."""
    keys = pd.MultiIndex.from_frame(population[ROW_NAMES])
    assigned = grouping["assignments"]
    if not keys.is_unique or len(keys) != len(assigned) or not keys.isin(assigned.index).all():
        raise ValueError("Speed assignments must cover the complete pseudobout population.")
    assigned = assigned.reindex(keys)
    modes = {"raw": None}
    if baseline_window_s is not None:
        modes["baseline_subtracted"] = baseline_window_s
    expected_shape = (len(neuron_axis), parameters["n_time_bins"])
    conditions = keys.get_level_values("condition")
    traces, counts_by_group = {}, {}
    settings = dict(dt=parameters["DT"], window_s=parameters["window_s"], bin_width_s=parameters["DT"],
                    smoothing_sigma_s=smoothing_sigma_s)
    for condition in conditions.unique():
        for group in grouping["groups"].index:
            mask = (conditions == condition) & assigned.speed_group.eq(group).to_numpy()
            count = int(mask.sum())
            counts_by_group[condition, group] = count
            if count == 0:
                continue
            total = np.zeros(expected_shape)
            for counts in population.loc[mask, "spike_counts"]:
                if counts.shape != expected_shape:
                    raise ValueError("PSTH count arrays must match the saved neuron and time axes.")
                total += counts
            mean_counts = total / count
            # Rate conversion, baseline subtraction and smoothing are all linear.
            for mode, baseline in modes.items():
                traces[condition, mode, group], time = prepare_psth_rates(
                    mean_counts, baseline_window_s=baseline, **settings)
    return dict(traces=traces, counts=counts_by_group, time_s=time, grouping=grouping, neuron_axis=neuron_axis)


def make_ridge_weight_viewer(comparison, psths):
    """Link ranked signed coefficients to individual and rank-range PSTHs."""
    import ipywidgets as widgets
    from matplotlib.colors import to_hex
    import plotly.graph_objects as go

    weights, scores = comparison["weights"], comparison["scores"]
    axis = comparison["neuron_axis"]
    if not axis.equals(psths["neuron_axis"]):
        raise ValueError("Weights and PSTHs must have the same saved neuron axis.")
    names = axis["neuron_id"].astype(str).to_numpy()
    labels = [f"{neuron_id} · idx {idx}" for neuron_id, idx in zip(names, axis["idx"])]
    index = weights.index
    conditions = index.get_level_values("condition").unique()
    modes = index.get_level_values("mode").unique()
    starts = np.sort(index.get_level_values("bin_start_s").unique())
    repeats = np.sort(index.get_level_values("repeat").unique())
    ends = scores.reset_index().groupby("bin_start_s").bin_end_s.first()
    condition = widgets.Dropdown(description="Condition", options=[(CONDITIONS[c].title(), c) for c in conditions])
    mode = widgets.Dropdown(description="Activity", options=[(MODE_NAMES[m], m) for m in modes],
                            value="baseline_subtracted" if "baseline_subtracted" in modes else modes[0])
    time_bin = widgets.SelectionSlider(description="Time bin", options=[
        (f"[{start:g}, {ends.loc[start]:g}) s", start) for start in starts],
        value=starts[starts < 0][-1] if (starts < 0).any() else starts[0], continuous_update=False)
    repeat = widgets.SelectionSlider(description="Split", options=[(str(r + 1), r) for r in repeats],
                                     continuous_update=False)
    weight_view = widgets.Dropdown(description="Weight view", options=[
        ("All ranks", "all"), ("Range detail", "range")], style={"description_width": "initial"},
        layout=widgets.Layout(width="205px"))
    first_rank = widgets.BoundedIntText(description="First rank", min=1, max=len(axis), value=1,
                                        continuous_update=False, style={"description_width": "initial"},
                                        layout=widgets.Layout(width="155px"))
    rows = widgets.Dropdown(description="Range size", options=[15, 30, 60, 120, 240], value=60,
                            style={"description_width": "initial"},
                            layout=widgets.Layout(width="155px"))
    previous_page = widgets.Button(description="Previous", layout=widgets.Layout(width="90px"))
    next_page = widgets.Button(description="Next", layout=widgets.Layout(width="70px"))
    psth_view = widgets.ToggleButtons(description="PSTHs", options=[
        ("Rank range", "range"), ("Single neuron", "unit")], style={"description_width": "initial"})

    weight_hover = "%{text}<br>Rank %{y}<br>Weight %{x:+.4g}<extra></extra>"
    weight_figure = go.FigureWidget([
        go.Bar(orientation="h", hovertemplate=weight_hover),
        go.Scatter(mode="markers", marker=dict(size=5), hovertemplate=weight_hover),
    ])
    weight_figure.update_layout(template="plotly_white", height=440, autosize=True,
                                showlegend=False, dragmode=False,
                                modebar_remove=["zoom", "pan", "select", "lasso", "zoomin",
                                                "zoomout", "autoscale", "resetscale"],
                                margin=dict(l=58, r=16, t=48, b=62), title="Signed neuron weights",
                                xaxis=dict(title="Change in predicted speed per z-score", zeroline=True,
                                           fixedrange=True),
                                yaxis=dict(title="Rank", fixedrange=True))
    grouping = psths["grouping"]
    colors = [to_hex(color) for color in _speed_colors(grouping, "coolwarm")]
    psth_figure = go.FigureWidget([
        go.Scatter(x=psths["time_s"], mode="lines", line=dict(color=color, width=2.5),
                   hovertemplate="%{x:.3f} s<br>%{y:.2f} Hz<extra>%{fullData.name}</extra>")
        for color in colors
    ])
    psth_figure.update_layout(template="plotly_white", height=445, autosize=True,
                              margin=dict(l=62, r=18, t=62, b=105),
                              xaxis=dict(title="Time from movement onset (s)"),
                              legend=dict(title_text="Early speed (position units/s)", orientation="h",
                                          x=0, y=-.2))
    psth_figure.add_vrect(x0=0, x1=0, fillcolor="#727d86", opacity=.19, line_width=0, layer="below")
    psth_figure.add_vline(x=0, line_width=1, line_color="#7c8287", line_dash="dot")
    selection = widgets.HTML()
    chosen_unit, order, coefficients = None, None, None

    def rank_bounds():
        return first_rank.value, min(first_rank.value + rows.value - 1, len(axis))

    def update_psth():
        start = time_bin.value
        range_mean = psth_view.value == "range"
        if range_mean:
            first, last = rank_bounds()
            units = order[first - 1:last]
            selection.value = f"<b>Ranks {first}–{last}</b> · mean across {len(units)} neurons"
        else:
            rank = int(np.flatnonzero(order == chosen_unit)[0]) + 1
            selection.value = (
                f"<b>{escape(labels[chosen_unit])}</b> · rank {rank}/{len(axis)} · "
                f"weight {coefficients[chosen_unit]:+.4g}")
        with psth_figure.batch_update():
            psth_figure.layout.title.text = f"{escape(CONDITIONS[condition.value].title())} · Speed-group PSTHs"
            psth_figure.layout.yaxis.title.text = (
                "Firing rate (Hz)" if mode.value == "raw" else "Baseline-subtracted rate (Hz)")
            psth_figure.layout.shapes[0].x0 = start
            psth_figure.layout.shapes[0].x1 = ends.loc[start]
            for group, trace in zip(grouping["groups"].index, psth_figure.data):
                count = psths["counts"][condition.value, group]
                trace.visible = count > 0
                entry = grouping["groups"].loc[group]
                high = "∞" if np.isposinf(entry.upper) else f"{entry.upper:g}"
                trace.name = f"{entry.lower:g}–{high} (n={count})"
                if count:
                    rates = psths["traces"][condition.value, mode.value, group]
                    trace.y = rates[units].mean(axis=0) if range_mean else rates[chosen_unit]
                else:
                    trace.y = []

    def update_weight_plot(change=None):
        first, last = rank_bounds()
        overview = weight_view.value == "all"
        low, high = (1, len(axis)) if overview else (first, last)
        ranks = np.arange(low, high + 1)
        units = order[low - 1:high]
        values = coefficients[units]
        text = [labels[unit] for unit in units]
        colors = np.where((ranks >= first) & (ranks <= last), "#577991", "#aab9c5")
        if psth_view.value == "unit":
            colors[units == chosen_unit] = "#c97524"
        limit = np.max(np.abs(values)) * 1.08 or 1.0
        with weight_figure.batch_update():
            for trace in weight_figure.data:
                trace.x, trace.y = values, ranks
                trace.text, trace.customdata = text, units
                trace.marker.color = colors.tolist()
            weight_figure.data[1].marker.size = 2 if overview else 5
            weight_figure.layout.xaxis.range = [-limit, limit]
            weight_figure.layout.yaxis.range = [high + .5, low - .5]
        previous_page.disabled = first == 1
        next_page.disabled = last == len(axis)

    def update_views(change=None):
        update_weight_plot()
        update_psth()

    def update_model(change=None):
        nonlocal chosen_unit, order, coefficients
        coefficients = weights.loc[condition.value, mode.value, time_bin.value, repeat.value].to_numpy()
        order = np.argsort(-coefficients, kind="stable")
        if chosen_unit is None:
            chosen_unit = order[0]
        update_views()

    def select_unit(trace, points, state):
        nonlocal chosen_unit
        if points.point_inds:
            chosen_unit = int(trace.customdata[points.point_inds[0]])
            if psth_view.value == "unit":
                update_views()
            else:
                psth_view.value = "unit"

    for control in (condition, mode, time_bin, repeat):
        control.observe(update_model, names="value")
    for control in (first_rank, rows, psth_view):
        control.observe(update_views, names="value")
    weight_view.observe(update_weight_plot, names="value")
    previous_page.on_click(lambda _: setattr(first_rank, "value", max(1, first_rank.value - rows.value)))
    next_page.on_click(lambda _: setattr(first_rank, "value", min(len(axis), first_rank.value + rows.value)))
    for trace in weight_figure.data:
        trace.on_click(select_unit)
    update_model()
    wrap = widgets.Layout(flex_flow="row wrap", align_items="center")
    return widgets.VBox([
        widgets.HBox([condition, mode, time_bin, repeat], layout=wrap),
        widgets.HBox([weight_view, first_rank, rows, previous_page, next_page], layout=wrap),
        widgets.Box([weight_figure], layout=widgets.Layout(width="100%", overflow="auto")),
        widgets.HBox([psth_view, selection], layout=wrap),
        widgets.Box([psth_figure], layout=widgets.Layout(width="100%", overflow="auto")),
    ], layout=widgets.Layout(width="100%"))
