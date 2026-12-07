"""Descriptive speed-group PSTHs on a saved, fixed neural pseudopopulation."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from psth import prepare_psth_rates
from pseudopopulation_matching import CONDITIONS, ROW_NAMES


def summarize_pseudobout_speed(source_metadata, *, speed_column="early_mean_speed",
                               expected_keys=None, session_indices=None):
    """One median speed per pseudobout, with each contributing session weighted once."""
    source = source_metadata
    if source.empty or source.duplicated([*ROW_NAMES, "idx"]).any():
        raise ValueError("Source metadata needs one unique row per pseudobout/session.")
    values = pd.to_numeric(source[speed_column], errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Every contributing session must have a finite speed.")
    expected_sessions = pd.Index(source["idx"].unique() if session_indices is None else session_indices)
    if not expected_sessions.is_unique or expected_sessions.empty:
        raise ValueError("The contributing session axis must be nonempty and unique.")
    for _, group in source.groupby(ROW_NAMES, sort=False):
        if len(group) != len(expected_sessions) or not group["idx"].isin(expected_sessions).all():
            raise ValueError("Each pseudobout must have the complete common session population.")
    work = source[ROW_NAMES].copy()
    work["speed"] = values.to_numpy(dtype=float)
    summary = work.groupby(ROW_NAMES, sort=False)["speed"].agg(
        speed_median="median", speed_mean="mean", speed_min="min", speed_max="max",
        speed_q25=lambda x: x.quantile(.25), speed_q75=lambda x: x.quantile(.75),
        n_sessions="size")
    if expected_keys is not None:
        index = pd.MultiIndex.from_frame(expected_keys[ROW_NAMES])
        if not index.is_unique or len(index) != len(summary) or not index.isin(summary.index).all():
            raise ValueError("Source metadata and pseudobout keys do not agree.")
        summary = summary.reindex(index)
    summary.attrs["speed_column"] = speed_column
    summary.attrs["speed_rule"] = "median_across_contributing_sessions_equal_session_weight"
    return summary


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _assign_groups(summary, edges):
    speeds = summary["speed_median"].to_numpy(dtype=float)
    if len(edges) == 2 and edges[0] == edges[1]:
        groups = np.zeros(len(speeds), dtype=int)  # All observed speeds are identical.
    else:
        groups = np.searchsorted(edges, speeds, side="right") - 1
        groups[speeds == edges[-1]] = len(edges) - 2
    assigned = summary.copy()
    assigned["speed_group"] = groups
    strata = summary.index.droplevel("pseudo_bout_id").unique()
    counts = assigned.groupby(["condition", "target_category", "speed_group"], sort=False).size().unstack("speed_group")
    counts = counts.reindex(index=strata, columns=pd.Index(range(len(edges) - 1), name="speed_group")).fillna(0).astype(int)
    return assigned, counts


def choose_shared_speed_groups(summary, *, n_groups=None, max_groups=3,
                               min_bouts_per_group=10, speed_edges=None):
    """Choose ONE set of speed cutoffs, shared by every condition/target category.

    Automatic mode chooses the largest globally quantile-based split up to
    max_groups with at least min_bouts_per_group in EVERY category/group cell.
    Tied speeds are never split by rank. If even one group misses the minimum,
    keep one group and report minimum_met=False. This is a descriptive count
    heuristic, not a statistical power calculation. Manual counts/edges remain
    available and expose sparse/empty cells in the returned counts table.

    Intervals are left-inclusive/right-exclusive, except the final upper edge
    is included. All pseudobouts must be covered by manual edges.
    """
    _positive_integer(max_groups, "max_groups")
    _positive_integer(min_bouts_per_group, "min_bouts_per_group")
    if n_groups is not None:
        _positive_integer(n_groups, "n_groups")
    if speed_edges is not None and n_groups is not None:
        raise ValueError("Choose n_groups or speed_edges, not both.")
    if (summary.empty or not summary.index.is_unique or summary.index.names != ROW_NAMES
            or not np.isfinite(summary["speed_median"].to_numpy(dtype=float)).all()):
        raise ValueError("Speed summary needs unique complete keys and finite median speeds.")
    speeds = summary["speed_median"].to_numpy(dtype=float)
    reports = []
    candidates = {}
    for k in range(1, max(max_groups, n_groups or 1) + 1):
        edges = np.quantile(speeds, np.linspace(0, 1, k + 1))
        distinct = bool(np.all(np.diff(edges) > 0) or (k == 1 and edges[0] == edges[1]))
        if distinct:
            assigned, counts = _assign_groups(summary, edges)
            smallest = int(counts.min().min())
            candidates[k] = (edges, assigned, counts)
        else:
            smallest = 0
        reports.append(dict(n_groups=k, distinct_edges=distinct,
                            smallest_group_count=smallest,
                            minimum_met=distinct and smallest >= min_bouts_per_group))
    report = pd.DataFrame(reports).set_index("n_groups")
    if speed_edges is not None:
        edges = np.asarray(speed_edges, dtype=float)
        if (edges.ndim != 1 or len(edges) < 2 or np.isnan(edges).any()
                or not (np.diff(edges) > 0).all() or speeds.min() < edges[0] or speeds.max() > edges[-1]):
            raise ValueError("Shared manual edges must increase and cover every pseudobout speed.")
        assigned, counts = _assign_groups(summary, edges)
        chosen = len(edges) - 1
        mode = "manual_edges"
    else:
        if n_groups is None:
            feasible = report.loc[report.index <= max_groups].loc[lambda x: x["minimum_met"]]
            chosen = int(feasible.index.max()) if len(feasible) else 1
            mode = "automatic_common_quantiles"
        else:
            chosen, mode = int(n_groups), "manual_common_quantiles"
        if chosen not in candidates:
            raise ValueError("Tied speeds prevent this many distinct quantile groups; request fewer groups or manual edges.")
        edges, assigned, counts = candidates[chosen]
    groups = pd.DataFrame({"lower": edges[:-1], "upper": edges[1:]}, index=pd.Index(range(chosen), name="speed_group"))
    groups["upper_inclusive"] = False
    groups.loc[chosen - 1, "upper_inclusive"] = True
    groups["label"] = [f"S{i+1}: [{a:.3g}, {b:.3g}{']' if i == chosen-1 else ')'}"
                       for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    return dict(assignments=assigned, counts=counts, groups=groups, edges=np.asarray(edges),
                candidate_report=report, n_groups=chosen, mode=mode,
                min_bouts_per_group=int(min_bouts_per_group), minimum_met=bool(counts.min().min() >= min_bouts_per_group),
                speed_column=summary.attrs.get("speed_column", "early_mean_speed"))


def compute_pseudopopulation_psths(population, grouping, *, parameters, neuron_axis,
                                  bin_width_s=.005, baseline_window_s=(-1., -.7),
                                  smoothing_sigma_s=.01):
    """Average bouts within each neuron/group, then weight neurons equally.

    Baseline subtraction uses each pseudobout/neuron's own unsmoothed counts.
    Gaussian smoothing operates on the full extracted window before display
    cropping. SEM is across neuron mean PSTHs, not bouts or independent animals.
    Only group sums and unit means are retained; no full 3D stack is created.
    """
    if population.empty or population.duplicated(ROW_NAMES).any():
        raise ValueError("Population rows need unique full pseudobout keys.")
    index = pd.MultiIndex.from_frame(population[ROW_NAMES])
    assignments = grouping["assignments"]
    if len(index) != len(assignments) or not index.isin(assignments.index).all():
        raise ValueError("Population and speed assignments must have the same pseudobout keys.")
    assignments = assignments.reindex(index)
    n_neurons, n_time_bins = len(neuron_axis), parameters["n_time_bins"]
    if n_neurons == 0 or n_neurons != parameters["n_neurons"]:
        raise ValueError("Neuron axis and saved array dimensions disagree.")
    settings = dict(dt=parameters["DT"], window_s=parameters["window_s"], bin_width_s=bin_width_s,
                    baseline_window_s=baseline_window_s, smoothing_sigma_s=smoothing_sigma_s)
    _, centers = prepare_psth_rates(np.zeros((1, n_time_bins)), **settings)
    unit_psths, rows = {}, []
    strata = grouping["counts"].index
    for condition, category in strata:
        for group in grouping["groups"].index:
            selected = ((index.get_level_values("condition") == condition)
                        & (index.get_level_values("target_category") == category)
                        & assignments["speed_group"].eq(group).to_numpy())
            n_bouts = int(selected.sum())
            total = np.zeros((n_neurons, len(centers)))
            for counts in population.loc[selected, "spike_counts"]:
                if (not isinstance(counts, np.ndarray) or counts.shape != (n_neurons, n_time_bins)
                        or counts.dtype.kind not in "biuf" or not np.isfinite(counts).all()):
                    raise ValueError("Population count arrays disagree with saved dimensions or contain invalid values.")
                rates, _ = prepare_psth_rates(counts, **settings)
                total += rates
            key = (condition, category, group)
            if n_bouts:
                total /= n_bouts
                unit_psths[key] = total
                mean = total.mean(axis=0)
                sem = total.std(axis=0, ddof=1) / np.sqrt(n_neurons) if n_neurons > 1 else np.full(len(centers), np.nan)
            else:
                unit_psths[key] = np.empty((0, len(centers)))
                mean = sem = np.full(len(centers), np.nan)
            rows.extend(dict(condition=condition, target_category=category, speed_group=group,
                             time_s=time, mean_rate=float(m), sem_neurons=float(s),
                             n_pseudobouts=n_bouts, n_neurons=n_neurons if n_bouts else 0)
                        for time, m, s in zip(centers, mean, sem))
    summary = pd.DataFrame(rows).set_index(["condition", "target_category", "speed_group", "time_s"])
    return dict(summary=summary, neuron_psths=unit_psths, time_centers_s=centers,
                grouping=grouping, settings=settings)


def _speed_colors(grouping, cmap):
    return plt.get_cmap(cmap)(np.linspace(.1, .9, grouping["n_groups"]))


def plot_speed_group_coverage(grouping, *, cmap="coolwarm"):
    """Four category distributions using identical bins and identical speed cutoffs."""
    assignments = grouping["assignments"]
    categories = assignments.index.get_level_values("target_category").unique()
    conditions = assignments.index.get_level_values("condition").unique()
    fig, axes = plt.subplots(len(categories), len(conditions), squeeze=False, sharex=True, sharey=True,
                             figsize=(6 * len(conditions), 3 * len(categories)), layout="constrained")
    all_speeds = assignments["speed_median"]
    cutoffs = grouping["edges"][1:-1]
    hist_edges = np.unique(np.r_[np.histogram_bin_edges(all_speeds, bins=20), cutoffs[np.isfinite(cutoffs)]])
    colors = _speed_colors(grouping, cmap)
    for r, category in enumerate(categories):
        for c, condition in enumerate(conditions):
            ax = axes[r, c]
            part = assignments.xs((condition, category), level=["condition", "target_category"])
            for group, color in zip(grouping["groups"].index, colors):
                values = part.loc[part["speed_group"].eq(group), "speed_median"]
                ax.hist(values, bins=hist_edges, color=color, alpha=.8, label=f"S{group+1}: n={len(values)}")
            for cutoff in grouping["edges"][1:-1]:
                ax.axvline(cutoff, color=".25", ls="--", lw=1)
            ax.set(title=f"{CONDITIONS.get(condition, condition)} | {category}",
                   xlabel="Median early speed across sessions (position units/s)", ylabel="Pseudobouts")
            ax.legend(fontsize=9)
    fig.suptitle("Identical speed cutoffs across all condition/category panels")
    return fig, axes


def plot_pseudopopulation_psths(result, *, display_window_s=(-.5, 1.), cmap="coolwarm", show_sem=True):
    grouping, summary = result["grouping"], result["summary"]
    categories = summary.index.get_level_values("target_category").unique()
    conditions = summary.index.get_level_values("condition").unique()
    bounds = np.asarray(display_window_s, dtype=float)
    window = result["settings"]["window_s"]
    if (bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]
            or bounds[0] < window[0] or bounds[1] > window[1]):
        raise ValueError("Display interval must lie inside the full extraction.")
    fig, axes = plt.subplots(len(categories), len(conditions), squeeze=False, sharex=True, sharey=True,
                             figsize=(6 * len(conditions), 3.8 * len(categories)), layout="constrained")
    colors = _speed_colors(grouping, cmap)
    for r, category in enumerate(categories):
        for c, condition in enumerate(conditions):
            ax = axes[r, c]
            for group, color in zip(grouping["groups"].index, colors):
                part = summary.xs((condition, category, group), level=["condition", "target_category", "speed_group"])
                visible = (part.index >= bounds[0]) & (part.index < bounds[1])
                shown = part.loc[visible]
                n = int(part["n_pseudobouts"].iloc[0])
                ax.plot(shown.index, shown["mean_rate"], color=color, label=f"{grouping['groups'].at[group, 'label']} | n={n}")
                if show_sem and n:
                    ax.fill_between(shown.index, shown["mean_rate"] - shown["sem_neurons"],
                                    shown["mean_rate"] + shown["sem_neurons"], color=color, alpha=.15)
            ax.axvline(0, color=".25", ls="--", lw=1)
            ax.axhline(0, color=".75", lw=.7)
            ylabel = "Firing rate (spikes/s)" if result["settings"]["baseline_window_s"] is None else "Baseline-subtracted rate (spikes/s)"
            ax.set(title=f"{CONDITIONS.get(condition, condition)} | {category}",
                   xlabel="Time from movement onset (s)", ylabel=ylabel, xlim=bounds)
            ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Pseudopopulation PSTHs | common speed groups | {grouping['speed_column']}")
    return fig, axes
