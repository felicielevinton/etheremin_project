"""Behavioral coverage and population selection before pseudobout construction."""

import copy
import math

import numpy as np
import pandas as pd


CONDITION_NAMES = {0: "Tracking", 1: "Playback"}
METRICS = {
    "Neurons retained": "n_neurons_kept",
    "Sessions retained": "n_sessions_kept",
    "Sessions removed": "n_sessions_removed",
}


def prepare_bout_coverage(
    bouts, session_info, neuron_ids_by_session, *, target_column,
    target_categories=None, target_edges=None, match_columns=(),
    tracking_playback_mode="split", require_same_sessions_tracking_playback=True,
    session_indices=None,
):
    """Count original bouts; explicit required categories include zero-count cells.

    Eligibility is behavioral only. It does not check neural extraction bounds,
    enforce similarity tolerances, split train/test bouts, or construct matches.
    """
    if tracking_playback_mode not in ("split", "combined"):
        raise ValueError("TRACKING_PLAYBACK_MODE must be 'split' or 'combined'.")
    if not isinstance(require_same_sessions_tracking_playback, (bool, np.bool_)):
        raise ValueError("REQUIRE_SAME_SESSIONS_TRACKING_PLAYBACK must be boolean.")
    if (target_categories is None) == (target_edges is None):
        raise ValueError("Specify exactly one of TARGET_CATEGORIES and TARGET_EDGES.")
    match_columns = list(match_columns)
    if len(set(match_columns)) != len(match_columns):
        raise ValueError("MATCH_COLUMNS must not contain duplicates.")
    for table in (bouts, session_info, neuron_ids_by_session):
        if not table.index.is_unique or table.index.hasnans:
            raise ValueError("Input tables need unique, nonmissing original indices.")
    required = {"idx", "condition", target_column, *match_columns}
    if not required.issubset(bouts.columns):
        raise ValueError(f"Missing bout columns: {sorted(required - set(bouts.columns))}")
    if not {"animal", "headstage"}.issubset(session_info.columns):
        raise ValueError("Session metadata needs animal and headstage.")
    if not bouts["idx"].isin(session_info.index).all():
        raise ValueError("Unknown bout session IDs; check source alignment.")
    if session_indices is None:
        indices = session_info.index
    else:
        indices = pd.Index(session_indices)
        if not indices.is_unique or not indices.isin(session_info.index).all():
            raise ValueError("SESSION_INDICES must be unique existing session IDs.")
        # Preserve the saved session order, even if the request is unordered.
        indices = session_info.index[session_info.index.isin(indices)]
    if indices.empty:
        raise ValueError("Select at least one session.")
    if not indices.isin(neuron_ids_by_session.index).all():
        raise ValueError("Selected sessions are missing saved neuron IDs.")
    sessions = session_info.loc[indices].copy()
    if sessions[["animal", "headstage"]].isna().any().any():
        raise ValueError("Animal/headstage metadata cannot be missing.")
    neuron_ids = {}
    for idx in indices:
        ids = list(neuron_ids_by_session.loc[idx, "neuron_ids"])
        if not ids or pd.Index(ids).hasnans or not pd.Index(ids).is_unique:
            raise ValueError(f"Session {idx} needs nonempty, unique neuron IDs.")
        neuron_ids[idx] = ids
    sessions["n_neurons"] = pd.Series({idx: len(ids) for idx, ids in neuron_ids.items()})
    scoped = bouts.loc[bouts["idx"].isin(indices)].copy()
    target = scoped[target_column]
    if target_categories is not None:
        if not isinstance(target_categories, dict) or len(target_categories) < 2:
            raise ValueError("TARGET_CATEGORIES needs at least two value: label entries.")
        category_names = list(target_categories.values())
        categories = target.map(target_categories)
    else:
        edges = np.asarray(target_edges, dtype=float)
        if edges.ndim != 1 or len(edges) < 3 or np.isnan(edges).any() or not (np.diff(edges) > 0).all():
            raise ValueError("TARGET_EDGES needs strictly increasing edges for at least two bins.")
        category_names = [f"[{a:g}, {b:g})" for a, b in zip(edges[:-1], edges[1:])]
        numeric = pd.to_numeric(target, errors="raise")
        numeric = numeric.where(np.isfinite(numeric))
        categories = pd.cut(numeric, edges, labels=category_names, right=False).astype(object)
    if (not all(isinstance(name, str) and name for name in category_names)
            or len(set(category_names)) != len(category_names)):
        raise ValueError("Target category labels must be unique, nonempty strings.")
    matching_valid = pd.Series(True, index=scoped.index)
    for column in match_columns:
        values = pd.to_numeric(scoped[column], errors="raise")
        matching_valid &= np.isfinite(values).fillna(False)
    reason = pd.Series("eligible", index=scoped.index)
    reason.loc[~matching_valid] = "missing_or_nonfinite_matching_variable"
    reason.loc[categories.isna()] = "invalid_or_unselected_target"
    reason.loc[~scoped["condition"].isin(CONDITION_NAMES)] = "not_tracking_or_playback"
    scoped["target_category"] = categories
    scoped["eligibility_reason"] = reason
    scoped["dataset"] = (scoped["condition"].map(CONDITION_NAMES)
                         if tracking_playback_mode == "split" else "Combined")
    eligible = scoped.loc[reason.eq("eligible")].copy()
    datasets = list(CONDITION_NAMES.values()) if tracking_playback_mode == "split" else ["Combined"]
    index = pd.MultiIndex.from_product([datasets, indices], names=["dataset", "idx"])
    counts = (eligible.groupby(["dataset", "idx", "target_category"], observed=True).size()
              .unstack("target_category").reindex(index=index, columns=category_names)
              .fillna(0).astype(int))
    settings = dict(
        target_column=target_column, target_categories=copy.deepcopy(target_categories),
        target_edges=None if target_edges is None else list(target_edges),
        match_columns=match_columns, tracking_playback_mode=tracking_playback_mode,
        require_same_sessions_tracking_playback=bool(require_same_sessions_tracking_playback),
        session_indices=indices.tolist(),
    )
    return dict(counts=counts, sessions=sessions, neuron_ids=neuron_ids,
                eligible_bouts=eligible, bout_audit=scoped, settings=settings)


def population_capacities(coverage):
    """Minimum category count, optionally requiring both conditions per session."""
    counts = coverage["counts"]
    capacities = counts.min(axis=1).rename("available_per_category")
    settings = coverage["settings"]
    if (settings["tracking_playback_mode"] == "split"
            and settings["require_same_sessions_tracking_playback"]):
        shared = capacities.groupby(level="idx").min()
        capacities = pd.Series(counts.index.get_level_values("idx").map(shared),
                               index=counts.index, name=capacities.name)
    return capacities


def select_bout_population(coverage, threshold):
    """Return fixed session/neuron memberships and coverage recaps at one cutoff."""
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, (int, np.integer)) or threshold < 1:
        raise ValueError("Threshold must be an integer >= 1.")
    counts = coverage["counts"]
    rows = coverage["sessions"].reindex(counts.index.get_level_values("idx")).copy()
    rows.index = counts.index
    rows["own_minimum_count"] = counts.min(axis=1)
    rows["own_limiting_category"] = counts.idxmin(axis=1)
    rows["available_per_category"] = population_capacities(coverage)
    rows["kept"] = rows["available_per_category"].ge(threshold)
    rows["kept_neurons"] = rows["n_neurons"].where(rows["kept"], 0)
    summary = []
    for dataset, group in rows.groupby(level="dataset", sort=False):
        kept = group.loc[group["kept"]]
        n_initial, n_kept = len(group), len(kept)
        neurons_initial, neurons_kept = int(group["n_neurons"].sum()), int(kept["n_neurons"].sum())
        summary.append(dict(dataset=dataset, threshold=int(threshold),
                            n_sessions_initial=n_initial, n_sessions_kept=n_kept,
                            n_sessions_removed=n_initial - n_kept,
                            sessions_retained_pct=100 * n_kept / n_initial,
                            n_neurons_initial=neurons_initial, n_neurons_kept=neurons_kept,
                            neurons_retained_pct=100 * neurons_kept / neurons_initial,
                            animals_initial=group["animal"].nunique(), animals_kept=kept["animal"].nunique()))

    def recap(group_columns):
        table = rows.reset_index().groupby(["dataset", *group_columns], sort=False).agg(
            sessions_initial=("kept", "size"), sessions_kept=("kept", "sum"),
            neurons_initial=("n_neurons", "sum"), neurons_kept=("kept_neurons", "sum"))
        table["kept / initial"] = table["sessions_kept"].astype(str) + " / " + table["sessions_initial"].astype(str)
        table["retained_pct"] = 100 * table["sessions_kept"] / table["sessions_initial"]
        return table

    eligible = coverage["eligible_bouts"]
    keys = pd.MultiIndex.from_arrays([eligible["dataset"], eligible["idx"]], names=counts.index.names)
    selected_bouts = eligible.loc[keys.isin(rows.index[rows["kept"]])].copy()
    membership = {
        dataset: {idx: list(coverage["neuron_ids"][idx])
                  for idx in group.index.get_level_values("idx")}
        for dataset, group in rows.loc[rows["kept"]].groupby(level="dataset", sort=False)
    }
    # Keep explicit empty populations, too.
    for dataset in counts.index.get_level_values("dataset").unique():
        membership.setdefault(dataset, {})
    condition_counts = (selected_bouts.groupby(["dataset", "condition"]).size()
                        .reindex(pd.MultiIndex.from_product(
                            [membership, CONDITION_NAMES], names=["dataset", "condition"]), fill_value=0)
                        .rename("n_eligible_bouts").to_frame())
    return dict(threshold=int(threshold), sessions=rows, counts=counts.copy(),
                summary=pd.DataFrame(summary).set_index("dataset"),
                animal_headstage=recap(["animal", "headstage"]),
                selected_bouts=selected_bouts, neuron_ids=membership,
                condition_counts=condition_counts, settings=copy.deepcopy(coverage["settings"]))


def threshold_tradeoff(coverage):
    """All integer cutoffs, including one that excludes every session."""
    capacities = population_capacities(coverage)
    thresholds = np.arange(1, int(capacities.max()) + 2)
    frames = []
    for dataset, group in capacities.groupby(level="dataset", sort=False):
        keep = group.to_numpy()[None, :] >= thresholds[:, None]
        ids = group.index.get_level_values("idx")
        neurons = coverage["sessions"].loc[ids, "n_neurons"].to_numpy()
        frames.append(pd.DataFrame(dict(
            dataset=dataset, threshold=thresholds, n_sessions_kept=keep.sum(axis=1),
            n_sessions_removed=len(group) - keep.sum(axis=1), n_neurons_kept=keep @ neurons)))
    return pd.concat(frames, ignore_index=True).set_index(["dataset", "threshold"])


def plot_category_histograms(coverage, n_bins=20, max_columns=3):
    """One panel per required category/dataset; no cutoff line in this view."""
    import matplotlib.pyplot as plt

    counts = coverage["counts"]
    datasets = counts.index.get_level_values("dataset").unique()
    if n_bins < 1 or max_columns < 1:
        raise ValueError("Histogram bins and maximum columns must be positive.")
    columns = min(max_columns, len(counts.columns))
    rows_per_dataset = math.ceil(len(counts.columns) / columns)
    n_rows = len(datasets) * rows_per_dataset
    fig, axes = plt.subplots(n_rows, columns, squeeze=False,
                             sharex=True, sharey=True,
                             figsize=(5 * columns, 3.2 * n_rows),
                             layout="constrained")
    largest = int(counts.to_numpy().max())
    # Integer-centered edges: zero-count sessions are visible, with common bins.
    width = max(1, math.ceil((largest + 1) / n_bins))
    edges = np.arange(-.5, largest + width + .5, width)
    if len(edges) < 2:
        edges = np.array([-.5, .5])
    for dataset_number, dataset in enumerate(datasets):
        group_axes = axes[dataset_number * rows_per_dataset:(dataset_number + 1) * rows_per_dataset]
        for ax, category in zip(group_axes.flat, counts.columns):
            values = counts.xs(dataset)[category]
            ax.hist(values, bins=edges, color=".55", edgecolor="white")
            ax.set(title=f"{dataset} | {category}", xlabel="Eligible bouts per session", ylabel="Number of sessions")
            ax.set_xlim(-.5, edges[-1])
            ax.tick_params(axis="x", labelbottom=True)
            ax.yaxis.get_major_locator().set_params(integer=True)
        for ax in list(group_axes.flat)[len(counts.columns):]:
            ax.set_visible(False)
    fig.suptitle(f"{coverage['settings']['target_column']} | category coverage before thresholding")
    return fig, axes


def plot_threshold_tradeoff(curves, threshold, metric="n_neurons_kept"):
    import matplotlib.pyplot as plt

    if metric not in METRICS.values():
        raise ValueError("Unknown threshold trade-off metric.")
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    colors = {"Tracking": "red", "Playback": "black", "Combined": "slateblue"}
    for dataset, table in curves.groupby(level="dataset", sort=False):
        table = table.droplevel("dataset")
        ax.step(table.index, table[metric], where="post", color=colors[dataset], label=dataset)
        if threshold in table.index:
            ax.scatter([threshold], [table.loc[threshold, metric]], color=colors[dataset], zorder=4)
    ax.axvline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Cutoff = {threshold}")
    ax.set(xlabel="Minimum eligible bouts in EVERY required category", ylabel=next(
        name for name, value in METRICS.items() if value == metric), title="Population retained at a shared count threshold")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=.15)
    datasets = curves.index.get_level_values("dataset").unique()
    if len(datasets) == 2 and np.array_equal(
            curves.xs(datasets[0])[metric].to_numpy(), curves.xs(datasets[1])[metric].to_numpy()):
        ax.text(.02, .04, "Tracking and playback curves overlap.", transform=ax.transAxes, fontsize=9)
    return fig, ax


def population_summary_table(selection):
    """Compact display; selection['summary'] retains the underlying numeric fields."""
    summary = selection["summary"]
    table = pd.DataFrame(index=summary.index)
    table["Cutoff"] = summary["threshold"]
    for name, kept, initial in [
        ("Sessions kept / initial", "n_sessions_kept", "n_sessions_initial"),
        ("Neurons kept / initial", "n_neurons_kept", "n_neurons_initial"),
        ("Animals kept / initial", "animals_kept", "animals_initial"),
    ]:
        table[name] = summary[kept].astype(str) + " / " + summary[initial].astype(str)
    table["Sessions removed"] = summary["n_sessions_removed"]
    table["Sessions kept (%)"] = summary["sessions_retained_pct"].round(1)
    table["Neurons kept (%)"] = summary["neurons_retained_pct"].round(1)
    return table


def make_threshold_browser(coverage, initial_threshold=100):
    """Return controls and mutable state. Callbacks use cached counts only."""
    import ipywidgets as widgets
    import matplotlib.pyplot as plt
    from IPython.display import HTML, clear_output, display
    from xml.etree import ElementTree

    curves = threshold_tradeoff(coverage)
    maximum = int(curves.index.get_level_values("threshold").max())
    slider = widgets.IntSlider(value=max(1, min(int(initial_threshold), maximum)), min=1,
                               max=maximum, description="Min bouts", continuous_update=False,
                               layout=widgets.Layout(width="90%"))
    dropdown = widgets.Dropdown(options=list(METRICS.items()), value="n_neurons_kept", description="Y axis")
    output = widgets.Output()
    state = {}

    def redraw(change=None):
        state.clear()
        state.update(select_bout_population(coverage, slider.value))
        with output:
            clear_output(wait=True)
            fig, _ = plot_threshold_tradeoff(curves, slider.value, dropdown.value)
            display(fig)
            plt.close(fig)
            display(population_summary_table(state))
            recap = state["animal_headstage"].round(1)
            table = ElementTree.fromstring(recap.to_html())
            for row, count in zip(table.find("tbody").findall("tr"), recap["sessions_kept"]):
                if count == 0:
                    row.set("style", "background-color: #ffe0e0")
            display(HTML(ElementTree.tostring(table, encoding="unicode")))
    slider.observe(redraw, names="value")
    dropdown.observe(redraw, names="value")
    redraw()
    return widgets.VBox([slider, dropdown, output]), state
