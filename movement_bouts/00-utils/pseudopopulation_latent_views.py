"""Additional views of saved latent coordinates, independent of model fitting."""

import numpy as np
import pandas as pd

from pseudopopulation_latent import _view_rows, _colored_groups
from pseudopopulation_matching import ROW_NAMES


def plot_latent_together(bundle, *, method, view_window_s=(-.5, 0), components=(1, 2)):
    """Overlay tracking/playback observations, colored by direction, without means."""
    import matplotlib.pyplot as plt

    if len(components) != 2:
        raise ValueError("Static together views require two component numbers.")
    modes = list(bundle["fits"])
    fig, axes = plt.subplots(len(modes), 1, squeeze=False, figsize=(7, 4*len(modes)), layout="constrained")
    for ax, mode in zip(axes.flat, modes):
        rows, columns = _view_rows(bundle["fits"][mode][method], view_window_s, components)
        for name, points, color in _colored_groups(rows, "direction"):
            ax.scatter(points[columns[0]], points[columns[1]], color=color, s=12, alpha=.3, label=name)
        ax.set(title=f"{mode} | Tracking + Playback together", xlabel=columns[0], ylabel=columns[1])
        ax.legend(fontsize=9)
    fig.suptitle(f"{method}: left/right | tracking and playback together")
    return fig, axes


def make_interactive_latent_together(bundle, *, method, view_window_s=(-.5, 0), components=(1, 2, 3)):
    """Rotatable direction-colored overlay; hover retains each point's condition."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if len(components) != 3:
        raise ValueError("Interactive together views require three component numbers.")
    modes = list(bundle["fits"])
    fig = make_subplots(rows=len(modes), cols=1, specs=[[{"type": "scene"}] for _ in modes],
                        subplot_titles=[f"{mode} | Tracking + Playback together" for mode in modes])
    for r, mode in enumerate(modes, 1):
        rows, columns = _view_rows(bundle["fits"][mode][method], view_window_s, components)
        ranges = []
        for column in columns:
            lower, upper = float(rows[column].min()), float(rows[column].max())
            padding = max((upper-lower)*.05, 1e-6)
            ranges.append([lower-padding, upper+padding])
        for name, points, color in _colored_groups(rows, "direction"):
            if not isinstance(color, str):
                color = f"rgb({','.join(str(round(v*255)) for v in color[:3])})"
            text = [f"{'Tracking' if p.condition == 0 else 'Playback'} | {p.target_category} | pseudo {p.pseudo_bout_id}"
                    f"<br>bin [{p.bin_start_s:g}, {p.bin_end_s:g}) s | fitted={p.is_fit_observation}"
                    for p in points.itertuples()]
            fig.add_trace(go.Scatter3d(x=points[columns[0]].tolist(), y=points[columns[1]].tolist(),
                z=points[columns[2]].tolist(), mode="markers", name=str(name), legendgroup=str(name),
                showlegend=(r == 1), marker=dict(size=3, color=color, opacity=.5), text=text,
                hovertemplate="%{text}<extra>%{fullData.name}</extra>"), row=r, col=1)
        fig.update_scenes(xaxis=dict(title=columns[0], range=ranges[0]),
                          yaxis=dict(title=columns[1], range=ranges[1]),
                          zaxis=dict(title=columns[2], range=ranges[2]), row=r, col=1)
    fig.update_layout(height=470*len(modes), width=850,
                      title=f"{method}: left/right | tracking and playback together")
    return fig


def summarize_pc_timecourses(bundle, *, component=1, time_window_s=None):
    """Mean/SEM of saved PC scores across pseudobouts, retaining each time bin.

    Combined curves pool both conditions' distinct full pseudobout keys; local
    pseudo IDs are never treated as cross-condition pairs. No neural or score
    baseline is recalculated, no smoothing is applied and PCA is never refitted.
    """
    if isinstance(component, bool) or not isinstance(component, (int, np.integer)) or component < 1:
        raise ValueError("Component number must be a positive integer.")
    score = f"PC{component}"
    tables = []
    for mode, fits in bundle["fits"].items():
        if "PCA" not in fits or score not in fits["PCA"]["coordinate_columns"]:
            raise ValueError(f"Saved {mode} fit does not contain {score}.")
        results = fits["PCA"]["results"]
        if not results.index.is_unique:
            raise ValueError("Each pseudobout/time observation must be unique.")
        rows = results[[score, "bin_end_s", "bin_center_s", "is_fit_observation"]].reset_index()
        if not np.isfinite(rows[[score, "bin_end_s", "bin_center_s", "bin_start_s"]].to_numpy(dtype=float)).all():
            raise ValueError("PC scores and time coordinates must be finite.")
        available = [float(rows.bin_start_s.min()), float(rows.bin_end_s.max())]
        bounds = np.asarray(available if time_window_s is None else time_window_s, dtype=float)
        if (bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]
                or bounds[0] < available[0] - 1e-10 or bounds[1] > available[1] + 1e-10):
            raise ValueError("PC time-course window must lie inside the saved score interval.")
        rows = rows.loc[rows.bin_start_s.ge(bounds[0]-1e-10) & rows.bin_end_s.le(bounds[1]+1e-10)]
        if rows.empty or rows.duplicated([*ROW_NAMES, "bin_start_s"]).any():
            raise ValueError("Need complete, unique pseudobout/time bins in the selected interval.")
        for panel, part in [("Tracking", rows.loc[rows.condition.eq(0)]),
                            ("Playback", rows.loc[rows.condition.eq(1)]),
                            ("Together", rows)]:
            if part.empty:
                continue
            table = part.groupby(["target_category", "bin_start_s"], sort=False).agg(
                mean_score=(score, "mean"), sem_score=(score, "sem"), n_pseudobouts=(score, "size"),
                bin_end_s=("bin_end_s", "first"), bin_center_s=("bin_center_s", "first"),
                n_fit_observations=("is_fit_observation", "sum"))
            table["mode"], table["panel"] = mode, panel
            tables.append(table.reset_index())
    summary = pd.concat(tables, ignore_index=True).set_index(["mode", "panel", "target_category", "bin_start_s"])
    summary.attrs.update(component=score, fit_window_s=bundle["settings"]["fit_window_s"],
                         time_window_s=None if time_window_s is None else list(time_window_s),
                         sem_unit="pseudobouts")
    return summary


def plot_pc_timecourses(summary, *, show_sem=True):
    """Left/right PC time courses on common axes, with separate/combined conditions."""
    import matplotlib.pyplot as plt
    from pseudopopulation_latent import DIRECTION_COLORS

    modes = summary.index.get_level_values("mode").unique()
    panels = summary.index.get_level_values("panel").unique()
    score = summary.attrs["component"]
    fig, axes = plt.subplots(len(modes), len(panels), squeeze=False, sharex=True, sharey="row",
                             figsize=(5*len(panels), 3.8*len(modes)), layout="constrained")
    for r, mode in enumerate(modes):
        for c, panel in enumerate(panels):
            ax = axes[r, c]
            part = summary.xs((mode, panel), level=["mode", "panel"])
            fit_start, fit_stop = summary.attrs["fit_window_s"]
            ax.axvspan(fit_start, fit_stop, color=".5", alpha=.1, zorder=0)
            for j, category in enumerate(part.index.get_level_values("target_category").unique()):
                trace = part.xs(category, level="target_category").sort_index()
                color = DIRECTION_COLORS.get(category, plt.get_cmap("tab10")(j % 10))
                low_n, high_n = int(trace.n_pseudobouts.min()), int(trace.n_pseudobouts.max())
                n_label = str(low_n) if low_n == high_n else f"{low_n}-{high_n}"
                ax.plot(trace.bin_center_s, trace.mean_score, color=color, lw=2, label=f"{category} | n={n_label}")
                if show_sem:
                    ax.fill_between(trace.bin_center_s, trace.mean_score-trace.sem_score,
                                    trace.mean_score+trace.sem_score, color=color, alpha=.15)
            ax.axvline(0, color=".3", ls="--", lw=1)
            title = "Tracking + Playback together" if panel == "Together" else panel
            ax.set(title=f"{mode.replace('_', ' ')}\n{title}", xlabel="Time from movement onset (s)", ylabel=f"{score} score")
            ax.legend(fontsize=9)
    fig.suptitle(f"{score} time course | left/right | grey: PCA fitting interval")
    return fig, axes
