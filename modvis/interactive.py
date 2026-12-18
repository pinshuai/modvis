"""Interactive views of ATS output for notebooks.

``interactive_column`` shows a subsurface variable (e.g. saturation) against
elevation for one column, with a time slider and a linked time series of
ponded depth (and rain, if given).  With ``mesh=True`` the column's cells are
also drawn as boxes coloured by the variable, with a colourbar.  The drawing is plain matplotlib
(``draw_column`` / ``update_column``); only the slider needs ipywidgets, which
is imported when ``interactive_column`` is called.

The ``vis`` objects can be ATS's ``ats_xdmf.VisFile`` or ModVis's own: they
need ``.times``, ``.centroids`` and ``.getArray(name)``, and the subsurface one
must be loaded with ``loadMesh(columnar=True)``.
"""

import numpy as np
import matplotlib.pyplot as plt


def column_profile(vis, var="saturation_liquid", col_ind=0):
    """Return elevations and values of ``var`` for one column.

    Returns
    -------
    z : np.ndarray, shape (n_z,)
        Cell-centroid elevations of the column.
    values : np.ndarray, shape (n_t, n_z)
        ``var`` in each cell of the column at each output time.
    """
    if getattr(vis, "centroids", None) is None or getattr(vis, "map", None) is None:
        raise ValueError("The subsurface VisFile is not in column order.  Load "
                         "it with vis.loadMesh(columnar=True).")
    centroids = np.asarray(vis.centroids)
    data = np.asarray(vis.getArray(var))
    # With a single column, loadMesh(columnar=True) drops the column axis:
    # centroids (n_z, 3), data (n_t, n_z).  Put it back.
    if centroids.ndim == 2:
        centroids = centroids[None]
        data = data[:, None, :]
    n_col = centroids.shape[0]
    if not 0 <= col_ind < n_col:
        word = "column" if n_col == 1 else "columns"
        raise IndexError(f"col_ind={col_ind} is out of range: the mesh has "
                         f"{n_col} {word}.")
    return centroids[col_ind, :, -1], data[:, col_ind, :]


def surface_series(vis_surface, var="surface-ponded_depth", col_ind=0):
    """Return ``var`` over time for one surface cell, shape (n_t,)."""
    data = np.asarray(vis_surface.getArray(var))
    return data.reshape(data.shape[0], -1)[:, col_ind]


def _cell_faces(z):
    """Cell-face elevations for cell centroids ``z``, length ``len(z) + 1``.

    Faces are the midpoints between centroids; the end faces are half a cell
    beyond the end centroids.  Exact for evenly spaced layers.  Keeps the
    order of ``z`` (top-down or bottom-up).
    """
    z = np.asarray(z, dtype=float)
    if len(z) == 1:
        return np.array([z[0] - 0.5, z[0] + 0.5])
    mid = 0.5 * (z[1:] + z[:-1])
    return np.concatenate([[2 * z[0] - mid[0]], mid, [2 * z[-1] - mid[-1]]])


def _limits(values):
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    pad = 0.05 * (hi - lo) if hi > lo else 0.05
    return lo - pad, hi + pad


def _time_unit(vis):
    return (getattr(vis, "output_time_unit", None)
            or getattr(vis, "return_time_unit", None) or "d")


def draw_column(vis, vis_surface=None, var="saturation_liquid", col_ind=0,
                surface_var="surface-ponded_depth", rain=None, xlim=None,
                xlabel=None, time_unit=None, step=0, figsize=None,
                mesh=False, cmap="plasma_r", zlim=None,
                progressive=False):
    """Draw the column profile at ``step`` and the linked time series.

    Parameters
    ----------
    vis : VisFile
        Subsurface output, loaded with ``loadMesh(columnar=True)``.
    vis_surface : VisFile, optional
        Surface output; gives ponded depth in the right panel.
    var : str
        Subsurface variable to plot against elevation.
    col_ind : int
        Column to plot.
    surface_var : str
        Surface variable for the time series.
    rain : None, str or (times, values)
        Rain for a second y axis: the name of a surface variable, or arrays
        of times (same unit as ``vis.times``) and rates, drawn as steps.
    xlim : (float, float), optional
        Limits for ``var``.  Default: its range over the whole run.
    xlabel : str, optional
        Label for ``var``.  Default: ``var``.
    time_unit : str, optional
        Shown in the title.  Default: the VisFile's output time unit, or "d".
    step : int
        Output step to show first.
    figsize : (float, float), optional
        Default (8, 4), or (10, 4) with ``mesh=True``.
    mesh : bool
        Also draw the column's cells, coloured by ``var``, in a narrow panel
        left of the profile (width not to scale), with a colourbar.  The
        colour range is the profile's x range, fixed over time.
    cmap : str or Colormap
        Colour map for the mesh panel.
    zlim : (float, float), optional
        Elevation range to show, e.g. (7, 10) to zoom in on the top 3 m.
        Applies to the profile and the mesh panel.  Colours still use the
        whole run's range.  Default: the whole column.
    progressive : bool
        Draw the ponded depth and rain faint over the whole run, and solid
        only up to the current time, so they play out with the slider.  The
        axes keep the whole run's range.

    Returns
    -------
    fig : matplotlib.figure.Figure
    artists : dict
        What ``update_column`` needs to move to another step.
    """
    z, values = column_profile(vis, var, col_ind)
    times = np.asarray(vis.times)
    time_unit = time_unit or _time_unit(vis)

    surface = None
    if vis_surface is not None:
        surface = surface_series(vis_surface, surface_var, col_ind)
        if len(surface) != len(times):
            raise ValueError(f"The subsurface output has {len(times)} times but "
                             f"the surface output has {len(surface)}; they "
                             "must come from the same run and output times.")
    if isinstance(rain, str):
        if vis_surface is None:
            raise ValueError("rain given as a variable name needs vis_surface.")
        rain = (times, surface_series(vis_surface, rain, col_ind))

    has_series = surface is not None or rain is not None
    if figsize is None:
        figsize = (10, 4) if mesh else (8, 4)
    # the time series is about as wide as the profile (its twin rain axis
    # labels take room on the right, so give it a little extra)
    ratios = ([0.35] if mesh else []) + [1] + ([1.15] if has_series else [])
    if not has_series:
        figsize = (figsize[0] * (0.6 if mesh else 0.45), figsize[1])
    fig, axes = plt.subplots(1, len(ratios), figsize=figsize, squeeze=False,
                             gridspec_kw={"width_ratios": ratios})
    axes = list(axes[0])
    axm = axes.pop(0) if mesh else None
    ax = axes.pop(0)
    axt = axes.pop(0) if has_series else None

    ax.plot(values[0], z, color="0.75", lw=1, label="initial")
    (profile,) = ax.plot(values[step], z, color="tab:blue", lw=2,
                         label="current")
    vlim = tuple(xlim) if xlim is not None else _limits(values)
    ax.set_xlim(vlim)
    half_dz = 0.5 * abs(z[1] - z[0]) if len(z) > 1 else 0.5
    ax.set_ylim(zlim if zlim is not None
                else (z.min() - half_dz, z.max() + half_dz))
    ax.set_xlabel(xlabel or var)
    ax.legend(loc="lower left", fontsize=8, frameon=False)

    cells = None
    if axm is not None:
        axm.sharey(ax)
        cells = axm.pcolormesh(np.array([0.0, 1.0]), _cell_faces(z),
                               values[step][:, None], cmap=cmap,
                               vmin=vlim[0], vmax=vlim[1],
                               # translucent edges: with ~100 cells a solid
                               # 1-px line would hide the colours
                               edgecolors=(1, 1, 1, 0.4), linewidth=0.3,
                               snap=False)
        axm.set_xticks([])
        axm.set_ylabel("z [m]")
        ax.tick_params(labelleft=False)
        fig.colorbar(cells, ax=axm, label=xlabel or var)
    else:
        ax.set_ylabel("z [m]")

    marker = None
    progress = []        # solid "up to now" lines, with their full data
    progress_data = []
    if axt is not None:
        t_now = times[step]
        if surface is not None:
            if progressive:
                axt.plot(times, surface, color="0.8", lw=1.2)
                (line,) = axt.plot(*_upto(times, surface, t_now), color="k",
                                   lw=1.5, label=surface_var)
                progress.append(line)
                progress_data.append((times, surface, False))
            else:
                axt.plot(times, surface, color="k", lw=1.5, label=surface_var)
            axt.set_ylabel(f"{surface_var} [m]")
        axt.set_xlim(times.min(), times.max())
        axt.set_xlabel(f"time [{time_unit}]")
        if rain is not None:
            axr = axt.twinx()
            rain_t, rain_q = np.asarray(rain[0]), np.asarray(rain[1])
            style = dict(color="tab:blue", lw=1.2, drawstyle="steps-post")
            if progressive:
                axr.plot(rain_t, rain_q, alpha=0.3, **style)
                (line,) = axr.plot(*_upto(rain_t, rain_q, t_now, steps=True),
                                   label="rain", **style)
                progress.append(line)
                progress_data.append((rain_t, rain_q, True))
            else:
                axr.plot(rain_t, rain_q, label="rain", **style)
            axr.set_ylabel("rain [m/s]", color="tab:blue")
            axr.tick_params(axis="y", colors="tab:blue")
        marker = axt.axvline(t_now, color="tab:red", lw=1.5)

    title = fig.suptitle(_title(times[step], time_unit))
    fig.tight_layout()
    artists = {"profile": profile, "marker": marker, "title": title,
               "mesh": cells, "progress": progress,
               "progress_data": progress_data,
               "values": values, "times": times, "time_unit": time_unit}
    return fig, artists


def _upto(x, y, t, steps=False):
    """The part of the series (x, y) up to time ``t``.

    For a step series (value holds until the next x), the last value is
    carried on to ``t`` so the solid line ends at the current time.
    """
    keep = x <= t
    x_now, y_now = x[keep], y[keep]
    if steps and len(x_now) and x_now[-1] < t:
        x_now, y_now = np.append(x_now, t), np.append(y_now, y_now[-1])
    return x_now, y_now


def _title(t, time_unit):
    return f"t = {t:.2f} {time_unit}"


def update_column(artists, step):
    """Move the profile, mesh colours, time marker and title to ``step``."""
    artists["profile"].set_xdata(artists["values"][step])
    if artists.get("mesh") is not None:
        artists["mesh"].set_array(artists["values"][step][:, None])
    t = artists["times"][step]
    for line, (x, y, steps) in zip(artists.get("progress", []),
                                   artists.get("progress_data", [])):
        line.set_data(*_upto(x, y, t, steps))
    if artists["marker"] is not None:
        artists["marker"].set_xdata([t, t])
    artists["title"].set_text(_title(t, artists["time_unit"]))


def interactive_column(vis, vis_surface=None, **kwargs):
    """Show the column profile with a time slider (for Jupyter / VS Code).

    Takes the same keyword arguments as ``draw_column``.  Drag the slider to
    move through the output times; the profile, the time marker and the title
    follow.

    Example (06 1D column notebook)::

        vis = ats_xdmf.VisFile("runs/baseline", output_time_unit="d")
        vis.loadMesh(columnar=True)
        vis_surf = ats_xdmf.VisFile("runs/baseline", domain="surface",
                                    output_time_unit="d")
        fig, slider = interactive_column(vis, vis_surf,
                                         xlabel="saturation [-]")

    Returns
    -------
    fig : matplotlib.figure.Figure
    slider : ipywidgets.IntSlider
    """
    try:
        import ipywidgets as widgets
        from IPython import get_ipython
        from IPython.display import display
    except ImportError:
        raise ImportError("interactive_column needs ipywidgets: "
                          "pip install ipywidgets") from None

    fig, artists = draw_column(vis, vis_surface, **kwargs)
    # With the inline backend a shown figure does not redraw itself, so the
    # figure is shown inside an Output widget and re-shown on each change.
    plt.close(fig)
    out = widgets.Output()
    slider = widgets.IntSlider(min=0, max=len(artists["times"]) - 1,
                               value=kwargs.get("step", 0), description="step",
                               continuous_update=True)

    def _show():
        with out:
            out.clear_output(wait=True)
            display(fig)

    def _on_change(change):
        update_column(artists, change["new"])
        _show()

    slider.observe(_on_change, names="value")
    if get_ipython() is not None:
        _show()
        display(widgets.VBox([slider, out]))
    return fig, slider
