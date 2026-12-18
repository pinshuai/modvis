"""Interactive views of ATS output for notebooks.

``interactive_column`` shows a subsurface variable (e.g. saturation) against
elevation for one column, with a time slider and a linked time series of
ponded depth (and rain, if given).  The drawing is plain matplotlib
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


def _limits(values):
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    pad = 0.05 * (hi - lo) if hi > lo else 0.05
    return lo - pad, hi + pad


def _time_unit(vis):
    return (getattr(vis, "output_time_unit", None)
            or getattr(vis, "return_time_unit", None) or "d")


def draw_column(vis, vis_surface=None, var="saturation_liquid", col_ind=0,
                surface_var="surface-ponded_depth", rain=None, xlim=None,
                xlabel=None, time_unit=None, step=0, figsize=(10, 4)):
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
    figsize : (float, float)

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
    if has_series:
        fig, (ax, axt) = plt.subplots(1, 2, figsize=figsize,
                                      gridspec_kw={"width_ratios": [1, 1.6]})
    else:
        fig, ax = plt.subplots(1, 1, figsize=(figsize[0] * 0.45, figsize[1]))
        axt = None

    ax.plot(values[0], z, color="0.75", lw=1, label="initial")
    (profile,) = ax.plot(values[step], z, color="tab:blue", lw=2,
                         label="current")
    ax.set_xlim(xlim if xlim is not None else _limits(values))
    half_dz = 0.5 * abs(z[1] - z[0]) if len(z) > 1 else 0.5
    ax.set_ylim(z.min() - half_dz, z.max() + half_dz)
    ax.set_xlabel(xlabel or var)
    ax.set_ylabel("z [m]")
    ax.legend(loc="lower left", fontsize=8, frameon=False)

    marker = None
    if axt is not None:
        if surface is not None:
            axt.plot(times, surface, color="k", lw=1.5, label=surface_var)
            axt.set_ylabel(f"{surface_var} [m]")
        axt.set_xlim(times.min(), times.max())
        axt.set_xlabel(f"time [{time_unit}]")
        if rain is not None:
            axr = axt.twinx()
            axr.plot(np.asarray(rain[0]), np.asarray(rain[1]), color="tab:blue",
                     lw=1.2, drawstyle="steps-post", label="rain")
            axr.set_ylabel("rain [m/s]", color="tab:blue")
            axr.tick_params(axis="y", colors="tab:blue")
        marker = axt.axvline(times[step], color="tab:red", lw=1.5)

    title = fig.suptitle(_title(times[step], time_unit))
    fig.tight_layout()
    artists = {"profile": profile, "marker": marker, "title": title,
               "values": values, "times": times, "time_unit": time_unit}
    return fig, artists


def _title(t, time_unit):
    return f"t = {t:.2f} {time_unit}"


def update_column(artists, step):
    """Move the profile line, time marker and title to output ``step``."""
    artists["profile"].set_xdata(artists["values"][step])
    t = artists["times"][step]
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
