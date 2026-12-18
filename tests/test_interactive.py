"""Tests for modvis.interactive (column viewer)."""

import unittest
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


class FakeVis:
    """Stand-in for ats_xdmf.VisFile after loadMesh(columnar=True).

    Shapes match the real class: with one column, structuredOrdering drops
    the column axis, so centroids is (n_z, 3) and getArray is (n_t, n_z);
    with several columns they are (n_col, n_z, 3) and (n_t, n_col, n_z).
    columnar=False mimics loadMesh() without ordering (map is None).
    """

    def __init__(self, n_t=5, n_z=4, data=None, columnar=True, n_col=1):
        self.times = np.linspace(0, 2, n_t)
        z = np.arange(n_z) + 0.5
        xyz = np.stack([np.zeros(n_z), np.zeros(n_z), z], -1)
        sat = np.linspace(0.7, 1.0, n_t * n_z).reshape(n_t, n_z)
        if columnar and n_col > 1:
            self.centroids = np.stack([xyz + [i, 0, 0] for i in range(n_col)])
            sat = np.stack([sat + 0.01 * i for i in range(n_col)], axis=1)
            self.map = np.arange(n_col * n_z).reshape(n_col, n_z)
        else:
            self.centroids = xyz
            self.map = np.arange(n_z) if columnar else None
        self._d = data if data is not None else {"saturation_liquid": sat}

    def getArray(self, name):
        if name not in self._d:
            raise RuntimeError(f"Variable: {name} is not found")
        return self._d[name]


class FakeSurf:
    """Surface VisFile stand-in with one cell, no mesh loaded."""

    def __init__(self, n_t=5):
        self.times = np.linspace(0, 2, n_t)
        self._d = {"surface-ponded_depth": np.arange(float(n_t)).reshape(n_t, 1)}

    def getArray(self, name):
        if name not in self._d:
            raise RuntimeError(f"Variable: {name} is not found")
        return self._d[name]


class TestColumnCore(unittest.TestCase):

    def tearDown(self):
        plt.close("all")

    def test_column_profile_shapes(self):
        from modvis.interactive import column_profile
        z, values = column_profile(FakeVis())
        self.assertEqual(z.shape, (4,))
        self.assertEqual(values.shape, (5, 4))

    def test_draw_two_panels_with_surface(self):
        from modvis.interactive import draw_column
        fig, artists = draw_column(FakeVis(), FakeSurf())
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(artists["marker"].get_xdata()[0], 0.0)

    def test_update_moves_profile_and_marker(self):
        from modvis.interactive import draw_column, update_column
        vis = FakeVis()
        fig, artists = draw_column(vis, FakeSurf())
        update_column(artists, 3)
        values = vis.getArray("saturation_liquid")
        np.testing.assert_allclose(artists["profile"].get_xdata(), values[3])
        self.assertEqual(artists["marker"].get_xdata()[0], vis.times[3])
        title = artists["title"].get_text()
        self.assertIn("t = 1.5", title)
        self.assertIn("d", title)

    def test_xlim_fixed_over_run(self):
        from modvis.interactive import draw_column, update_column
        vis = FakeVis()
        fig, artists = draw_column(vis, FakeSurf())
        before = fig.axes[0].get_xlim()
        update_column(artists, 4)
        self.assertEqual(fig.axes[0].get_xlim(), before)
        values = vis.getArray("saturation_liquid")
        self.assertLessEqual(before[0], values.min())
        self.assertGreaterEqual(before[1], values.max())

    def test_rain_tuple_adds_twin_axis(self):
        from modvis.interactive import draw_column
        rain = (np.array([0, 0.5, 2]), np.array([3e-6, 0, 0]))
        fig, artists = draw_column(FakeVis(), FakeSurf(), rain=rain)
        self.assertEqual(len(fig.axes), 3)

    def test_not_columnar_raises(self):
        from modvis.interactive import draw_column
        with self.assertRaises(ValueError) as cm:
            draw_column(FakeVis(columnar=False))
        self.assertIn("columnar=True", str(cm.exception))

    def test_surface_length_mismatch_raises(self):
        from modvis.interactive import draw_column
        with self.assertRaises(ValueError) as cm:
            draw_column(FakeVis(n_t=5), FakeSurf(n_t=4))
        self.assertIn("5", str(cm.exception))
        self.assertIn("4", str(cm.exception))

    def test_constant_variable_pads_xlim(self):
        from modvis.interactive import draw_column
        data = {"saturation_liquid": np.ones((5, 4))}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, artists = draw_column(FakeVis(data=data))
        xlim = fig.axes[0].get_xlim()
        self.assertLess(xlim[0], 1.0)
        self.assertGreater(xlim[1], 1.0)
        self.assertFalse([w for w in caught if issubclass(w.category, UserWarning)])

    def test_profile_only_when_no_surface(self):
        from modvis.interactive import draw_column, update_column
        fig, artists = draw_column(FakeVis())
        self.assertEqual(len(fig.axes), 1)
        self.assertIsNone(artists["marker"])
        update_column(artists, 2)

    def test_col_ind_out_of_range(self):
        from modvis.interactive import draw_column
        with self.assertRaises(IndexError) as cm:
            draw_column(FakeVis(), col_ind=3)
        self.assertIn("1 column", str(cm.exception))

    def test_multi_column_picks_col_ind(self):
        from modvis.interactive import column_profile
        vis = FakeVis(n_col=3)
        z, values = column_profile(vis, col_ind=2)
        self.assertEqual(values.shape, (5, 4))
        np.testing.assert_allclose(values, vis.getArray("saturation_liquid")[:, 2, :])

    def test_no_mesh_loaded_raises(self):
        from modvis.interactive import draw_column
        vis = FakeVis()
        del vis.centroids
        with self.assertRaises(ValueError) as cm:
            draw_column(vis)
        self.assertIn("columnar=True", str(cm.exception))


class TestSlider(unittest.TestCase):

    def tearDown(self):
        plt.close("all")

    def test_slider_range_and_update(self):
        from modvis.interactive import interactive_column
        vis = FakeVis()
        fig, slider = interactive_column(vis, FakeSurf())
        self.assertEqual(slider.max, 4)
        slider.value = 2
        values = vis.getArray("saturation_liquid")
        np.testing.assert_allclose(fig.axes[0].lines[1].get_xdata(), values[2])

    def test_missing_ipywidgets_message(self):
        import importlib
        import sys
        from unittest import mock
        import modvis.interactive as mi
        with mock.patch.dict(sys.modules, {"ipywidgets": None}):
            importlib.reload(mi)
            with self.assertRaises(ImportError) as cm:
                mi.interactive_column(FakeVis(), FakeSurf())
        importlib.reload(mi)
        self.assertIn("pip install ipywidgets", str(cm.exception))


class TestMeshPanel(unittest.TestCase):

    def tearDown(self):
        plt.close("all")

    def test_mesh_off_by_default(self):
        from modvis.interactive import draw_column
        fig, artists = draw_column(FakeVis(), FakeSurf())
        self.assertEqual(len(fig.axes), 2)
        self.assertIsNone(artists["mesh"])
        np.testing.assert_allclose(fig.get_size_inches(), (8, 4))

    def test_mesh_adds_panel_and_colorbar(self):
        from modvis.interactive import draw_column
        vis = FakeVis()
        fig, artists = draw_column(vis, FakeSurf(), mesh=True)
        self.assertEqual(len(fig.axes), 4)
        np.testing.assert_allclose(fig.get_size_inches(), (10, 4))
        values = vis.getArray("saturation_liquid")
        np.testing.assert_allclose(np.ravel(artists["mesh"].get_array()),
                                   values[0])

    def test_mesh_colour_range_matches_xlim(self):
        from modvis.interactive import draw_column
        fig, artists = draw_column(FakeVis(), FakeSurf(), mesh=True,
                                   xlim=(0.5, 1.0))
        self.assertEqual(artists["mesh"].get_clim(), (0.5, 1.0))
        plt.close("all")
        fig, artists = draw_column(FakeVis(), FakeSurf(), mesh=True)
        profile_ax = artists["profile"].axes
        np.testing.assert_allclose(artists["mesh"].get_clim(),
                                   profile_ax.get_xlim())

    def test_mesh_update_recolours(self):
        from modvis.interactive import draw_column, update_column
        vis = FakeVis()
        fig, artists = draw_column(vis, FakeSurf(), mesh=True)
        update_column(artists, 3)
        values = vis.getArray("saturation_liquid")
        np.testing.assert_allclose(np.ravel(artists["mesh"].get_array()),
                                   values[3])

    def test_mesh_shares_y_and_faces(self):
        from modvis.interactive import draw_column, _cell_faces
        fig, artists = draw_column(FakeVis(), FakeSurf(), mesh=True)
        np.testing.assert_allclose(artists["mesh"].axes.get_ylim(),
                                   artists["profile"].axes.get_ylim())
        np.testing.assert_allclose(_cell_faces(np.array([0.5, 1.5, 2.5, 3.5])),
                                   [0, 1, 2, 3, 4])
        np.testing.assert_allclose(_cell_faces(np.array([3.5, 2.5, 1.5, 0.5])),
                                   [4, 3, 2, 1, 0])
        np.testing.assert_allclose(_cell_faces(np.array([2.0])), [1.5, 2.5])

    def test_mesh_without_series(self):
        from modvis.interactive import draw_column
        fig, artists = draw_column(FakeVis(), mesh=True)
        self.assertEqual(len(fig.axes), 3)

    def test_mesh_constant_variable(self):
        from modvis.interactive import draw_column
        vis = FakeVis(data={"saturation_liquid": np.ones((5, 4))})
        fig, artists = draw_column(vis, mesh=True)
        lo, hi = artists["mesh"].get_clim()
        self.assertLess(lo, hi)

    def test_mesh_colorbar_label(self):
        from modvis.interactive import draw_column
        fig, artists = draw_column(FakeVis(), FakeSurf(), mesh=True,
                                   xlabel="saturation [-]")
        cbar = artists["mesh"].colorbar
        self.assertEqual(cbar.ax.get_ylabel(), "saturation [-]")

    def test_mesh_hides_x_ticks(self):
        from modvis.interactive import draw_column
        fig, artists = draw_column(FakeVis(), FakeSurf(), mesh=True)
        self.assertEqual(len(artists["mesh"].axes.get_xticks()), 0)


class TestZlim(unittest.TestCase):

    def tearDown(self):
        plt.close("all")

    def test_zlim_zooms_mesh_and_profile(self):
        from modvis.interactive import draw_column
        fig, artists = draw_column(FakeVis(), FakeSurf(), mesh=True,
                                   zlim=(2, 4))
        self.assertEqual(artists["profile"].axes.get_ylim(), (2, 4))
        self.assertEqual(artists["mesh"].axes.get_ylim(), (2, 4))

    def test_zlim_without_mesh(self):
        from modvis.interactive import draw_column
        fig, artists = draw_column(FakeVis(), FakeSurf(), zlim=(1, 3))
        self.assertEqual(artists["profile"].axes.get_ylim(), (1, 3))

    def test_zlim_keeps_whole_run_colours(self):
        from modvis.interactive import draw_column
        fig, a1 = draw_column(FakeVis(), mesh=True)
        clim = a1["mesh"].get_clim()
        fig, a2 = draw_column(FakeVis(), mesh=True, zlim=(3, 4))
        self.assertEqual(a2["mesh"].get_clim(), clim)


def _width(ax):
    return ax.get_window_extent().width


class TestProgressiveSeries(unittest.TestCase):

    def tearDown(self):
        plt.close("all")

    def test_series_width_matches_profile(self):
        from modvis.interactive import draw_column
        for mesh in (False, True):
            fig, artists = draw_column(FakeVis(), FakeSurf(), mesh=mesh,
                                       rain=(np.array([0, 1, 2]),
                                             np.array([3e-6, 0, 0])))
            fig.canvas.draw()
            w_profile = _width(artists["profile"].axes)
            w_series = _width(artists["marker"].axes)
            self.assertAlmostEqual(w_series / w_profile, 1, delta=0.15)
            plt.close(fig)

    def test_progressive_off_by_default(self):
        from modvis.interactive import draw_column
        fig, artists = draw_column(FakeVis(), FakeSurf())
        self.assertEqual(len(artists["marker"].axes.lines), 2)  # series + marker
        self.assertEqual(artists["progress"], [])

    def test_progressive_draws_faint_full_and_solid_to_now(self):
        from modvis.interactive import draw_column
        vis, surf = FakeVis(), FakeSurf()
        fig, artists = draw_column(vis, surf, progressive=True, step=2)
        ax = artists["marker"].axes
        full = [l for l in ax.lines if len(l.get_xdata()) == len(vis.times)]
        self.assertEqual(len(full), 1)
        solid = artists["progress"][0]
        np.testing.assert_allclose(solid.get_xdata(), vis.times[:3])
        np.testing.assert_allclose(solid.get_ydata(),
                                   surf.getArray("surface-ponded_depth")[:3, 0])

    def test_progressive_update_grows_curve(self):
        from modvis.interactive import draw_column, update_column
        vis = FakeVis()
        fig, artists = draw_column(vis, FakeSurf(), progressive=True)
        update_column(artists, 4)
        np.testing.assert_allclose(artists["progress"][0].get_xdata(),
                                   vis.times[:5])

    def test_progressive_rain_ends_at_current_time(self):
        from modvis.interactive import draw_column
        vis = FakeVis()          # times 0, 0.5, 1, 1.5, 2
        rain = (np.array([0.0, 1.2, 2.0]), np.array([3.0, 0.0, 0.0]))
        fig, artists = draw_column(vis, FakeSurf(), rain=rain,
                                   progressive=True, step=3)   # t = 1.5
        solid_rain = artists["progress"][1]
        np.testing.assert_allclose(solid_rain.get_xdata(), [0.0, 1.2, 1.5])
        np.testing.assert_allclose(solid_rain.get_ydata(), [3.0, 0.0, 0.0])
        fig, artists = draw_column(vis, FakeSurf(), rain=rain,
                                   progressive=True, step=1)   # t = 0.5
        np.testing.assert_allclose(artists["progress"][1].get_xdata(),
                                   [0.0, 0.5])
        np.testing.assert_allclose(artists["progress"][1].get_ydata(),
                                   [3.0, 3.0])

    def test_progressive_axes_fixed_to_whole_run(self):
        from modvis.interactive import draw_column, update_column
        vis = FakeVis()
        fig, artists = draw_column(vis, FakeSurf(), progressive=True)
        ax = artists["marker"].axes
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        update_column(artists, 4)
        self.assertEqual(ax.get_xlim(), xlim)
        self.assertEqual(ax.get_ylim(), ylim)
        self.assertGreaterEqual(ylim[1], 4.0)   # whole-run max ponded depth


if __name__ == "__main__":
    unittest.main()
