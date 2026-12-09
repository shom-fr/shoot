"""Tests for the SOFAR acoustic diagnostics: shoot.sofar and shoot.hydrology.Field2D

The synthetic eddies are circles on a regular 0.05° grid around 40°N. The grid points are
labelled by zone with a "tracer" field, so that the selected points and the expected acoustic
impact can be checked exactly:

- ``11``: inside the maximum velocity contour of eddy A, ``12``: between its maximum velocity
  and boundary contours;
- ``21`` and ``22``: the same zones for eddy B, and so on;
- ``0``: outside every boundary contour.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from shoot.grid import Grid2D
from shoot.hydrology import Field2D, has_acoustic_impact
from shoot.sofar import SOFAREddy, acoustic_points_sofar

EARTH_RADIUS = 6371e3

# Regular grid: 0.05° (about 4.3 km x 5.6 km), 80 x 60 points
LON = 3.0 + np.arange(80) * 0.05
LAT = 38.5 + np.arange(60) * 0.05

# Radii are chosen so that no grid point is closer than 150 m to a contour (see zones)

# Eddy A: centre slightly off a grid node, so the nearest node is unambiguous
A_LON, A_LAT = 5.0 + 0.004, 40.0 + 0.003
A_INDEX = (30, 40)  # (i, j) of the nearest node
A_RV, A_RB = 19.5e3, 29.7e3

# Eddy B: east of A, with its boundary within the search box of A
B_RV, B_RB = 15.5e3, 21e3


# %% Synthetic eddies and fields


def _east(lon, lat, distance):
    """Longitude at a distance to the east, in meters"""
    return lon + np.degrees(distance / (EARTH_RADIUS * np.cos(np.radians(lat))))


B_LON, B_LAT = _east(A_LON, A_LAT, 50e3), A_LAT


def _distance(lon, lat, lon0, lat0):
    """Local flat distance in meters, consistent with :func:`_circle`"""
    dx = EARTH_RADIUS * np.radians(lon - lon0) * np.cos(np.radians(lat0))
    dy = EARTH_RADIUS * np.radians(lat - lat0)
    return np.hypot(dx, dy)


def _circle(lon0, lat0, radius, n=200):
    """Polygon of a circle of radius in meters"""
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    lon = lon0 + np.degrees(radius * np.cos(theta) / (EARTH_RADIUS * np.cos(np.radians(lat0))))
    lat = lat0 + np.degrees(radius * np.sin(theta) / EARTH_RADIUS)
    return lon, lat


def make_eddy(lon, lat, rv, rb, form="detected"):
    """Circular eddy with the attributes read by Field2D

    form is "detected" (contour objects, as detected eddies) or "reconstructed" (contour
    arrays, as eddies read from a netcdf file by the CLI).
    """
    xv, yv = _circle(lon, lat, rv)
    xb, yb = _circle(lon, lat, rb)
    if form == "detected":
        return SimpleNamespace(
            lon=lon,
            lat=lat,
            vmax_contour=SimpleNamespace(lon=xv, lat=yv, radius=rv),
            boundary_contour=SimpleNamespace(lon=xb, lat=yb, radius=rb),
        )
    return SimpleNamespace(lon=lon, lat=lat, x_vmax=xv, y_vmax=yv, x_eff=xb, y_eff=yb, eff_radius=rb)


def make_eddies(*specs, form="detected"):
    """Collection of eddies from (lon, lat, rv, rb) tuples"""
    return SimpleNamespace(eddies=[make_eddy(*spec, form=form) for spec in specs])


def zones(specs, lon=LON, lat=LAT):
    """Zone of each grid point: 10 * (k + 1) + 1 in the core of eddy k, + 2 in its ring, 0 outside

    Checks that no grid point is closer than 100 m to a contour, where the polygon and the
    circle could disagree.
    """
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    zone = np.zeros(lon2d.shape, dtype=int)
    for k, (lon0, lat0, rv, rb) in enumerate(specs):
        d = _distance(lon2d, lat2d, lon0, lat0)
        assert np.abs(d - rv).min() > 100 and np.abs(d - rb).min() > 100, "grid point on a contour"
        zone[d < rb] = 10 * (k + 1) + 2
        zone[d < rv] = 10 * (k + 1) + 1
    return zone


def make_dataset(variables, lon=LON, lat=LAT, layout="1d"):
    """SOFAR-like dataset from 2D arrays on the (lat, lon) grid

    layout is "1d" (1D coordinates) or "2d" (2D coordinates on dims y, x).
    """
    attrs_lon = {"standard_name": "longitude"}
    attrs_lat = {"standard_name": "latitude"}
    if layout == "1d":
        dims = ("lat", "lon")
        coords = {"lon": ("lon", lon, attrs_lon), "lat": ("lat", lat, attrs_lat)}
    else:
        dims = ("y", "x")
        lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
        coords = {"lon": (dims, lon2d, attrs_lon), "lat": (dims, lat2d, attrs_lat)}
    return xr.Dataset({name: (dims, values) for name, values in variables.items()}, coords=coords)


SPEC_A = (A_LON, A_LAT, A_RV, A_RB)
SPEC_B = (B_LON, B_LAT, B_RV, B_RB)


@pytest.fixture
def zone_ab():
    """Zones of eddies A and B"""
    return zones([SPEC_A, SPEC_B])


@pytest.fixture
def ds_ab(zone_ab):
    """Dataset whose "zone" variable labels the grid points"""
    return make_dataset({"zone": zone_ab})


def selected_zones(field, which):
    """Zones of the points selected inside or outside the eddy"""
    ds = field.ds_inside if which == "inside" else field.ds_outside
    return ds.zone.values


# %% Level 1: SOFAREddy alone


def fake_field(inside, outside):
    """Stand-in for Field2D with given inside and outside profiles"""

    def dataset(values):
        return xr.Dataset({name: ("nb_profil", np.asarray(v, dtype="f8")) for name, v in values.items()})

    return SimpleNamespace(ds_inside=dataset(inside), ds_outside=dataset(outside))


class TestSOFAREddyDistance:
    """Relative distance between inside and outside values"""

    @pytest.mark.parametrize(
        "e1, e2, expected",
        [
            (np.nan, np.nan, 0),  # parameter absent inside and outside
            (np.nan, 50.0, 1),  # parameter destroyed by the eddy
            (100.0, np.nan, 1),  # parameter created by the eddy
            (0.0, 0.0, 0),
            (100.0, 100.0, 0),
            (100.0, 50.0, 2 / 3),
            (50.0, 100.0, 2 / 3),
        ],
    )
    def test_distance(self, e1, e2, expected):
        assert SOFAREddy._distance(e1, e2) == pytest.approx(expected)


class TestSOFAREddyMean:
    """Mean of the profiles, NaN when half or more of them are missing"""

    @pytest.mark.parametrize(
        "values, expected",
        [
            ([1.0, 2.0, 3.0], 2.0),
            ([1.0, 2.0, np.nan], 1.5),  # 1/3 missing: mean of the valid values
            ([1.0, np.nan], np.nan),  # exactly 1/2 missing
            ([np.nan, np.nan, 1.0], np.nan),
            ([], np.nan),  # no profile
        ],
    )
    def test_inside_mean(self, values, expected):
        acous = SOFAREddy(fake_field({"z_sld": values}, {"z_sld": [1.0]}))
        result = float(acous.ecs_inside)
        if np.isnan(expected):
            assert np.isnan(result)
        else:
            assert result == pytest.approx(expected)

    def test_outside_mean(self):
        acous = SOFAREddy(fake_field({"z_max_ops": [1.0]}, {"z_max_ops": [10.0, 20.0, np.nan]}))
        assert float(acous.imaxops_outside) == pytest.approx(15.0)


class TestSOFAREddyImpact:
    """The acoustic impact sums the surface duct, operational minimum and maximum terms"""

    @staticmethod
    def _profiles(sld, min_ops, max_ops, min_global, max_global):
        return {
            "z_sld": [sld, sld],
            "z_min_ops": [min_ops, min_ops],
            "z_max_ops": [max_ops, max_ops],
            "z_min_global": [min_global, min_global],
            "z_max_global": [max_global, max_global],
        }

    def test_impact_terms(self):
        """Each of the three terms contributes, the global extrema do not"""
        inside = self._profiles(100.0, 300.0, 400.0, 1.0, 1.0)
        outside = self._profiles(50.0, 300.0, 200.0, 1000.0, 1000.0)
        acous = SOFAREddy(fake_field(inside, outside))
        assert float(acous.acoustic_impact) == pytest.approx(2 / 3 + 0 + 2 / 3)

    def test_no_impact(self):
        """Same values inside and outside give no impact, whatever the global extrema"""
        inside = self._profiles(100.0, 300.0, 400.0, 1.0, 1.0)
        outside = self._profiles(100.0, 300.0, 400.0, 1000.0, 1000.0)
        assert float(SOFAREddy(fake_field(inside, outside)).acoustic_impact) == 0

    def test_missing_parameter(self):
        """A parameter missing inside only counts 1, missing everywhere counts 0"""
        inside = self._profiles(np.nan, np.nan, 400.0, 1.0, 1.0)
        outside = self._profiles(50.0, np.nan, 400.0, 1.0, 1.0)
        assert float(SOFAREddy(fake_field(inside, outside)).acoustic_impact) == pytest.approx(1)


# %% Level 3: Field2D point selection


class TestField2D:
    """Selection of the grid points inside and outside an eddy"""

    def test_nearest_grid_point(self, ds_ab):
        eddies = make_eddies(SPEC_A, SPEC_B)
        field = Field2D(eddies.eddies[0], eddies, ds_ab)
        assert (field._i, field._j) == A_INDEX

    def test_inside_points(self, ds_ab, zone_ab):
        """All the points of the core of A are selected, and only them"""
        eddies = make_eddies(SPEC_A, SPEC_B)
        field = Field2D(eddies.eddies[0], eddies, ds_ab)
        selected = selected_zones(field, "inside")
        assert set(selected) == {11}
        # The search box is sampled at every grid point and contains the whole core
        assert len(selected) == (zone_ab == 11).sum()

    def test_outside_points_exclude_all_eddies(self, ds_ab):
        """Outside points are outside A and outside its neighbour B"""
        eddies = make_eddies(SPEC_A, SPEC_B)
        field = Field2D(eddies.eddies[0], eddies, ds_ab)

        # The test is meaningful: the search box of A contains points of B
        x, y = field._xy(field._r)
        assert {21, 22} & set(ds_ab.zone.values[y, x])

        selected = selected_zones(field, "outside")
        assert len(selected) > 0
        assert set(selected) == {0}

    def test_neighbour_inside_points(self, ds_ab):
        """The inside points of B are in its own core"""
        eddies = make_eddies(SPEC_A, SPEC_B)
        field = Field2D(eddies.eddies[1], eddies, ds_ab)
        assert set(selected_zones(field, "inside")) == {21}
        assert set(selected_zones(field, "outside")) == {0}

    def test_eddy_at_domain_border(self):
        """The search box is truncated at the border of the domain"""
        spec = (LON[0] + 0.004, A_LAT, 19.4e3, 29e3)
        ds = make_dataset({"zone": zones([spec])})
        eddies = make_eddies(spec)
        field = Field2D(eddies.eddies[0], eddies, ds)
        assert field._j == 0
        x_in, _ = field._xy_inside
        x_out, _ = field._xy_outside
        assert min(x_in) >= 0 and min(x_out) >= 0
        assert set(selected_zones(field, "inside")) == {11}
        assert set(selected_zones(field, "outside")) == {0}

    def test_search_box_grows_when_covered(self):
        """A small eddy inside the boundary of a large one finds outside points further away"""
        big = (A_LON, A_LAT, 29.7e3, 41e3)
        small = (_east(A_LON, A_LAT, 5e3), A_LAT, 4.3e3, 8.5e3)
        ds = make_dataset({"zone": zones([big, small])})
        eddies = make_eddies(big, small)
        field = Field2D(eddies.eddies[1], eddies, ds)

        # At the initial search radius, every candidate point is inside an eddy
        x, y = field._xy(field._r)
        assert not np.any(ds.zone.values[y, x] == 0)

        selected = selected_zones(field, "outside")
        assert len(selected) > 0
        assert set(selected) == {0}

    def test_detected_and_reconstructed_eddies(self, ds_ab):
        """Contour objects and contour arrays select the same points"""
        results = []
        for form in ("detected", "reconstructed"):
            eddies = make_eddies(SPEC_A, SPEC_B, form=form)
            field = Field2D(eddies.eddies[0], eddies, ds_ab)
            results.append((field._xy_inside, field._xy_outside))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])

    def test_shared_grid(self, ds_ab):
        """A grid passed to Field2D gives the same points as the grid it builds"""
        eddies = make_eddies(SPEC_A, SPEC_B)
        own = Field2D(eddies.eddies[0], eddies, ds_ab)
        shared = Field2D(eddies.eddies[0], eddies, ds_ab, grid=Grid2D(ds_ab))
        np.testing.assert_array_equal(own._xy_inside, shared._xy_inside)
        np.testing.assert_array_equal(own._xy_outside, shared._xy_outside)

    def test_1d_and_2d_coordinates(self, zone_ab):
        """1D and 2D coordinates select the same points"""
        eddies = make_eddies(SPEC_A, SPEC_B)
        results = []
        for layout in ("1d", "2d"):
            ds = make_dataset({"zone": zone_ab}, layout=layout)
            field = Field2D(eddies.eddies[0], eddies, ds)
            results.append((field._xy_inside, field._xy_outside))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])

    def test_grid_of_another_dataset(self, ds_ab):
        """A grid built on a dataset of another size is rejected"""
        eddies = make_eddies(SPEC_A, SPEC_B)
        grid = Grid2D(ds_ab.isel(lon=slice(0, 50)))
        with pytest.raises(ValueError, match="incompatible"):
            Field2D(eddies.eddies[0], eddies, ds_ab, grid=grid)


# %% Level 4: acoustic_points_sofar


def sofar_dataset(zone, layout="1d"):
    """SOFAR features constant by zone

    ===========  =============  ==========  ==========  =======
    Variable     Core of A      Ring of A   Eddy B      Outside
    ===========  =============  ==========  ==========  =======
    z_sld        100            75          1000        50
    z_min_ops    300            300         300         300
    z_max_ops    NaN (absent)   400         400         400
    ===========  =============  ==========  ==========  =======

    The global extrema are random: they must not change the impact.
    """
    rng = np.random.default_rng(0)
    z_sld = np.select([zone == 11, zone == 12, zone >= 20], [100.0, 75.0, 1000.0], 50.0)
    z_max_ops = np.where(zone == 11, np.nan, 400.0)
    return make_dataset(
        {
            "z_sld": z_sld,
            "z_min_ops": np.full(zone.shape, 300.0),
            "z_max_ops": z_max_ops,
            "z_min_global": rng.uniform(0, 1000, zone.shape),
            "z_max_global": rng.uniform(0, 1000, zone.shape),
        },
        layout=layout,
    )


# Expected impacts: surface duct + operational minimum + operational maximum terms
IMPACT_A = (100 - 50) / 75 + 0 + 1
IMPACT_B = (1000 - 50) / 525 + 0 + 0


class TestAcousticPointsSofar:
    """Acoustic impact of all eddies, compared with the values computed by hand"""

    def test_single_eddy(self):
        zone = zones([SPEC_A])
        eddies = make_eddies(SPEC_A)
        acoustic_points_sofar(eddies, sofar_dataset(zone))
        assert float(eddies.eddies[0].acoustic_impact) == pytest.approx(IMPACT_A)

    def test_two_eddies(self, zone_ab):
        """The neighbour does not change the impact of A"""
        eddies = make_eddies(SPEC_A, SPEC_B)
        acoustic_points_sofar(eddies, sofar_dataset(zone_ab))
        impacts = [float(e.acoustic_impact) for e in eddies.eddies]
        assert impacts == pytest.approx([IMPACT_A, IMPACT_B])

    def test_profiles_stored_on_eddies(self, zone_ab):
        """The inside and outside profiles are stored on each eddy"""
        eddies = make_eddies(SPEC_A, SPEC_B)
        acoustic_points_sofar(eddies, sofar_dataset(zone_ab))
        eddy = eddies.eddies[0]
        ninside = (zone_ab == 11).sum()
        for name in ("ecs", "iminops", "imaxops"):
            assert len(getattr(eddy, f"{name}_insides")) == ninside
            assert len(getattr(eddy, f"{name}_outsides")) > 0
        np.testing.assert_array_equal(eddy.ecs_insides, 100.0)
        np.testing.assert_array_equal(eddy.ecs_outsides, 50.0)
        assert np.isnan(eddy.imaxops_insides).all()

    def test_reconstructed_eddies_and_2d_coordinates(self, zone_ab):
        """Eddies read from a netcdf file and 2D coordinates give the same impacts"""
        eddies = make_eddies(SPEC_A, SPEC_B, form="reconstructed")
        acoustic_points_sofar(eddies, sofar_dataset(zone_ab, layout="2d"))
        impacts = [float(e.acoustic_impact) for e in eddies.eddies]
        assert impacts == pytest.approx([IMPACT_A, IMPACT_B])

    def test_without_global_extrema(self, zone_ab):
        """The global extrema are not required"""
        eddies = make_eddies(SPEC_A, SPEC_B)
        ds = sofar_dataset(zone_ab).drop_vars(["z_min_global", "z_max_global"])
        acoustic_points_sofar(eddies, ds)
        assert float(eddies.eddies[0].acoustic_impact) == pytest.approx(IMPACT_A)

    @pytest.mark.parametrize("chunks", [None, {}], ids=["lazy", "dask"])
    def test_dataset_read_from_file(self, tmp_path, zone_ab, chunks):
        """Lazily loaded and dask datasets give the same results as in memory"""
        ds = sofar_dataset(zone_ab)
        path = tmp_path / "sofar.nc"
        ds.to_netcdf(path)

        ref = make_eddies(SPEC_A, SPEC_B)
        acoustic_points_sofar(ref, ds)

        eddies = make_eddies(SPEC_A, SPEC_B)
        with xr.open_dataset(path, chunks=chunks) as ds_file:
            acoustic_points_sofar(eddies, ds_file)

        for e_ref, e in zip(ref.eddies, eddies.eddies):
            assert float(e.acoustic_impact) == float(e_ref.acoustic_impact)
            np.testing.assert_array_equal(e.ecs_insides, e_ref.ecs_insides)
            np.testing.assert_array_equal(e.ecs_outsides, e_ref.ecs_outsides)


class TestOnlyMissing:
    """acoustic_points_sofar(only_missing=True): eddies that already have an impact are kept"""

    @pytest.mark.parametrize("form", ["detected", "reconstructed"])
    def test_keep_known_impact(self, zone_ab, form):
        """A has an impact (from a PV file for instance): it is kept, B is computed"""
        eddies = make_eddies(SPEC_A, SPEC_B, form=form)
        eddies.eddies[0].acoustic_impact = 2.5
        acoustic_points_sofar(eddies, sofar_dataset(zone_ab), only_missing=True)
        assert eddies.eddies[0].acoustic_impact == 2.5
        assert not hasattr(eddies.eddies[0], "ecs_insides")  # not computed
        assert float(eddies.eddies[1].acoustic_impact) == pytest.approx(IMPACT_B)

    def test_known_eddy_still_excluded(self, zone_ab):
        """The outside points of B still exclude the area of A, whose impact is kept"""
        ref = make_eddies(SPEC_A, SPEC_B)
        acoustic_points_sofar(ref, sofar_dataset(zone_ab))
        eddies = make_eddies(SPEC_A, SPEC_B)
        eddies.eddies[0].acoustic_impact = 0.5
        acoustic_points_sofar(eddies, sofar_dataset(zone_ab), only_missing=True)
        np.testing.assert_array_equal(eddies.eddies[1].ecs_outsides, ref.eddies[1].ecs_outsides)

    def test_nan_impact_computed(self, zone_ab):
        eddies = make_eddies(SPEC_A, SPEC_B)
        eddies.eddies[0].acoustic_impact = np.nan
        acoustic_points_sofar(eddies, sofar_dataset(zone_ab), only_missing=True)
        assert float(eddies.eddies[0].acoustic_impact) == pytest.approx(IMPACT_A)

    def test_default_recomputes_all(self, zone_ab):
        eddies = make_eddies(SPEC_A, SPEC_B)
        eddies.eddies[0].acoustic_impact = 2.5
        acoustic_points_sofar(eddies, sofar_dataset(zone_ab))
        assert float(eddies.eddies[0].acoustic_impact) == pytest.approx(IMPACT_A)

    @pytest.mark.parametrize(
        "impact, expected", [(None, False), (np.nan, False), (0.0, True), (1.5, True), (np.float32(2), True)]
    )
    def test_has_acoustic_impact(self, impact, expected):
        eddy = SimpleNamespace() if impact is None else SimpleNamespace(acoustic_impact=impact)
        assert has_acoustic_impact(eddy) is expected
