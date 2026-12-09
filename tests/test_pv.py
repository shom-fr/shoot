"""Tests for the reader of "plan vecteur" files: shoot.pv"""

import re
import warnings

import numpy as np
import pytest
import xarray as xr

from shoot import ShootWarning
from shoot.core.contours import contour_steps
from shoot.dyn import OMEGA
from shoot.eddies.eddies2d import (
    Eddies2D,
    Eddy,
    EvolEddies2D,
    _read_km,
    impact_to_tendance,
    tendance_to_impact,
)
from shoot.eddies.track import track_eddies
from shoot.geo import m2deg
from shoot.pv import PVBlock, PVError, parse_pair, parse_pv, read_pv

DATE = np.datetime64("2024-01-31T00:00")


def make_eddy(lon, lat, radius_deg, eddy_type, vmax=0.2, npts=50):
    """Circular :class:`Eddy` with only what :meth:`Eddies2D.to_pv` needs"""
    theta = np.linspace(0, 2 * np.pi, npts)
    x = lon + radius_deg * np.cos(theta)
    y = lat + radius_deg * np.sin(theta)
    return Eddy(
        DATE, lon, lat, 0, 0, 0.1, eddy_type, None, False, 30.0, 190.0, 40.0, 250.0, 30e3, 190e3,
        vmax, x, y, x, y, lon, lat, 32.0, 28.0, 45.0,
    )  # fmt: skip


@pytest.fixture
def shoot_pv(tmp_path):
    """PV file written by :meth:`Eddies2D.to_pv` with two eddies"""
    eddies = [make_eddy(14.5, 33.3, 0.3, "anticyclone"), make_eddy(18.0, 35.0, 0.2, "cyclone", vmax=0.35)]
    path = tmp_path / "shoot.pv"
    Eddies2D(DATE, eddies, 50, 120, 20).to_pv(path, name_pv="TEST")
    return path, eddies


# Front block from another tool: key column of 37 characters, no rotation
FRONT = """\
Nom                                  GTA05
Reference                            5
Commentaire                          -
Indice_de_fiabilite                  -
Antecedents                          -
Gisements                            /oceano/SOAP35/workspace/MO2/temp29.CFS
Origines                             MODELsea_water_temperature
Date                                 2024-01-31/00:00
Suivi                                /A5/-
Liste_Points(lon/lat)
18.3333/34.7500
18.5000/34.9000
"""

EDDY = """\
Nom                                   A00
Reference                             0
Date                                  2024-01-31/00:00
Liste_Points(lon/lat)
14.0000/33.0000
14.1000/33.1000
14.0000/33.2000
14.0000/33.0000
Centre(lon/lat)                       14.0500/33.1000
Sens_de_rotation                      Cyclonique
"""


def header(nb_eddies, nb_fronts, nb_zones=0):
    return (
        f"NomPV       MIX\nTypePV      PVT\nNb_Tourb    {nb_eddies:>4}\n"
        f"Nb_Front    {nb_fronts:>4}\nNb_ZE       {nb_zones:>4}\n\n\n"
    )


def write(tmp_path, text, name="test.pv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


class TestParsers:
    def test_pair(self):
        assert parse_pair("18.3333/34.7500") == (18.3333, 34.75)
        assert parse_pair(" -5.5 / -1e-1 ") == (-5.5, -0.1)

    @pytest.mark.parametrize("text", ["Surface(km2)  4798", "-", "1/2/3", "a/b", ""])
    def test_not_a_pair(self, text):
        assert parse_pair(text) is None


class TestShootPV:
    """PV files written by Eddies2D.to_pv"""

    def test_header(self, shoot_pv):
        pv = read_pv(shoot_pv[0])
        assert pv.name == "TEST"
        assert pv.header == {"NomPV": "TEST", "TypePV": "PVT", "Nb_Tourb": 2, "Nb_Front": 0, "Nb_ZE": 0}

    def test_blocks(self, shoot_pv):
        pv = read_pv(shoot_pv[0])
        assert [block.name for block in pv.eddies] == ["A00", "A01"]
        assert pv.fronts == pv.others == []
        np.testing.assert_array_equal(pv.dates, [DATE])

    def test_values(self, shoot_pv):
        path, eddies = shoot_pv
        for block, eddy in zip(read_pv(path).eddies, eddies):
            assert block.date == DATE
            assert block.eddy_type == eddy.eddy_type
            np.testing.assert_allclose(block.center, (eddy.lon, eddy.lat), atol=1e-4)
            np.testing.assert_allclose(block.lon, eddy.x_vmax, atol=1e-4)
            np.testing.assert_allclose(block.lat, eddy.y_vmax, atol=1e-4)
            assert block.get_float("Longueur(km)") == pytest.approx(2 * eddy.ellipse.a, abs=0.05)
            assert block.get_float("Largeur(km)") == pytest.approx(2 * eddy.ellipse.b, abs=0.05)
            assert block.get_float("Orientation/E(deg)") == pytest.approx(eddy.ellipse.angle, abs=0.05)
            assert block.get_float("Module_de_vitesse(m/s)") == pytest.approx(eddy.vmax, abs=5e-4)

    def test_missing_values(self, shoot_pv):
        block = read_pv(shoot_pv[0]).eddies[0]
        assert "Tendance" in block.fields
        assert block.get("Tendance") is None
        assert block.get_float("Tendance") is None
        assert block.get("Commentaire", "default") == "default"
        assert block.get("Gisements") == "toto.gisement"

    def test_no_warning(self, shoot_pv):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            read_pv(shoot_pv[0])


class TestFronts:
    def test_mixed(self, tmp_path):
        path = write(tmp_path, header(1, 1) + FRONT + "\n\n" + EDDY)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pv = read_pv(path)
        assert [block.name for block in pv.fronts] == ["GTA05"]
        assert [block.name for block in pv.eddies] == ["A00"]
        assert pv.others == []

    def test_front_content(self, tmp_path):
        front = read_pv(write(tmp_path, header(0, 1) + FRONT)).fronts[0]
        assert front.kind == "front"
        assert front.get("Gisements") == "/oceano/SOAP35/workspace/MO2/temp29.CFS"
        assert front.get("Commentaire") is None
        np.testing.assert_array_equal(front.points, [[18.3333, 34.75], [18.5, 34.9]])

    def test_eddy_after_front_without_blank_line(self, tmp_path):
        pv = read_pv(write(tmp_path, header(1, 1) + FRONT + EDDY))
        assert len(pv.fronts[0].points) == 2
        assert len(pv.eddies[0].points) == 4

    def test_front_with_rotation(self, tmp_path):
        """The name decides: a GT block is a front even with a rotation"""
        pv = read_pv(write(tmp_path, header(0, 1) + FRONT + "Sens_de_rotation  Cyclonique\n"))
        assert len(pv.fronts) == 1
        assert pv.eddies == []

    def test_fronts_only(self, tmp_path):
        pv = read_pv(write(tmp_path, header(0, 1) + FRONT))
        assert pv.eddies == []
        np.testing.assert_array_equal(pv.dates, [DATE])

    def test_empty(self, tmp_path):
        pv = read_pv(write(tmp_path, header(0, 0)))
        assert pv.blocks == []
        assert len(pv.dates) == 0


class TestTolerance:
    def test_key_column_width(self, tmp_path):
        text = EDDY.replace("Sens_de_rotation                      ", "Sens_de_rotation ")
        block = read_pv(write(tmp_path, header(1, 0) + text)).eddies[0]
        assert block.eddy_type == "cyclone"

    def test_blank_lines_inside_block(self, tmp_path):
        text = EDDY.replace("Centre", "\n\nCentre")
        block = read_pv(write(tmp_path, header(1, 0) + text)).eddies[0]
        assert block.center == (14.05, 33.1)
        assert len(block.points) == 4

    def test_latin1(self, tmp_path):
        text = header(1, 0) + EDDY.replace("Reference", "Commentaire   éè\nReference")
        path = tmp_path / "latin1.pv"
        path.write_bytes(text.encode("latin-1"))
        assert read_pv(path).eddies[0].get("Commentaire") == "éè"

    def test_binary(self, tmp_path):
        path = tmp_path / "eddies.nc"
        path.write_bytes(b"CDF\x01\x00\x00\x00\x00NomPV TOTO\n")
        with pytest.raises(PVError, match="not a PV file: it is a binary file"):
            read_pv(path)

    def test_rotation_case(self, tmp_path):
        text = EDDY.replace("Cyclonique", "ANTICYCLONIQUE")
        assert read_pv(write(tmp_path, header(1, 0) + text)).eddies[0].eddy_type == "anticyclone"

    def test_date_with_seconds(self, tmp_path):
        text = EDDY.replace("2024-01-31/00:00", "2024-01-31/12:30:15")
        date = read_pv(write(tmp_path, header(1, 0) + text)).eddies[0].date
        assert date == np.datetime64("2024-01-31T12:30:15")

    def test_duplicate_key(self, tmp_path):
        text = EDDY.replace("Reference                             0", "Reference  0\nReference  1")
        with pytest.warns(ShootWarning, match="Duplicate key 'Reference'"):
            block = read_pv(write(tmp_path, header(1, 0) + text)).eddies[0]
        assert block.get("Reference") == "0"

    def test_parse_lines(self):
        pv = parse_pv((header(1, 0) + EDDY).splitlines())
        assert pv.path is None
        assert len(pv.eddies) == 1


class TestChecks:
    def test_count_eddies(self, tmp_path):
        with pytest.warns(ShootWarning, match="1 eddy blocks but Nb_Tourb = 2"):
            read_pv(write(tmp_path, header(2, 0) + EDDY))

    def test_count_fronts(self, tmp_path):
        with pytest.warns(ShootWarning, match="0 front or other blocks but Nb_Front"):
            read_pv(write(tmp_path, header(1, 1) + EDDY))

    def test_other_block(self, tmp_path):
        other = "Nom    ZE01\nDate   2024-01-31/00:00\n"
        with pytest.warns(ShootWarning, match="neither an eddy nor a front"):
            pv = read_pv(write(tmp_path, header(1, 0, 1) + EDDY + other))
        assert [block.name for block in pv.others] == ["ZE01"]

    def test_no_check(self, tmp_path):
        text = EDDY.replace("Cyclonique", "Inconnu")
        pv = read_pv(write(tmp_path, header(2, 0) + text), check=False)
        assert len(pv.eddies) == 1

    @pytest.mark.parametrize("key", ["Date", "Centre(lon/lat)"])
    def test_missing_field(self, tmp_path, key):
        text = "".join(line + "\n" for line in EDDY.splitlines() if not line.startswith(key))
        with pytest.raises(PVError, match=rf"Missing field\(s\) {re.escape(key)} in eddy block 'A00'"):
            read_pv(write(tmp_path, header(1, 0) + text))

    def test_missing_value(self, tmp_path):
        text = EDDY.replace("14.0500/33.1000", "-")
        with pytest.raises(PVError, match="Missing field"):
            read_pv(write(tmp_path, header(1, 0) + text))

    def test_no_point(self, tmp_path):
        lines = EDDY.splitlines()
        text = "".join(line + "\n" for line in lines if parse_pair(line) is None or line.startswith("Centre"))
        with pytest.raises(PVError, match="No point"):
            read_pv(write(tmp_path, header(1, 0) + text))

    def test_unknown_rotation(self, tmp_path):
        text = EDDY.replace("Cyclonique", "Inconnu")
        with pytest.raises(PVError, match="Unknown rotation 'Inconnu' of block 'A00' \\(line 8\\)"):
            read_pv(write(tmp_path, header(1, 0) + text))

    def test_bad_date(self, tmp_path):
        text = EDDY.replace("2024-01-31/00:00", "31/01/2024")
        with pytest.raises(PVError, match="Cannot read the date '31/01/2024'"):
            read_pv(write(tmp_path, header(1, 0) + text))

    def test_bad_center(self, tmp_path):
        text = EDDY.replace("14.0500/33.1000", "14.05;33.1")
        with pytest.raises(PVError, match="Cannot read the center"):
            read_pv(write(tmp_path, header(1, 0) + text))

    def test_bad_number(self, tmp_path):
        block = read_pv(
            write(
                tmp_path,
                header(1, 0) + EDDY.replace("Reference                             0", "Reference  x"),
            )
        ).eddies[0]
        with pytest.raises(PVError, match="Cannot read Reference"):
            block.get_float("Reference")


def circle_block(lon=5.0, lat=40.0, radius=30e3, npts=50, vmax=0.25, closed=True, **fields):
    """Eddy block whose contour is a circle of `radius` meters"""
    theta = np.linspace(0, 2 * np.pi, npts) if closed else np.linspace(0, 2 * np.pi, npts, endpoint=False)
    points = np.array([lon + m2deg(radius * np.cos(theta), lat), lat + m2deg(radius * np.sin(theta))]).T
    values = {
        "Nom": "A00",
        "Date": "2024-01-31/00:00",
        "Centre(lon/lat)": f"{lon}/{lat}",
        "Sens_de_rotation": "Cyclonique",
        "Module_de_vitesse(m/s)": str(vmax),
        "Longueur(km)": str(2 * radius / 1e3),
        "Largeur(km)": str(2 * radius / 1e3),
        "Orientation/E(deg)": "0.0",
    }
    values.update(fields)
    return PVBlock(values, points, has_points=True)


class TestEddyFromPV:
    """Eddy.from_pv"""

    def test_round_trip(self, shoot_pv):
        path, eddies = shoot_pv
        for block, eddy in zip(read_pv(path).eddies, eddies):
            new = Eddy.from_pv(block)
            assert new.time == DATE
            assert new.eddy_type == eddy.eddy_type
            assert new.lon == pytest.approx(eddy.lon, abs=1e-4)
            assert new.lat == pytest.approx(eddy.lat, abs=1e-4)
            assert new.vmax == pytest.approx(eddy.vmax, abs=5e-4)
            assert new.ellipse.a == pytest.approx(eddy.ellipse.a, abs=0.025)
            assert new.ellipse.b == pytest.approx(eddy.ellipse.b, abs=0.025)
            assert new.ellipse.angle == pytest.approx(eddy.ellipse.angle, abs=0.05)
            assert (new.ellipse.lon, new.ellipse.lat) == (new.lon, new.lat)
            assert new.radius == pytest.approx(new.ellipse.radius)
            assert new.length == pytest.approx(new.ellipse.length)

    def test_contour_unchanged(self, shoot_pv):
        """A closed contour of npts points written by to_pv is not modified by the resampling"""
        for block in read_pv(shoot_pv[0]).eddies:
            new = Eddy.from_pv(block)
            np.testing.assert_allclose(new.x_vmax, block.lon, atol=1e-10)
            np.testing.assert_allclose(new.y_vmax, block.lat, atol=1e-10)

    def test_pv_round_trip(self, shoot_pv, tmp_path):
        """to_pv -> from_pv -> to_pv gives the same file"""
        path = shoot_pv[0]
        eddies = [Eddy.from_pv(block) for block in read_pv(path).eddies]
        path2 = tmp_path / "again.pv"
        Eddies2D(DATE, eddies, 50, 120, 20).to_pv(path2, name_pv="TEST")
        assert path2.read_text() == path.read_text()

    def test_not_tracked(self, shoot_pv):
        new = Eddy.from_pv(read_pv(shoot_pv[0]).eddies[0])
        assert new.track_id is None
        assert new.is_parent is False
        assert (new.i, new.j) == (-1, -1)
        assert not hasattr(new, "acoustic_impact")

    def test_circle(self):
        """vmax_radius, vmax_length and ro of a circle"""
        lat, radius, vmax = 40.0, 30e3, 0.25
        new = Eddy.from_pv(circle_block(lat=lat, radius=radius, vmax=vmax, npts=200))
        assert new.vmax_radius == pytest.approx(radius, rel=1e-3)
        # Length as at the detection (contour_steps), close to the perimeter
        assert new.vmax_length == pytest.approx(contour_steps(new.x_vmax, new.y_vmax)[2])
        assert new.vmax_length == pytest.approx(2 * np.pi * radius, rel=0.03)
        f = 2 * OMEGA * np.sin(np.deg2rad(lat))
        assert new.ro == pytest.approx(vmax / (f * radius), rel=1e-3)
        assert len(new.x_vmax) == 50

    def test_southern_hemisphere(self):
        new = Eddy.from_pv(circle_block(lat=-40.0))
        assert new.ro < 0

    @pytest.mark.parametrize("npts", [30, 80])
    def test_npts(self, npts):
        new = Eddy.from_pv(circle_block(), npts=npts)
        assert len(new.x_vmax) == len(new.y_vmax) == len(new.x_eff) == len(new.y_eff) == npts

    def test_close_contour(self):
        new = Eddy.from_pv(circle_block(npts=40, closed=False))
        assert (new.x_vmax[0], new.y_vmax[0]) == pytest.approx((new.x_vmax[-1], new.y_vmax[-1]))
        assert new.vmax_radius == pytest.approx(30e3, rel=1e-3)

    def test_eff_factor_one(self):
        new = Eddy.from_pv(circle_block(), eff_factor=1)
        np.testing.assert_allclose(new.x_eff, new.x_vmax)
        np.testing.assert_allclose(new.y_eff, new.y_vmax)
        assert new.eff_radius == pytest.approx(new.vmax_radius)
        assert new.eff_length == pytest.approx(new.vmax_length)

    @pytest.mark.parametrize("lat", [5.0, 40.0, 70.0])
    def test_eff_factor_default(self, lat):
        """Default dilation of 1.3 around the center, exact in meters at all latitudes"""
        new = Eddy.from_pv(circle_block(lat=lat, npts=200))
        assert new.eff_radius == pytest.approx(1.3 * new.vmax_radius)
        assert new.eff_radius == pytest.approx(1.3 * 30e3, rel=1e-3)
        assert new.eff_length == pytest.approx(1.3 * new.vmax_length)
        assert (new.x_eff[0], new.y_eff[0]) == pytest.approx((new.x_eff[-1], new.y_eff[-1]))
        np.testing.assert_allclose(new.x_eff - new.lon, 1.3 * (new.x_vmax - new.lon), atol=1e-12)
        np.testing.assert_allclose(new.y_eff - new.lat, 1.3 * (new.y_vmax - new.lat), atol=1e-12)

    def test_eff_contour_contains_vmax_contour(self):
        new = Eddy.from_pv(circle_block())
        assert new.contains_points(new.x_vmax, new.y_vmax).all()

    @pytest.mark.parametrize("missing", ["Longueur(km)", "Largeur(km)", "Orientation/E(deg)"])
    def test_ellipse_fitted(self, missing):
        new = Eddy.from_pv(circle_block(**{missing: None}))
        assert (new.ellipse.lon, new.ellipse.lat) == (new.lon, new.lat)
        assert new.ellipse.radius == pytest.approx(30.0, rel=0.02)

    def test_no_vmax(self):
        new = Eddy.from_pv(circle_block(**{"Module_de_vitesse(m/s)": None}))
        assert np.isnan(new.vmax)
        assert np.isnan(new.ro)

    def test_invalid_block(self):
        with pytest.raises(PVError, match="Missing field"):
            Eddy.from_pv(circle_block(**{"Date": None}))

    def test_too_few_points(self):
        block = PVBlock(circle_block().fields, [[5.0, 40.0], [5.1, 40.0], [5.0, 40.0]], has_points=True)
        with pytest.raises(PVError, match="Less than 3 distinct points"):
            Eddy.from_pv(block)

    def test_triangle(self):
        block = PVBlock(circle_block().fields, [[5.0, 40.0], [5.1, 40.0], [5.05, 40.1]], has_points=True)
        assert len(Eddy.from_pv(block).x_vmax) == 50

    @pytest.mark.parametrize("eff_factor", [0, -1])
    def test_bad_eff_factor(self, eff_factor):
        with pytest.raises(ValueError, match="eff_factor must be positive"):
            Eddy.from_pv(circle_block(), eff_factor=eff_factor)


def write_series(tmp_path, ndays=4, shift=0.02):
    """PV files of two eddies that drift eastward by `shift` degrees a day"""
    paths = []
    for day in range(ndays):
        time = DATE + np.timedelta64(day, "D")
        eddies = [
            make_eddy(14.5 + day * shift, 33.3, 0.3, "anticyclone"),
            make_eddy(18.0 + day * shift, 35.0, 0.2, "cyclone", vmax=0.35),
        ]
        path = tmp_path / f"day{day}.pv"
        Eddies2D(time, eddies, None, None, None).to_pv(path)
        paths.append(path)
    return paths


class TestEddies2DFromPV:
    """Eddies2D.from_pv"""

    def test_eddies(self, shoot_pv):
        path, eddies = shoot_pv
        new = Eddies2D.from_pv(path)
        assert new.time == DATE
        assert new.time.dtype == np.dtype("M8[ns]")
        assert [e.eddy_type for e in new.eddies] == [e.eddy_type for e in eddies]
        assert all(e.time == new.time for e in new.eddies)
        assert (new.window_center, new.window_fit, new.min_radius) == (None, None, None)

    def test_attrs(self, shoot_pv):
        ds = Eddies2D.from_pv(shoot_pv[0], window_center=50, window_fit=120, min_radius=20, eff_factor=1.2).ds
        assert ds.attrs["window_center"] == "50 km"
        assert ds.attrs["min_radius"] == "20 km"
        assert ds.attrs["source"] == "plan vecteur"
        assert ds.attrs["pv_file"] == "shoot.pv"
        assert ds.attrs["eff_factor"] == 1.2
        assert "1.2" in ds.attrs["eff_contour"]
        np.testing.assert_allclose(ds.eff_radius, 1.2 * ds.vmax_radius)

    def test_no_detection_parameters(self, shoot_pv):
        ds = Eddies2D.from_pv(shoot_pv[0]).ds
        assert not {"window_center", "window_fit", "min_radius"} & set(ds.attrs)

    @pytest.mark.parametrize("params", [(None, None, None), (50, 120, 20)])
    def test_netcdf_round_trip(self, shoot_pv, tmp_path, params):
        eddies = Eddies2D.from_pv(shoot_pv[0], *params)
        path = tmp_path / "eddies.nc"
        eddies.ds.to_netcdf(path)
        with xr.open_dataset(path) as ds:
            new = Eddies2D.reconstruct(ds)
        assert (new.window_center, new.window_fit, new.min_radius) == params
        assert new.attrs["source"] == "plan vecteur"
        assert new.attrs["eff_factor"] == 1.3
        assert len(new.eddies) == 2
        for e, n in zip(eddies.eddies, new.eddies):
            np.testing.assert_allclose(n.x_eff, e.x_eff)
            assert n.ro == pytest.approx(e.ro)
            assert n.eddy_type == e.eddy_type

    def test_fronts_ignored(self, tmp_path):
        new = Eddies2D.from_pv(write(tmp_path, header(1, 1) + FRONT + EDDY))
        assert len(new.eddies) == 1
        assert new.eddies[0].eddy_type == "cyclone"

    def test_fronts_only(self, tmp_path):
        new = Eddies2D.from_pv(write(tmp_path, header(0, 1) + FRONT))
        assert new.eddies == []
        assert new.time == DATE

    def test_no_date(self, tmp_path):
        new = Eddies2D.from_pv(write(tmp_path, header(0, 0)))
        assert new.eddies == []
        assert new.time is None

    def test_several_dates(self, tmp_path):
        other = EDDY.replace("A00", "A01").replace("2024-01-31", "2024-02-01")
        with pytest.raises(PVError, match="not all at the same date"):
            Eddies2D.from_pv(write(tmp_path, header(2, 0) + EDDY + other))

    def test_front_at_another_date(self, tmp_path):
        """Only the eddies give the date"""
        front = FRONT.replace("2024-01-31", "2024-02-01")
        assert Eddies2D.from_pv(write(tmp_path, header(1, 1) + front + EDDY)).time == DATE


class TestReadKm:
    @pytest.mark.parametrize(
        "value, expected", [("50 km", 50.0), ("50.0 km", 50.0), ("None km", None), (None, None), (12, 12.0)]
    )
    def test_read_km(self, value, expected):
        ds = xr.Dataset(attrs={} if value is None else {"window_center": value})
        assert _read_km(ds, "window_center") == expected


class TestEvolEddies2DFromPV:
    """EvolEddies2D.from_pv"""

    def test_sorted(self, tmp_path):
        paths = write_series(tmp_path)
        evol = EvolEddies2D.from_pv(paths[::-1])
        assert [e.time for e in evol.eddies] == [DATE + np.timedelta64(day, "D") for day in range(4)]
        assert evol.dt == 86400

    def test_ds(self, tmp_path):
        ds = EvolEddies2D.from_pv(write_series(tmp_path), eff_factor=1.1).ds
        assert ds.sizes["obs"] == 8
        assert "pv_file" not in ds.attrs  # differs between the files
        assert ds.attrs["eff_factor"] == 1.1
        assert ds.attrs["source"] == "plan vecteur"

    def test_track(self, tmp_path):
        tracks = track_eddies(EvolEddies2D.from_pv(write_series(tmp_path)), 3)
        ds = tracks.ds
        assert ds.sizes["obs"] == 8
        for lat in (33.3, 35.0):
            ids = ds.track_id.values[np.isclose(ds.y_cen.values, lat)]
            assert len(ids) == 4
            assert len(set(ids)) == 1

    def test_same_date(self, tmp_path):
        paths = write_series(tmp_path, ndays=2)
        with pytest.raises(PVError, match="PV files at the same date"):
            EvolEddies2D.from_pv([paths[0], paths[1], paths[0]])

    def test_no_date(self, tmp_path):
        paths = write_series(tmp_path, ndays=2) + [write(tmp_path, header(0, 0), "empty.pv")]
        with pytest.raises(PVError, match="empty.pv' has no date"):
            EvolEddies2D.from_pv(paths)


class TestTendance:
    """Acoustic impact written as its class Tendance in a PV file, and read back"""

    @pytest.mark.parametrize(
        "impact, tendance",
        [(0.2, 1), (0.99, 1), (1.0, 2), (1.99, 2), (2.0, 3), (5.0, 3), (np.nan, "-"), (None, "-")],
    )
    def test_impact_to_tendance(self, impact, tendance):
        assert impact_to_tendance(impact) == tendance

    @pytest.mark.parametrize("tendance, impact", [("1", 0.5), ("2", 1.5), ("3", 2.5), (None, None)])
    def test_tendance_to_impact(self, tendance, impact):
        assert tendance_to_impact(tendance) == impact

    @pytest.mark.parametrize("tendance", ["0", "4", "2.5", "x"])
    def test_unknown_tendance(self, tendance):
        with pytest.raises(ValueError, match="Unknown Tendance"):
            tendance_to_impact(tendance)

    def test_round_trip(self, tmp_path):
        """The class is kept through to_pv -> from_pv -> to_pv"""
        impacts = [0.3, 1.4, 2.7]
        eddies = [make_eddy(14.5 + i, 33.3, 0.3, "anticyclone") for i in range(3)]
        for eddy, impact in zip(eddies, impacts):
            eddy.acoustic_impact = impact
        path = tmp_path / "impact.pv"
        Eddies2D(DATE, eddies, None, None, None).to_pv(path)
        assert [block.get("Tendance") for block in read_pv(path).eddies] == ["1", "2", "3"]

        new = Eddies2D.from_pv(path)
        assert [e.acoustic_impact for e in new.eddies] == [0.5, 1.5, 2.5]
        np.testing.assert_array_equal(new.ds.acoustic_impact, [0.5, 1.5, 2.5])
        path2 = tmp_path / "again.pv"
        new.to_pv(path2)
        assert path2.read_text() == path.read_text()

    def test_missing(self, tmp_path):
        eddies = [make_eddy(14.5, 33.3, 0.3, "anticyclone"), make_eddy(18.0, 35.0, 0.2, "cyclone")]
        eddies[0].acoustic_impact = 1.2
        eddies[1].acoustic_impact = np.nan
        path = tmp_path / "missing.pv"
        Eddies2D(DATE, eddies, None, None, None).to_pv(path)
        new = Eddies2D.from_pv(path)
        assert new.eddies[0].acoustic_impact == 1.5
        assert not hasattr(new.eddies[1], "acoustic_impact")
        assert "acoustic_impact" not in new.ds  # not all the eddies have it

    def test_unknown_in_file(self, tmp_path):
        text = EDDY.replace("Sens_de_rotation", "Tendance   7\nSens_de_rotation")
        with pytest.warns(ShootWarning, match="Unknown Tendance '7' in eddy block 'A00'"):
            new = Eddies2D.from_pv(write(tmp_path, header(1, 0) + text))
        assert not hasattr(new.eddies[0], "acoustic_impact")
