import os
import sys

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import example as ex
import ifu_extract as ix

CENTRE = SkyCoord(ex.RA, ex.DEC, unit="deg")


@pytest.fixture(scope="module")
def cube(tmp_path_factory):
    path = tmp_path_factory.mktemp("cubes") / "a_s3d.fits"
    ex.make_cube(path, 12.4, 13.4, step=0.004, offset=(0.21, -0.17))
    return ix.read_cube(path)


def test_wave_axis_and_unsupported_axis(cube):
    assert np.allclose(cube["wave"], np.arange(12.4, 13.4, 0.004))
    with pytest.raises(ValueError):
        ix.wave_axis(fits.Header({"CTYPE3": "WAVE-TAB"}))


def test_centre_is_recovered(cube):
    found = ix.find_centre(cube, CENTRE)
    east, north = (v.arcsec for v in CENTRE.spherical_offsets_to(found))
    assert east == pytest.approx(0.21, abs=0.005)
    assert north == pytest.approx(-0.17, abs=0.005)


def test_large_aperture_recovers_the_total_flux(cube):
    s = ix.extract(cube, ix.find_centre(cube, CENTRE), {"a": (0, 0)}, radius=2.0)["a"]
    assert np.allclose(s["flux"], ex.source_flux(s["wave"]), rtol=5e-3)
    assert np.allclose(s["coverage"], 1.0)


def test_small_aperture_matches_the_analytic_loss(cube):
    s = ix.extract(cube, ix.find_centre(cube, CENTRE), {"a": (0, 0)}, radius=0.4)["a"]
    sigma = ix.mrs_psf_fwhm(s["wave"]) / ix.FWHM
    inside = 1 - np.exp(-0.4**2 / (2 * sigma**2))
    assert np.allclose(s["flux"] / ex.source_flux(s["wave"]), inside, rtol=0.02)


def test_offsets_point_east_and_north(cube):
    s = ix.extract(cube, CENTRE, {"on": (0.21, -0.17), "off": (-0.21, 0.17)}, radius=0.2)
    assert np.median(s["on"]["flux"]) > 1.5 * np.median(s["off"]["flux"])


def test_psf_matching_gives_the_target_width(cube):
    matched = ix.match_psf(cube, 0.9)
    k = 100
    yy, xx = np.mgrid[:matched.shape[1], :matched.shape[2]]
    image = matched[k] / matched[k].sum()
    x0, y0 = (image * xx).sum(), (image * yy).sum()
    sigma = np.sqrt((image * ((xx - x0)**2 + (yy - y0)**2)).sum() / 2) * cube["pixel"]
    assert sigma * ix.FWHM == pytest.approx(0.9, rel=0.02)
    assert matched[k].sum() == pytest.approx(cube["sci"][k].sum(), rel=1e-3)


def test_missing_pixels_and_edges_become_nan(cube):
    holed = dict(cube, sci=cube["sci"].copy())
    holed["sci"][:50, :, 30:] = np.nan
    s = ix.extract(holed, CENTRE, {"a": (0, 0)}, radius=0.4)["a"]
    assert np.isnan(s["flux"][:50]).all() and np.isfinite(s["flux"][50:]).all()
    edge = 30 * ex.PIXEL
    s = ix.extract(cube, CENTRE, {"a": (0, edge)}, radius=0.4)["a"]
    assert np.isnan(s["flux"]).all()
    with pytest.raises(ValueError):
        ix.extract(cube, CENTRE, {"a": (0, 60.0)})


def band(start, end, level, step=0.01):
    wave = np.arange(start, end, step)
    return dict(wave=wave, flux=np.full(len(wave), level), err=np.full(len(wave), 0.1))


def test_stitch_cuts_in_the_middle_and_reports_ratios():
    table, overlaps = ix.stitch([band(5, 6.2, 1.0), band(6.0, 7.2, 1.1), band(7.0, 8.0, 1.21)])
    assert (np.diff(table[:, 0]) > 0).all()
    assert [round(r, 6) for *_, r in overlaps] == [1.1, 1.1]
    assert table[table[:, 0] < 6.09][:, 1].max() == 1.0
    assert table[(table[:, 0] > 6.11) & (table[:, 0] < 7.08)][:, 1].min() == 1.1


def test_join_scales_the_blue_part():
    a, b = band(3, 5.3, 2.0), band(4.9, 8, 1.0)
    as_table = lambda s: np.c_[s["wave"], s["flux"], s["err"]]
    full, scale = ix.join(as_table(a), as_table(b))
    assert scale == pytest.approx(0.5)
    assert np.allclose(full[:, 1], 1.0)
    assert full[0, 2] == pytest.approx(0.05)
    with pytest.raises(ValueError):
        ix.join(as_table(band(3, 4, 1.0)), as_table(b))


def test_redshift():
    wave = np.arange(12.7, 13.1, 0.0025)
    assert ix.line_redshift(wave, ex.source_flux(wave, z=0.0052)) == pytest.approx(0.0052, abs=1e-6)


def test_command_line(tmp_path):
    for i, (a, b) in enumerate([(12.4, 12.8), (12.7, 13.1)]):
        ex.make_cube(tmp_path / f"{i}.fits", a, b, step=0.005)
    out = tmp_path / "out"
    ix.main(["extract", str(tmp_path / "1.fits"), str(tmp_path / "0.fits"), "--centre", "10h00m00s 2d00m00s",
             "--aperture", "Nuc:0,0", "--radius", "0.5", "--out", str(out)])
    t = np.loadtxt(out / "Nuc.dat")
    assert t[0, 0] == pytest.approx(12.4) and (np.diff(t[:, 0]) > 0).all()
    assert len(open(out / "overlaps.csv").readlines()) == 2
