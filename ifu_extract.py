"""Aperture spectra from JWST IFU cubes (MIRI MRS and NIRSpec ``*_s3d.fits``).

Steps
  1. find the source centre with a Gaussian + plane fit to a continuum image
  2. optionally convolve every slice to one common PSF width
  3. sum the flux in circular apertures placed at offsets from that centre
  4. join the sub-bands at the middle of their overlaps and report the flux ratios there

Command line
  python ifu_extract.py extract CUBE [CUBE ...] --centre "RA Dec" --aperture NAME:DX,DY
         [--radius 0.3] [--psf 0.55] [--out spectra]
  python ifu_extract.py join BLUE.dat RED.dat --out FULL.dat

Offsets are in arcsec, positive to the east and to the north. Spectra are text files with
three columns: observed wavelength (micron), flux density (Jy) and its error (Jy).
"""
import argparse
import csv
import os
import warnings

import astropy.units as u
import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.optimize import curve_fit

FWHM = 2.3548                       # FWHM / sigma of a Gaussian
NEII = 12.8136                      # [Ne II] rest wavelength, micron


def mrs_psf_fwhm(wave):
    """FWHM (arcsec) of the MIRI MRS PSF at a wavelength in micron (Law et al. 2023)."""
    return 0.033 * wave + 0.106


# ---------------------------------------------------------------- cubes

def wave_axis(header):
    """Wavelengths (micron) of the slices of a cube with a linear wavelength axis."""
    if header.get("CTYPE3", "WAVE").strip() != "WAVE":
        raise ValueError(f"CTYPE3 = {header['CTYPE3']}: only cubes with a linear wavelength axis "
                         "are supported (build one cube per sub-band)")
    pixel = np.arange(header["NAXIS3"]) + 1 - header["CRPIX3"]
    return (header["CRVAL3"] + pixel * header["CDELT3"]) * u.Unit(header.get("CUNIT3", "um")).to(u.um)


def read_cube(path):
    """Read a level-3 IFU cube: surface brightness, error, wavelengths, sky WCS and pixel sizes."""
    with fits.open(path) as hdul, warnings.catch_warnings():
        warnings.simplefilter("ignore")                        # FITS-standard notes from the WCS parser
        header = hdul["SCI"].header
        wcs = WCS(header).celestial
        return dict(path=path, sci=hdul["SCI"].data.astype(float), err=hdul["ERR"].data.astype(float),
                    wave=wave_axis(header), wcs=wcs, omega=header["PIXAR_SR"],
                    pixel=np.mean(proj_plane_pixel_scales(wcs)) * 3600)


def _gauss_plane(xy, amp, x0, y0, sigma, c0, cx, cy):
    x, y = xy
    return (amp * np.exp(-((x - x0)**2 + (y - y0)**2) / (2 * sigma**2))
            + c0 + cx * (x - x0) + cy * (y - y0))


def find_centre(cube, guess, search=1.0, box=0.45):
    """Position of the continuum peak within ``search`` arcsec of ``guess``.

    The image is the median of the central half of the cube. A round Gaussian on a tilted
    plane is fitted in a square of half-width ``box`` arcsec around the brightest pixel.
    """
    nz = len(cube["wave"])
    image = np.nanmedian(cube["sci"][nz // 4:3 * nz // 4:3], axis=0)
    gx, gy = cube["wcs"].world_to_pixel(guess)
    yy, xx = np.mgrid[:image.shape[0], :image.shape[1]]
    near = (np.hypot(xx - gx, yy - gy) * cube["pixel"] < search) & np.isfinite(image)
    if not near.any():
        raise ValueError(f"no valid pixels within {search} arcsec of {guess.to_string('hmsdms')}")
    iy, ix = np.unravel_index(np.argmax(np.where(near, image, -np.inf)), image.shape)
    half = max(2, int(round(box / cube["pixel"])))
    cut = (slice(max(iy - half, 0), iy + half + 1), slice(max(ix - half, 0), ix + half + 1))
    z, x, y = image[cut], xx[cut], yy[cut]
    ok = np.isfinite(z)
    start = [np.nanmax(z), ix, iy, 0.25 / cube["pixel"], np.nanmedian(z), 0, 0]
    best, _ = curve_fit(_gauss_plane, (x[ok], y[ok]), z[ok], p0=start, maxfev=20000)
    return cube["wcs"].pixel_to_world(best[1], best[2])


# ---------------------------------------------------------------- extraction

def aperture_weights(shape, x0, y0, radius, nsub=10):
    """Fraction of each pixel inside a circle (all in pixels), from nsub x nsub points per pixel."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    step = (np.arange(nsub) + 0.5) / nsub - 0.5
    weights = np.zeros(shape)
    for dy in step:
        for dx in step:
            weights += np.hypot(xx + dx - x0, yy + dy - y0) <= radius
    return weights / nsub**2


def match_psf(cube, target, psf=mrs_psf_fwhm):
    """Copy of the cube with every slice sharper than ``target`` (FWHM, arcsec) convolved to it."""
    out = cube["sci"].copy()
    for k, wave in enumerate(cube["wave"]):
        width = psf(wave)
        if width < target and np.isfinite(out[k]).any():
            kernel = Gaussian2DKernel(np.sqrt(target**2 - width**2) / FWHM / cube["pixel"])
            out[k] = convolve(cube["sci"][k], kernel, nan_treatment="interpolate",
                              preserve_nan=True, boundary="extend")
    return out


def extract(cube, centre, apertures, radius=0.3, psf_target=None, min_coverage=0.9, psf=mrs_psf_fwhm):
    """Spectra (Jy) in circular apertures of ``radius`` arcsec.

    apertures   : {name: (east, north)} offsets from ``centre`` in arcsec
    psf_target  : common PSF FWHM (arcsec); None leaves the cube as it is
    min_coverage: slices with a smaller fraction of valid aperture area become NaN

    Errors are the ERR plane added in quadrature. They ignore the correlation between
    neighbouring pixels of a drizzled cube, so they are lower limits.
    """
    sci = cube["sci"] if psf_target is None else match_psf(cube, psf_target, psf)
    to_jy = cube["omega"] * 1e6                                 # MJy/sr per pixel -> Jy
    valid = np.isfinite(sci)
    out = {}
    for name, (east, north) in apertures.items():
        x0, y0 = cube["wcs"].world_to_pixel(centre.spherical_offsets_by(east * u.arcsec, north * u.arcsec))
        w = aperture_weights(sci.shape[1:], x0, y0, radius / cube["pixel"])
        if w.sum() == 0:
            raise ValueError(f"aperture {name} lies outside {cube['path']}")
        full = np.pi * (radius / cube["pixel"])**2
        coverage = (valid * w).sum(axis=(1, 2)) / w.sum() * min(1.0, w.sum() / (0.98 * full))
        flux = np.nansum(sci * w, axis=(1, 2)) * to_jy
        err = np.sqrt(np.nansum((cube["err"] * w)**2, axis=(1, 2))) * to_jy
        bad = coverage < min_coverage
        flux[bad] = err[bad] = np.nan
        out[name] = dict(wave=cube["wave"], flux=flux, err=err, coverage=coverage)
    return out


# ---------------------------------------------------------------- joining

def _median_flux(s, lo, hi):
    m = (s["wave"] >= lo) & (s["wave"] <= hi)
    return np.nanmedian(s["flux"][m]) if np.isfinite(s["flux"][m]).any() else np.nan


def stitch(spectra):
    """Join sub-band spectra, given in order of wavelength, at the middle of each overlap.

    No scaling is applied. Returns the spectrum as an (n, 3) array without NaN rows, and a list of
    (start, end, flux ratio later/earlier) for the overlaps.
    """
    pieces, overlaps = [], []
    for i, s in enumerate(spectra):
        lo, hi = -np.inf, np.inf
        if i > 0:
            lo = 0.5 * (spectra[i - 1]["wave"][-1] + s["wave"][0])
        if i < len(spectra) - 1:
            nxt = spectra[i + 1]
            hi = 0.5 * (s["wave"][-1] + nxt["wave"][0])
            a, b = nxt["wave"][0], s["wave"][-1]
            overlaps.append((a, b, _median_flux(nxt, a, b) / _median_flux(s, a, b)))
        m = (s["wave"] >= lo) & (s["wave"] < hi)
        pieces.append(np.c_[s["wave"][m], s["flux"][m], s["err"][m]])
    table = np.vstack(pieces)
    return table[np.isfinite(table).all(axis=1)], overlaps


def join(blue, red):
    """Scale ``blue`` to ``red`` by the median flux in their overlap and join them at its middle.

    Both are (n, 3) arrays. Returns the joined spectrum and the factor applied to ``blue``.
    """
    b = dict(wave=blue[:, 0], flux=blue[:, 1])
    r = dict(wave=red[:, 0], flux=red[:, 1])
    lo, hi = r["wave"][0], b["wave"][-1]
    if lo >= hi:
        raise ValueError("the two spectra do not overlap")
    scale = _median_flux(r, lo, hi) / _median_flux(b, lo, hi)
    middle = 0.5 * (lo + hi)
    left = blue[blue[:, 0] < middle] * [1, scale, scale]
    full = np.vstack([left, red[red[:, 0] >= middle]])
    return full[np.isfinite(full).all(axis=1)], scale


def line_redshift(wave, flux, rest=NEII, window=(12.84, 12.93)):
    """Redshift from the centroid of one emission line (Gaussian + straight line in ``window``)."""
    m = (wave > window[0]) & (wave < window[1]) & np.isfinite(flux)
    x, y = wave[m], flux[m]
    mid = np.mean(window)

    def model(x, a, c, s, b0, b1):
        return a * np.exp(-0.5 * ((x - c) / s)**2) + b0 + b1 * (x - mid)

    base = np.median(y)
    best, _ = curve_fit(model, x, y, p0=[y.max() - base, x[np.argmax(y)], 0.003, base, 0])
    return best[1] / rest - 1


# ---------------------------------------------------------------- files and command line

def save(path, table):
    np.savetxt(path, table, fmt="%.9e", header="wave_um flux_Jy err_Jy")


def parse_aperture(text):
    name, _, offsets = text.partition(":")
    try:
        east, north = (float(v) for v in offsets.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME:DX,DY") from None
    return name, (east, north)


def run_extract(args):
    cubes = sorted((read_cube(p) for p in args.cubes), key=lambda c: c["wave"][0])
    centre = SkyCoord(args.centre, unit=(u.hourangle, u.deg) if any(c in args.centre for c in ":hms") else u.deg)
    if not args.fixed:
        centre = find_centre(cubes[0], centre)
    print("centre:", centre.to_string("hmsdms", precision=4))
    apertures = dict(args.aperture or [("centre", (0.0, 0.0))])
    bands = []
    for cube in cubes:
        bands.append(extract(cube, centre, apertures, args.radius, args.psf, args.min_coverage))
        print(f"  {os.path.basename(cube['path'])}: {cube['wave'][0]:.2f}-{cube['wave'][-1]:.2f} um")
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for name in apertures:
        table, overlaps = stitch([b[name] for b in bands])
        path = os.path.join(args.out, f"{name}.dat")
        save(path, table)
        rows += [[name, f"{a:.3f}", f"{b:.3f}", f"{r:.4f}"] for a, b, r in overlaps]
        print(f"  {name}: {len(table)} points -> {path}")
    if rows:
        with open(os.path.join(args.out, "overlaps.csv"), "w", newline="") as fh:
            csv.writer(fh).writerows([["aperture", "start_um", "end_um", "flux_ratio"]] + rows)


def run_join(args):
    full, scale = join(np.loadtxt(args.blue), np.loadtxt(args.red))
    save(args.out, full)
    print(f"{args.blue} scaled by {scale:.4f}; {len(full)} points -> {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract", help="aperture spectra from the cubes of one instrument")
    e.add_argument("cubes", nargs="+", help="*_s3d.fits cubes, one per sub-band, in any order")
    e.add_argument("--centre", required=True, help='approximate source position, e.g. "10h00m00.0s -20d00m00s"')
    e.add_argument("--fixed", action="store_true", help="use --centre as given, without the centroid fit")
    e.add_argument("--aperture", action="append", type=parse_aperture, metavar="NAME:DX,DY",
                   help="aperture offset from the centre in arcsec (east, north); repeat for more")
    e.add_argument("--radius", type=float, default=0.3, help="aperture radius in arcsec (default 0.3)")
    e.add_argument("--psf", type=float, help="convolve sharper slices to this PSF FWHM in arcsec")
    e.add_argument("--min-coverage", type=float, default=0.9,
                   help="smallest valid fraction of the aperture (default 0.9)")
    e.add_argument("--out", default="spectra", help="output folder (default: spectra)")
    e.set_defaults(run=run_extract)
    j = sub.add_parser("join", help="scale a blue spectrum to a red one and join them")
    j.add_argument("blue")
    j.add_argument("red")
    j.add_argument("--out", required=True)
    j.set_defaults(run=run_join)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
