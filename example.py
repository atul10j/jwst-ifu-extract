"""Make three overlapping synthetic cubes of a point source and extract two spectra from them."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

import ifu_extract as ix

RA, DEC, PIXEL = 150.0, 2.0, 0.13                    # degrees, degrees, arcsec
OMEGA = (PIXEL / 206264.806)**2                      # sr per pixel


def source_flux(wave, z=0.005):
    """Flux density (Jy) of the test source: power law plus a [Ne II] line."""
    line = 0.05 * np.exp(-0.5 * ((wave - ix.NEII * (1 + z)) / 0.004)**2)
    return 0.02 * (wave / 10)**1.5 + line


def make_cube(path, start, end, step=0.002, size=61, fwhm=ix.mrs_psf_fwhm, offset=(0.0, 0.0), noise=0.0, seed=1):
    """Write a cube with a Gaussian point source ``offset`` arcsec (east, north) from (RA, DEC)."""
    wave = np.arange(start, end, step)
    mid = size // 2
    yy, xx = np.mgrid[:size, :size]
    x0, y0 = mid - offset[0] / PIXEL, mid + offset[1] / PIXEL
    cube = np.empty((len(wave), size, size), np.float32)
    for k, w in enumerate(wave):
        s = fwhm(w) / ix.FWHM / PIXEL
        cube[k] = (source_flux(w) / (2 * np.pi * s**2) * np.exp(-((xx - x0)**2 + (yy - y0)**2) / (2 * s**2))
                   / OMEGA / 1e6)
    err = np.full_like(cube, max(noise, 1e-3))
    if noise:
        cube += np.random.default_rng(seed).normal(0, noise, cube.shape).astype(np.float32)
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"], h["CTYPE3"] = "RA---TAN", "DEC--TAN", "WAVE"
    h["CUNIT1"], h["CUNIT2"], h["CUNIT3"] = "deg", "deg", "um"
    h["CRVAL1"], h["CRVAL2"], h["CRVAL3"] = RA, DEC, wave[0]
    h["CRPIX1"], h["CRPIX2"], h["CRPIX3"] = mid + 1, mid + 1, 1
    h["CDELT1"], h["CDELT2"], h["CDELT3"] = -PIXEL / 3600, PIXEL / 3600, step
    h["PIXAR_SR"] = OMEGA
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(cube, h, "SCI"),
                  fits.ImageHDU(err, h, "ERR")]).writeto(path, overwrite=True)
    return wave


if __name__ == "__main__":
    os.makedirs("example_cubes", exist_ok=True)
    paths = []
    for i, (a, b) in enumerate([(11.55, 12.6), (12.4, 13.47), (13.3, 14.2)]):
        paths.append(f"example_cubes/band{i + 1}_s3d.fits")
        make_cube(paths[-1], a, b, noise=20.0, seed=i)
    ix.main(["extract", *paths, "--centre", f"{RA} {DEC}", "--aperture", "Source:0,0",
             "--aperture", "Offset:0.4,0.0", "--radius", "0.4", "--out", "example_spectra"])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for name in ("Source", "Offset"):
        t = np.loadtxt(f"example_spectra/{name}.dat")
        ax.plot(t[:, 0], t[:, 1] * 1e3, lw=0.8, label=name)
        if name == "Source":
            print(f"redshift from [Ne II]: {ix.line_redshift(t[:, 0], t[:, 1]):.5f} (input 0.00500)")
    ax.set_xlabel("Wavelength (µm)")
    ax.set_ylabel("Flux density (mJy)")
    ax.set_title("Synthetic point source, r = 0.4 arcsec apertures", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("example.png", dpi=130)
