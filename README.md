# jwst-ifu-extract

Aperture spectra from JWST integral-field cubes: MIRI MRS and NIRSpec level-3 `*_s3d.fits` files.

The script

1. finds the source centre by fitting a Gaussian on a tilted plane to a continuum image,
2. can convolve every slice to one common PSF width, so that an aperture covers the same region at all wavelengths,
3. sums the flux in circular apertures placed at offsets from the centre, with sub-pixel weights and a check for missing pixels,
4. joins the sub-bands in the middle of their overlaps and writes the flux ratio in every overlap,
5. can scale a NIRSpec spectrum to a MIRI spectrum and join the two.

![Spectra of a synthetic point source](https://raw.githubusercontent.com/atul10j/jwst-ifu-extract/main/example.png)

## Install

Python 3.9 or later:

```
pip install jwst-ifu-extract
```

## Use

```
jwst-ifu-extract extract ch*_s3d.fits --centre "10h00m00.0s +02d00m00s" \
    --aperture Nucleus:0,0 --aperture Knot:0.1,-1.3 --radius 0.3 --psf 0.55 --out miri

jwst-ifu-extract join nirspec/Nucleus.dat miri/Nucleus.dat --out Nucleus.dat
```

`--centre` is an approximate position; the fit refines it on the cube with the shortest wavelengths (`--fixed` switches
this off). Offsets are in arcsec, positive to the east and to the north. Run NIRSpec and MIRI separately, so that each
instrument is centred on its own image. The output has three columns: observed wavelength (µm), flux density (Jy) and error (Jy).

The functions can also be used from Python:

```python
import ifu_extract as ix
from astropy.coordinates import SkyCoord

cube = ix.read_cube("ch3-short_s3d.fits")
centre = ix.find_centre(cube, SkyCoord("10h00m00.0s +02d00m00s"))
spectrum = ix.extract(cube, centre, {"Nucleus": (0, 0)}, radius=0.3, psf_target=0.7)["Nucleus"]
```

In a copy of this repository, `python example.py` (needs matplotlib) builds three synthetic cubes and extracts two spectra from them.

## Notes

- The PSF width is that of the MIRI MRS, FWHM = 0.033 λ + 0.106 arcsec with λ in µm ([Law et al. 2023](https://doi.org/10.3847/1538-3881/acdddc)).
  It is also applied to NIRSpec cubes unless another function is passed as `psf`.
- Slices whose PSF is already wider than `--psf` are left unchanged.
- No aperture correction is applied. For a point source, flux outside the aperture is lost.
- Errors are the ERR plane added in quadrature. Neighbouring pixels of a drizzled cube are correlated, so the real errors are larger.
- Cubes must have a linear wavelength axis, that is, one cube per sub-band.

## Tests

```
git clone https://github.com/atul10j/jwst-ifu-extract.git
cd jwst-ifu-extract
pip install -e ".[test]"
pytest
```

## Author

Atul Kumar Singh

## License

MIT, see `LICENSE`.
