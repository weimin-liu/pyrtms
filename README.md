# pyrtms

## Installation

Run `python -m pip install .` from the checkout for the reader, peak
processing, and Shiny app. HDF5 export is optional. To enable it,
run `python -m pip install '.[hdf5]'` in the same environment.

## Read saved DataAnalysis lock-mass calibration

```python
from pyrtms.rtmsBrukerMCFReader import RtmsBrukerMCFReader

reader = RtmsBrukerMCFReader.from_dir(r"D:\data\sample.i.d", calibration="dataanalysis")
try:
    mz, intensity = reader.get_spectrum(0)
    x, y = reader.xy[0]
finally:
    reader.close()
```

This mode reads saved per-scan coefficients directly from `Calibrator.ami`
and uses `ImagingInfo.xml` to match them to the MCF profile spectra.
It supports the FTMS mode-4 and mode-5 lock-mass records verified with Compass
DataAnalysis 5.0. It raises an error if the files, scan mapping, or
calibration format are unsupported. The default `calibration="acquisition"`
uses the acquisition calibration.

Use the m/z array returned for each pixel. Calling the pyrtms
`Pipeline.process()` calibration workflow afterward would apply an additional
mass shift.

## Read Bruker's stored signal-to-noise ratios

```python
mz, intensity, snr = reader.get_centroid_spectrum(0)
```

For Bruker imaging peak databases with schema 1.2, this reads the
acquisition centroid peaks and their SNR from `peaks.sqlite`. It applies
the selected reader calibration to the centroid m/z values. The intensity
and SNR remain the stored acquisition values. Missing SNR is represented
by NaN. `get_spectrum()` still returns the profile m/z and intensity arrays,
and `pick_spectrum(min_snr=...)` still uses the OpenMS threshold.

## Estimate SNR for a calibrated profile peak

```python
peak = reader.get_profile_peak(0, target_mz=185.0425, tolerance=0.005)
if peak is not None:
    mz, intensity, snr_estimate = peak
```

This picks the highest local apex in the calibrated profile, including
peaks absent from the acquisition centroid list. The estimated SNR is
the apex intensity divided by the median profile intensity within
`noise_half_width` of the target (default ±0.1 Da), excluding the peak
search window. This uses a local median estimate, which can differ from
the SNR reported by Bruker's peak picking.
