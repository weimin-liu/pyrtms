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
