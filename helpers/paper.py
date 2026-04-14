"""
paper.py — RA4 photographic paper model

Nine CSV files per paper, three per emulsion layer (RED, GREEN, BLUE):
  curve_CHANNEL.csv        log10-exposure vs density (H&D curve)
  dye_CHANNEL.csv          wavelength (nm) vs diffuse spectral density
  sensitivity_CHANNEL.csv  wavelength (nm) vs log10 spectral sensitivity

RA4 channel convention:
  RED layer   -> cyan dye   (absorbs red)
  GREEN layer -> magenta dye (absorbs green)
  BLUE layer  -> yellow dye  (absorbs blue)
"""

from pathlib import Path

import numpy as np

from helpers.spectrum import Spectrum

CHANNELS = ("RED", "GREEN", "BLUE")


class CharacteristicCurves:
    """
    H&D characteristic curves for the three emulsion layers.

    Maps log10-exposure -> density via linear interpolation.
    Values outside the measured range are clamped to boundary densities.

    Attributes
    ----------
    curves : dict[str, ndarray]  — raw (N, 2) arrays per channel
    Dmax   : dict[str, float]    — max density per channel
    """

    def __init__(self, curve_paths):
        self.curves = {}
        self.Dmax   = {}
        for ch in CHANNELS:
            path = Path(curve_paths[ch])
            if not path.exists():
                raise FileNotFoundError(f"Curve file not found for {ch}: {path}")
            data = np.genfromtxt(path, delimiter=",")
            if data.ndim != 2 or data.shape[1] < 2:
                raise ValueError(f"Expected (N,2) in {path}; got {data.shape}.")
            order           = np.argsort(data[:, 0])
            self.curves[ch] = data[order]
            self.Dmax[ch]   = float(np.max(data[:, 1]))

    def get_density(self, channel, log_exposure):
        """Interpolate density from log10-exposure for channel."""
        c = self.curves[channel]
        return np.interp(log_exposure, c[:, 0], c[:, 1])


class Paper:
    """
    Spectral model of a colour photographic paper loaded from CSV files.

    Attributes
    ----------
    name                      : str
    spectral_dye_density      : dict[str, Spectrum]  (RED, GREEN, BLUE)
    spectral_sensitivity_linear : dict[str, Spectrum]
    characteristic_curves     : CharacteristicCurves
    """

    def __init__(self, paper_dir):
        paper_dir = Path(paper_dir)
        if not paper_dir.is_dir():
            raise FileNotFoundError(f"Paper directory not found: {paper_dir}")
        self.name                      = paper_dir.name
        self.spectral_dye_density      = {}
        self.spectral_sensitivity_linear = {}
        curve_paths = {}

        for ch in CHANNELS:
            dye_path   = paper_dir / f"dye_{ch}.csv"
            sens_path  = paper_dir / f"sensitivity_{ch}.csv"
            curve_path = paper_dir / f"curve_{ch}.csv"
            for p in (dye_path, sens_path, curve_path):
                if not p.exists():
                    raise FileNotFoundError(
                        f"Missing: {p}\n"
                        f"Paper dir must contain dye_CHANNEL.csv, "
                        f"sensitivity_CHANNEL.csv, curve_CHANNEL.csv "
                        f"for CHANNEL in {{RED, GREEN, BLUE}}."
                    )
            dye_raw = np.genfromtxt(dye_path, delimiter=",")
            _check_shape(dye_raw, dye_path)
            self.spectral_dye_density[ch] = Spectrum(
                dye_raw[:, 0], dye_raw[:, 1], interpolation_step=1
            )
            sens_raw     = np.genfromtxt(sens_path, delimiter=",")
            _check_shape(sens_raw, sens_path)
            linear_values = np.power(10.0, sens_raw[:, 1])
            self.spectral_sensitivity_linear[ch] = Spectrum(
                sens_raw[:, 0], linear_values, interpolation_step=1
            )
            curve_paths[ch] = curve_path

        self.characteristic_curves = CharacteristicCurves(curve_paths)


def _check_shape(arr, path):
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2-column CSV at {path}; got shape {arr.shape}.")
