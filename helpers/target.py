"""
target.py — Spectral colour target loader

Loads a rectangular grid of spectral reflectance patches from a JSON file.

JSON format:
  {
    "size": {
      "patches": {"rows": int, "columns": int},
      "basePatch": {"x": int, "y": int}
    },
    "patchData": {
      "wavelengths": [float, ...],
      "patch": [{"x": int, "y": int, "transmittances": [float, ...]}, ...]
    }
  }
"""

import json
from pathlib import Path

import numpy as np

from helpers.spectrum import Spectrum


class SpectralTarget(Spectrum):
    """
    A rectangular grid of spectral reflectance patches.

    Inherits from Spectrum; shape (L, rows, columns).

    Attributes: rows, columns, wavelengths, base_spectrum
    """

    def __init__(self, json_path):
        json_path = Path(json_path)
        if not json_path.exists():
            raise FileNotFoundError(f"Target descriptor not found: {json_path}")
        with open(json_path) as f:
            descriptor = json.load(f)

        patch_data       = descriptor["patchData"]
        size             = descriptor["size"]
        base_pos         = size["basePatch"]
        self.wavelengths = patch_data["wavelengths"]
        self.rows        = int(size["patches"]["rows"])
        self.columns     = int(size["patches"]["columns"])

        L       = len(self.wavelengths)
        patches = np.zeros((L, self.rows, self.columns), dtype=float)

        for patch in patch_data["patch"]:
            r, c = patch["y"], patch["x"]
            if 0 <= r < self.rows and 0 <= c < self.columns:
                patches[:, r, c] = patch["transmittances"]
            if r == base_pos["y"] and c == base_pos["x"]:
                self.base_spectrum = Spectrum(
                    np.array(self.wavelengths), patch["transmittances"], interpolation_step=1
                )

        super().__init__(np.array(self.wavelengths), patches, interpolation_step=1)

    def get_patch(self, row, col):
        """Return the Spectrum at (row, col). Raises IndexError if out of range."""
        if not (0 <= row < self.rows and 0 <= col < self.columns):
            raise IndexError(
                f"Patch ({row}, {col}) out of range "
                f"(grid: {self.rows} x {self.columns})."
            )
        return self[row, col]
