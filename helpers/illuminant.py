"""
illuminant.py — CIE standard illuminants

D-series (CIE 15:2004 §3.1): SPD reconstructed from S0/S1/S2 basis functions.
A-series (CIE 15:2004 §3.2): Planckian radiator, normalised at 560 nm.
"""

from pathlib import Path

import numpy as np

from helpers.definitions import ILLUMINANT_D
from helpers.spectrum import Spectrum

_RSRC    = Path(__file__).parent / "resources" / "illuminants"
_S0_PATH = ILLUMINANT_D.S0.value
_S1_PATH = ILLUMINANT_D.S1.value
_S2_PATH = ILLUMINANT_D.S2.value


class StandardIlluminant(Spectrum):
    """
    A CIE standard illuminant as a spectral power distribution.

    Do not instantiate directly — use the class-method factories:
      illuminant_d(bands, cct)
      illuminant_a(bands, cct)
      illuminant_d50(bands)
      illuminant_d65(bands)

    Attributes
    ----------
    CCT   : float  — correlated colour temperature (K)
    XYZ   : ndarray shape (3,) — tristimulus values (Y=1)
    xyY   : list[float] — [x, y, Y] chromaticity
    """

    _SECRET = object()

    def __init__(self, spectrum, cct, _key):
        if _key is not StandardIlluminant._SECRET:
            raise RuntimeError(
                "StandardIlluminant cannot be instantiated directly. "
                "Use illuminant_d(), illuminant_a(), illuminant_d50(), or illuminant_d65()."
            )
        super().__init__(spectrum.bands, spectrum.data)
        self.CCT = cct

        from helpers.colorimetry import SpectrumConverter, CMF_PATH_DEG2_2012
        conv     = SpectrumConverter(CMF_PATH_DEG2_2012, self)
        self.XYZ = conv.to_xyz(Spectrum(self.bands, np.ones_like(self.data)))
        self.xyY = [
            self.XYZ[0] / self.XYZ.sum(),
            self.XYZ[1] / self.XYZ.sum(),
            self.XYZ[1],
        ]

    @classmethod
    def illuminant_d(cls, bands, cct):
        """
        CIE D-series illuminant at cct Kelvin (valid range 4000–25000 K).

        SPD = (S0 + M1*S1 + M2*S2) / 100
        where M1, M2 are computed from the CIE chromaticity of the daylight locus.
        """
        if not 4000 <= cct <= 25000:
            raise ValueError(f"D illuminant CCT must be in [4000, 25000] K; got {cct}.")
        if min(bands) < 300 or max(bands) > 830:
            raise ValueError("D illuminant is defined between 300 nm and 830 nm.")

        s0 = Spectrum(np.array(bands), Spectrum.from_csv(_S0_PATH, data_column=1).get_data(bands))
        s1 = Spectrum(np.array(bands), Spectrum.from_csv(_S1_PATH, data_column=1).get_data(bands))
        s2 = Spectrum(np.array(bands), Spectrum.from_csv(_S2_PATH, data_column=1).get_data(bands))

        if cct <= 7000:
            x_d = (0.244063
                   + 0.09911 * 1e3 / cct
                   + 2.9678  * 1e6 / cct**2
                   - 4.6070  * 1e9 / cct**3)
        else:
            x_d = (0.237040
                   + 0.24748 * 1e3 / cct
                   + 1.9018  * 1e6 / cct**2
                   - 2.0064  * 1e9 / cct**3)

        y_d = -3.0 * x_d**2 + 2.870 * x_d - 0.275
        m_0 = 0.0241 + 0.2562 * x_d - 0.7341 * y_d
        m_1 = (-1.3515 - 1.7703 * x_d + 5.9114 * y_d) / m_0
        m_2 = ( 0.0300 - 31.4424 * x_d + 30.0717 * y_d) / m_0

        spd = (s0 + s1 * m_1 + s2 * m_2) / 100.0
        return cls(spd, cct, cls._SECRET)

    @classmethod
    def illuminant_a(cls, bands, cct=2848.0):
        """
        CIE A illuminant (Planckian radiator), normalised to 1 at 560 nm.

        S_A(lambda) = (560/lambda)^5 * (exp(c2/(T*560))-1) / (exp(c2/(T*lambda))-1)
        c2 = 14 350 000 nm·K
        """
        c2  = 14_350_000.0
        ref = 560.0
        data = np.array([
            (ref / wl)**5 * (np.exp(c2 / (cct * ref)) - 1) / (np.exp(c2 / (cct * wl)) - 1)
            for wl in bands
        ])
        return cls(Spectrum(np.array(bands, dtype=float), data), cct, cls._SECRET)

    @classmethod
    def illuminant_d50(cls, bands):
        """CIE D50 (~5003 K)."""
        return cls.illuminant_d(bands, 5002.35)

    @classmethod
    def illuminant_d65(cls, bands):
        """CIE D65 (~6504 K)."""
        return cls.illuminant_d(bands, 6502.9)
