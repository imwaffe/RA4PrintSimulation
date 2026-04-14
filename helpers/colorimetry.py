"""
colorimetry.py — CIE colour science primitives

SpectrumConverter : reflectance -> CIE XYZ via CMF integration
Bradford          : chromatic adaptation transform
ColorSpace        : XYZ -> sRGB (hard-coded IEC 61966-2-1, gamma 2.2)
"""

from pathlib import Path

import numpy as np

from helpers.definitions import CMF
from helpers.spectrum import Spectrum

CMF_PATH_DEG2_2012 = CMF.DEG_2_2012.value


class SpectrumConverter:
    """
    Convert a Spectrum to CIE XYZ using a CMF and optional illuminant.

    The CMF CSV must have columns: wavelength, X-bar, Y-bar, Z-bar.
    CMFs are pre-multiplied by the illuminant and normalised so that Y = 1
    for the perfect diffuser under that illuminant.

    Parameters
    ----------
    cmf_path  : str  — path to the CMF CSV
    illuminant : Spectrum or float — default 1.0 (equal-energy illuminant E)
    """

    def __init__(self, cmf_path, illuminant=1.0):
        self.cmf_y = Spectrum.from_csv(cmf_path, data_column=2) * illuminant
        norm       = self.cmf_y.integrate()
        self.cmf_y = self.cmf_y / norm
        self.cmf_x = Spectrum.from_csv(cmf_path, data_column=1) * illuminant / norm
        self.cmf_z = Spectrum.from_csv(cmf_path, data_column=3) * illuminant / norm

    def to_xyz(self, spectrum):
        """
        Compute CIE XYZ from spectrum.

        X = integral(x_bar * R), Y = integral(y_bar * R), Z = integral(z_bar * R)
        (CMFs are already illuminant-weighted and normalised.)

        Returns ndarray shape (3,) for a single spectrum, (N,3) or (R,C,3) for multi.
        """
        x_ = (self.cmf_x * spectrum).integrate()
        y_ = (self.cmf_y * spectrum).integrate()
        z_ = (self.cmf_z * spectrum).integrate()
        if np.isscalar(x_):
            return np.array([x_, y_, z_], dtype=float)
        return np.stack([x_, y_, z_], axis=-1)


_BRADFORD_FORWARD = np.array([
    [ 0.8951,  0.2664, -0.1614],
    [-0.7502,  1.7135,  0.0367],
    [ 0.0389, -0.0685,  1.0296],
])
_BRADFORD_BACKWARD = np.array([
    [ 0.9869929, -0.1470543,  0.1599627],
    [ 0.4323053,  0.5183603,  0.0492912],
    [-0.0085287,  0.0400428,  0.9684867],
])


class Bradford:
    """
    Bradford chromatic adaptation transform (CAT).

    Adapts XYZ colours from a source white point to a destination white point.

    M = M_bwd @ diag(rho_dst / rho_src) @ M_fwd
    """

    def __init__(self, source, dest):
        source = np.array(source, dtype=float) / np.array(source, dtype=float)[1]
        dest   = np.array(dest,   dtype=float) / np.array(dest,   dtype=float)[1]
        rho_src = _BRADFORD_FORWARD @ source
        rho_dst = _BRADFORD_FORWARD @ dest
        D = np.diag(rho_dst / rho_src)
        self.mat          = (_BRADFORD_BACKWARD @ D) @ _BRADFORD_FORWARD
        self.backward_mat = np.linalg.inv(self.mat)

    def forward(self, xyz):
        """Source -> destination white point."""
        xyz   = np.asarray(xyz, dtype=float)
        shape = xyz.shape
        return (xyz.reshape(-1, 3) @ self.mat.T).reshape(shape)

    def backward(self, xyz):
        """Destination -> source white point."""
        xyz   = np.asarray(xyz, dtype=float)
        shape = xyz.shape
        return (xyz.reshape(-1, 3) @ self.backward_mat.T).reshape(shape)


# IEC 61966-2-1 sRGB (D65 white point)
_SRGB_MATRIX = np.array([
    [ 3.2404542, -1.5371385, -0.4985314],
    [-0.9692660,  1.8760108,  0.0415560],
    [ 0.0556434, -0.2040259,  1.0572252],
], dtype=float)
_SRGB_WHITE_POINT = [0.95047, 1.0, 1.08883]
_SRGB_GAMMA       = 2.2


class ColorSpace:
    """
    CIE XYZ -> sRGB colour space (IEC 61966-2-1, gamma 2.2).

    Attributes: mat, inv_mat, WHITE_POINT, gamma
    """

    def __init__(self):
        self.mat         = _SRGB_MATRIX
        self.inv_mat     = np.linalg.inv(_SRGB_MATRIX)
        self.WHITE_POINT = _SRGB_WHITE_POINT
        self.gamma       = _SRGB_GAMMA

    def xyz2lin_rgb(self, xyz, norm_y=1.0):
        """XYZ -> linear sRGB."""
        xyz   = np.asarray(xyz, dtype=float)
        shape = xyz.shape
        return ((xyz.reshape(-1, 3) / norm_y) @ self.mat.T).reshape(shape)

    def xyz2rgb(self, xyz, bit_depth=0):
        """XYZ -> gamma-encoded sRGB. bit_depth=0 returns float [0,1]."""
        lin_rgb = np.clip(self.xyz2lin_rgb(xyz), 0.0, None)
        rgb     = np.power(lin_rgb, 1.0 / self.gamma)
        if bit_depth == 0:
            return rgb
        max_v   = 2**bit_depth - 1
        rgb_q   = np.clip(np.round(rgb * max_v), 0, max_v)
        if bit_depth <= 8:  return rgb_q.astype(np.uint8)
        if bit_depth <= 16: return rgb_q.astype(np.uint16)
        return rgb_q.astype(np.uint64)
