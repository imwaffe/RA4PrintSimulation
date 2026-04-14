"""
spectrum.py — Spectral data container and arithmetic
"""

import csv
import operator
from operator import truediv

import numpy as np


class Spectrum:
    """
    A container for spectral data associated with a wavelength grid.

    The spectral axis is always axis 0:
      (L,)      — a single spectrum sampled at L wavelengths.
      (L, N)    — N spectra, each sampled at L wavelengths.
      (L, R, C) — a hyperspectral image of R x C pixels.

    Arithmetic operators (+, -, *, /) work pointwise between two Spectrum
    objects or between a Spectrum and a scalar.  When the two operands have
    different grids the right-hand operand is resampled to match the left-hand
    grid via linear interpolation (apply_bands_to).
    """

    def __init__(self, bands, data, interpolation_step=-1):
        bands = np.array(bands)
        data  = np.array(data)
        if interpolation_step == -1:
            self.bands = bands
            self.data  = data
        else:
            self.bands, self.data = self.interpolate_spectrum(bands, data, interpolation_step)

    # ------------------------------------------------------------------
    # Internal pointwise operation
    # ------------------------------------------------------------------

    def pointwise_math(self, other, operation):
        if self.data.shape[1:] != other.data.shape[1:] and other.data.shape[1:] != ():
            raise ValueError(
                "Given spectrum must either contain only 1 spectrum data or "
                "have the exact same shape as the spectrum on which the method is called"
            )
        if not np.array_equal(self.bands, other.bands):
            raise ValueError(
                "The bands of the given spectrum must be equal to the bands of "
                "the spectrum on which the method is called. "
                "Consider using `apply_bands_to`."
            )
        if other.data.shape[1:] == (1,):
            other_data = np.broadcast_to(other.data, self.data.shape)
        else:
            other_data = other.data
        return Spectrum(self.bands, operation(self.data, other_data))

    # ------------------------------------------------------------------
    # Arithmetic operators
    # ------------------------------------------------------------------

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return Spectrum(self.bands, self.data * other)
        if isinstance(other, Spectrum):
            return self.pointwise_math(self.apply_bands_to(other), operator.mul)
        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

    def __add__(self, other):
        if isinstance(other, (int, float)):
            return Spectrum(self.bands, self.data + other)
        if isinstance(other, Spectrum):
            return self.pointwise_math(self.apply_bands_to(other), operator.add)
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, (int, float)):
            return Spectrum(self.bands, self.data - other)
        if isinstance(other, Spectrum):
            return self.pointwise_math(self.apply_bands_to(other), operator.sub)
        return NotImplemented

    def __rsub__(self, other):
        if isinstance(other, (int, float)):
            return Spectrum(self.bands, other - self.data)
        if isinstance(other, Spectrum):
            return self.apply_bands_to(other).pointwise_math(self, operator.sub)
        return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return Spectrum(self.bands, truediv(self.data, other))
        if isinstance(other, Spectrum):
            return self.pointwise_math(self.apply_bands_to(other), operator.truediv)
        return NotImplemented

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return Spectrum(self.bands, truediv(other, self.data))
        if isinstance(other, Spectrum):
            return self.apply_bands_to(other).pointwise_math(self, operator.truediv)
        return NotImplemented

    # ------------------------------------------------------------------
    # Iteration / indexing helpers
    # ------------------------------------------------------------------

    def __iter__(self):
        return iter(self.data.flatten())

    def __len__(self):
        return self.data.size

    def __getitem__(self, item):
        if not isinstance(item, tuple):
            item = (item,)
        new_item = (slice(None),) + item
        return Spectrum(self.bands, self.data[new_item])

    # ------------------------------------------------------------------
    # Resampling
    # ------------------------------------------------------------------

    def apply_bands_to(self, other):
        """
        Resample other onto self.bands using linear interpolation.
        Values outside the range of other.bands are set to zero.
        """
        original_shape = other.data.shape

        if len(other.bands) == other.data.shape[0]:
            reshaped = other.data.reshape(len(other.bands), -1)
        elif len(other.bands) == other.data.shape[-1]:
            reshaped = other.data.T.reshape(len(other.bands), -1)
        else:
            raise ValueError("Shape of `other.data` is incompatible with `other.bands`.")

        interpolated = np.array([
            np.interp(self.bands, other.bands, reshaped[:, i], left=0, right=0)
            for i in range(reshaped.shape[1])
        ])

        if len(other.bands) == original_shape[0]:
            interpolated = interpolated.T.reshape((len(self.bands),) + original_shape[1:])
        elif len(other.bands) == original_shape[-1]:
            interpolated = interpolated.reshape(original_shape[:-1] + (len(self.bands),))

        return Spectrum(self.bands, interpolated)

    # ------------------------------------------------------------------
    # Numerical integration
    # ------------------------------------------------------------------

    def integrate(self):
        """
        Integrate using the trapezoidal rule along the spectral axis (axis 0).
        Returns a scalar for (L,), a 1-D array for (L, N), or (R, C) for (L, R, C).
        """
        dbands    = np.diff(self.bands)
        data_mid  = (self.data[1:] + self.data[:-1]) / 2
        dbands_bc = dbands.reshape((-1,) + (1,) * (data_mid.ndim - 1))
        return np.sum(data_mid * dbands_bc, axis=0)

    # ------------------------------------------------------------------
    # Data access with optional interpolation
    # ------------------------------------------------------------------

    def get_data(self, bands=None):
        if bands is None:
            return self.data

        L = len(self.bands)
        original_shape = self.data.shape

        def _reshape(arr):
            return arr.reshape(L, -1)

        if isinstance(bands, (int, float)):
            idx = np.where(np.isclose(self.bands, bands, atol=1e-12))[0]
            if len(idx):
                return self.data[idx[0]]
            data_2d = _reshape(self.data)
            out = np.array([np.interp(bands, self.bands, data_2d[:, i])
                            for i in range(data_2d.shape[1])])
            return out[0] if len(original_shape) == 1 else out.reshape(original_shape[1:])

        if isinstance(bands, (range, np.ndarray)):
            new_bands = np.array(list(bands), dtype=float)
            if new_bands.size == 0:
                return np.empty((0,) + original_shape[1:], dtype=float)
            data_2d = _reshape(self.data)
            out = np.array([np.interp(new_bands, self.bands, data_2d[:, i])
                            for i in range(data_2d.shape[1])]).T
            return out.reshape((new_bands.size,) + original_shape[1:])

        raise TypeError(
            "Unsupported type for `bands`. "
            "Must be None, a scalar (int/float), a range, or a NumPy array."
        )

    # ------------------------------------------------------------------
    # Class-level helpers
    # ------------------------------------------------------------------

    @staticmethod
    def interpolate_spectrum(bands, data, interpolation_step=1):
        """Resample spectral data to a uniform wavelength grid."""
        if interpolation_step <= 0:
            raise ValueError("interpolation_step must be > 0.")
        if len(bands) not in data.shape:
            raise ValueError(
                f"One dimension of `data` must match len(bands)={len(bands)}; "
                f"got data.shape={data.shape}."
            )
        new_bands     = np.arange(bands[0], bands[-1] + interpolation_step, interpolation_step)
        original_shape = data.shape
        reshaped       = data.reshape(len(bands), -1)
        interp = np.array([
            np.interp(new_bands, bands, reshaped[:, i])
            for i in range(reshaped.shape[1])
        ])
        interp = interp.T.reshape((len(new_bands),) + original_shape[1:])
        return new_bands, interp

    @staticmethod
    def from_csv(filename, data_column=-1, interpolation_step=-1):
        """
        Construct a Spectrum from a CSV file.
        Column 0 = wavelength; data_column selects which column to read as data
        (1-based; -1 reads all columns from 1 onward).
        """
        if data_column == 0:
            raise ValueError("data_column must be >= 1; column 0 holds wavelength values.")
        with open(filename, newline="") as f:
            rows = list(csv.reader(f, delimiter=","))
        if not rows:
            raise ValueError(f"CSV file is empty: {filename}")
        n_cols = len(rows[0])
        bands  = np.array([float(r[0]) for r in rows], dtype=float)
        if data_column != -1:
            if data_column >= n_cols:
                raise ValueError(f"data_column={data_column} out of range (max={n_cols - 1}).")
            data = np.array([float(r[data_column]) for r in rows], dtype=float)
        else:
            if n_cols < 2:
                raise ValueError("CSV must have at least 2 columns.")
            data = np.array(
                [[float(r[c]) for r in rows] for c in range(1, n_cols)], dtype=float
            )
        return Spectrum(bands, data, interpolation_step)

    @staticmethod
    def gen_bands(start_nm, end_nm, step_nm=1):
        """Generate a uniform wavelength array from start_nm to end_nm (inclusive)."""
        return np.array(range(start_nm, end_nm + step_nm, step_nm))
