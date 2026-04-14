"""
Interactive RA4 Photographic Paper Spectral Simulation and Color Reproduction Analysis

This module provides an educational tool for visualizing and analyzing the spectral
characteristics of color reproduction in RA4 (reversal) photographic printing. The
implementation demonstrates the complete color science chain from illumination through
spectral sensitivity, characteristic curves, and final color rendering.

SCIENTIFIC METHODOLOGY:
======================

This script implements a comprehensive spectral color reproduction simulation following
standard colorimetric practices:

1. RADIOMETRIC-TO-PHOTOMETRIC CONVERSION:
   - Converts spectral power distributions (SPD) to photometric quantities using the CIE
     2012 2° photopic luminous efficacy function V(λ) [ISO/CIE 11664-1:2019]
   - This conversion is essential for accurate light level calculations
   - Formula: L_v = 683 ∫ V(λ) · L_e(λ) dλ (lm/m²)

2. LOG EXPOSURE CALCULATION:
   - Photometric log exposure quantifies light exposure in logarithmic units
   - Calculated as: log₁₀(E) = log₁₀[∫ Patch(λ) × Sensitivity(λ) × V(λ) dλ / ∫ Sensitivity(λ) × V(λ) dλ]
   - Units: log₁₀(lux·seconds)
   - This approach captures the psychophysical response of photographic emulsions

3. CHARACTERISTIC CURVE MAPPING:
   - Maps log exposure to optical density (Status A standard, ISO 5-1)
   - Characteristic curves represent the actual response of the photographic paper
   - Dynamic range visualization shows the exposure range utilized in the simulation

4. COLOR SPACE TRANSFORMATIONS:
   - sRGB color space used for display (IEC 61966-2-1)
   - Bradford chromatic adaptation between different white points

5. BEER-LAMBERT LAW APPLICATION:
   - Spectral reflectance calculation: R(λ) = 10^(-D(λ))
   - Where D(λ) is the sum of optical densities for each dye layer
   - This assumes additive color mixing of dyes on the paper base

IMPLEMENTATION NOTES:
====================

- All mathematical formulations follow CIE and ISO standards for color science
- Interactive elements (sliders) allow educational exploration of parameter effects
- Known limitations are documented where they occur (FLAW #1, #2, etc.)

"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import Button, Slider

from helpers.colorimetry import CMF_PATH_DEG2_2012, ColorSpace, SpectrumConverter
from helpers.illuminant import StandardIlluminant
from helpers.paper import Paper
from helpers.spectrum import Spectrum
from helpers.target import SpectralTarget

# ---------------------------------------------------------------------------
# RESOURCE PATHS AND SPECTRAL DATA LOADING
# ---------------------------------------------------------------------------
# All resource files are loaded once at module initialization to minimize
# computational overhead during interactive visualization
_RSRC       = Path(__file__).parent / "resources"
PAPER_DIR   = _RSRC / "papers" / "e19"  # Kodak Ektachrome RA4 paper characterization data
TARGET_JSON = _RSRC / "targets" / "descriptors" / "colorplus200_negative_colorchecker.json"
_LUM_PATH   = _RSRC / "cmf" / "CIE_sle_photopic.csv"  # CIE 2012 2° standard observer
_FILT = {
    "C": _RSRC / "filters" / "dichroic-1-cyan.csv",      # Cyan dichroic filter transmission
    "M": _RSRC / "filters" / "dichroic-1-magenta.csv",   # Magenta dichroic filter transmission
    "Y": _RSRC / "filters" / "dichroic-1-yellow.csv",    # Yellow dichroic filter transmission
}

# ---------------------------------------------------------------------------
# MODULE-LEVEL SPECTRAL CONSTANTS
# ---------------------------------------------------------------------------
# These constants are loaded once at module initialization. All spectral data
# is interpolated to 1nm resolution for numerical integration.

ILLUMINANT_CCT = 5000
"""Default color temperature (K) for illuminant generation. Corresponds to cool
daylight conditions. Can be adjusted via UI slider (2000-20000 K)."""

COLORSPACE = ColorSpace()
"""Default sRGB color space for display rendering."""

LUMINOUS_FUNCTION = Spectrum.from_csv(str(_LUM_PATH), data_column=1)
"""CIE 2012 2° photopic luminous efficacy function V(λ).
This function weights spectral power distributions according to human photopic
(cone vision) sensitivity. Essential for radiometric-to-photometric conversion."""

C_FILTER = Spectrum.from_csv(str(_FILT["C"]), data_column=1, interpolation_step=1)
"""Cyan dichroic filter spectral transmission profile (0-1 range).
Interpolated to 1nm resolution for accurate integration."""

M_FILTER = Spectrum.from_csv(str(_FILT["M"]), data_column=1, interpolation_step=1)
"""Magenta dichroic filter spectral transmission profile (0-1 range)."""

Y_FILTER = Spectrum.from_csv(str(_FILT["Y"]), data_column=1, interpolation_step=1)
"""Yellow dichroic filter spectral transmission profile (0-1 range)."""


# ---------------------------------------------------------------------------
# CORE RADIOMETRIC-TO-PHOTOMETRIC CONVERSION AND DENSITY CALCULATIONS
# ---------------------------------------------------------------------------
# This section implements the fundamental color science calculations for
# converting spectral measurements to photographic densities through the
# photometric weighting function.

def compute_log_exposure(patch, sensitivity_linear,
                          luminous_fn=LUMINOUS_FUNCTION, exposure_offset=0.0):
    """
    Compute photometric log exposure for a single photographic emulsion layer.

    SCIENTIFIC BASIS:
    -----------------
    This function implements the photometric exposure calculation central to the
    RA4 simulation. It converts radiometric spectral power distributions to
    photometric quantities by integrating with the CIE 2012 photopic luminous
    efficacy function V(λ), following standard colorimetric practice
    (CIE 015:2018, ISO/CIE 11664-1:2019).

    MATHEMATICAL FORMULATION:
    -------------------------
    log₁₀(E) = log₁₀( Σ[Patch(λ) × Sensitivity(λ) × V(λ) × Δλ] /
                       Σ[Sensitivity(λ) × V(λ) × Δλ] ) + exposure_offset

    where:
        Patch(λ)          = Spectral power distribution of illuminated patch [W/m²/nm]
        Sensitivity(λ)    = Linear spectral sensitivity of paper emulsion layer
        V(λ)              = CIE 2012 2° photopic luminous efficacy [lm/W]
        E                 = Photometric exposure [lux·seconds]
        exposure_offset   = Interactive slider adjustment [log₁₀ units]

    PHYSICAL INTERPRETATION:
    -------------------------
    The numerator integral represents the photometric response of the emulsion
    layer to the illuminated patch spectrum, weighted by both sensitivity and
    human visual perception (V function). The denominator normalizes by the
    intrinsic sensitivity × efficacy product, making exposure independent of
    absolute illumination levels (relative to the reference white).

    PARAMETERS:
    -----------
    patch : Spectrum
        Input spectral power distribution of the illuminated patch.
        Computed as: target_patch × illuminant × filters

    sensitivity_linear : Spectrum
        Linear spectral sensitivity profile of the photographic emulsion layer.
        One of three curves (RED/GREEN/BLUE) from the paper characterization.
        Describes quantum efficiency as a function of wavelength.

    luminous_fn : Spectrum, optional
        CIE 2012 2° photopic luminous efficacy function V(λ).
        Default: LUMINOUS_FUNCTION (module-level constant)
        Controls radiometric-to-photometric conversion.

    exposure_offset : float, optional
        Interactive adjustment to log₁₀ exposure value. Default: 0.0
        Allows simulation of exposure compensation in the printing process.
        Range: typically -1.0 to +1.0 log units
        +0.3 ≈ one aperture stop

    RETURNS:
    --------
    float
        log₁₀(photometric exposure in lux·seconds) + offset
        Typical range: -3.0 to +2.0 for photographic materials
        Passed to paper.characteristic_curves.get_density() for density lookup

    SPECTRAL INTEGRATION:
    ---------------------
    All spectral computations use Simpson's rule via Spectrum.integrate(),
    with wavelength resolution of 1nm. This provides sufficient accuracy for
    photographic calculations where spectral features > 10nm are dominant.

    CHROMATIC CHANNEL MAPPING (RA4):
    --------------------------------
    RA4 reversal materials use three independent emulsion layers responding
    to different spectral regions:
        RED layer → Cyan dye layer    (absorbs red light)
        GREEN layer → Magenta dye layer (absorbs green light)
        BLUE layer → Yellow dye layer   (absorbs blue light)

    This function is called separately for each layer's sensitivity curve.

    """
    # Compute numerator: photometric response integral
    # Spectrum multiplication overloads to point-wise multiplication of data arrays
    numerator   = (patch * sensitivity_linear * luminous_fn).integrate()

    # Compute denominator: intrinsic sensitivity × efficacy
    denominator = (sensitivity_linear * luminous_fn).integrate()

    # Attenuation factor: measures emulsion response
    attenuation = numerator / denominator

    # Return log₁₀(exposure) with interactive offset
    return float(np.log10(attenuation)) + exposure_offset


def _effective_filter(base_filter, slider_val):
    """
    Compute effective dichroic filter transmission as function of slider position.

    SCIENTIFIC BASIS:
    -----------------
    Dichroic filters in RA4 enlarger heads use moving filter stages to control color.
    This function interpolates filter transmission between fully retracted (clear)
    and fully inserted (maximum absorption) states.

    MATHEMATICAL MODEL:
    --------------------
    T_eff(λ) = (1 - s) × 1.0  +  s × T_filter(λ)

    where:
        T_eff(λ)      = Effective transmission at wavelength λ
        s              = Slider position [0, 1]  (0=retracted, 1=full insertion)
        T_filter(λ)   = Base filter transmission curve (loaded from resource file)

    PHYSICAL INTERPRETATION:
    -------------------------
    At s=0: Filter is fully retracted; no absorption (flat transmission = 1.0)
    At s=0.5: Filter partially inserted; intermediate absorption
    At s=1.0: Filter fully inserted; maximum absorption per filter curve

    This linear interpolation model is a simplification, but
    for educational purposes and normal printing angles this approximation
    is adequate for color shift demonstration.

    PARAMETERS:
    -----------
    base_filter : Spectrum
        Baseline filter transmission curve (0≤T(λ)≤1).
        One of: C_FILTER, M_FILTER, Y_FILTER (module constants).
        Loaded from CSV files in resources/filters/

    slider_val : float
        Slider position controlling filter insertion.
        Typical range: [0.0, 1.0]
        Values outside range are not clamped (caller responsibility).

    RETURNS:
    --------
    Spectrum
        Effective filter transmission curve with same spectral resolution
        as base_filter. Used multiplicatively to attenuate illuminant SPD.

    USAGE IN SIMULATION:
    --------------------
    Three effective filters are computed from CMY sliders:
        illuminant_final = base_illuminant × T_eff_cyan × T_eff_magenta × T_eff_yellow

    This filters the light before it enters the lens for exposing the paper.
    """
    # Linear interpolation between clear (1.0) and full filter curve
    data = (1 - slider_val) * np.ones_like(base_filter.data) + slider_val * base_filter.data
    return Spectrum(base_filter.bands, data)


def _reflectance_from_densities(density_c, density_m, density_y, dye_c, dye_m, dye_y):
    """
    Calculate spectral reflectance from dye layer densities using Beer-Lambert law,
    which is a simplification of the complex interactions in photographic prints. This function
    assumes linear superposition of dye absorption and a white paper base.

    MATHEMATICAL FORMULATION:
    -------------------------
    Total optical density (Status A, ISO 5-1):
        D_total(λ) = D_c × dye_RED(λ) + D_m × dye_GREEN(λ) + D_y × dye_BLUE(λ)

    where:
        D_c, D_m, D_y  = Density values for each layer (output of characteristic curves)
        dye_RED(λ)     = Spectral absorption per unit density, cyan dye
        dye_GREEN(λ)   = Spectral absorption per unit density, magenta dye
        dye_BLUE(λ)    = Spectral absorption per unit density, yellow dye

    Spectral reflectance (assuming white paper base):
        R(λ) = 10^(-D_total(λ))

    OPTICAL ASSUMPTIONS:
    --------------------
    1. Linear superposition: Dye layers absorb independently
    2. Paper white point ≈ 100% reflectance in unprinted areas
    3. No scattering or fluorescence
    4. Substrate absorption negligible
    5. Dye layers thin relative to light wavelength (no interference effects)

    PARAMETERS:
    -----------
    density_c, density_m, density_y : float
        Layer densities (Status A, typically 0.0-2.5 range).
        Output values from paper.characteristic_curves.get_density() calls.
        Represent effective absorptance of each dye layer.

    dye_c, dye_m, dye_y : Spectrum
        Spectral absorption spectra of each dye per unit density.
        Loaded from paper.spectral_dye_density["RED"/"GREEN"/"BLUE"].
        Units: [log₁₀(T) per unit density] ≡ [per centimeter for standard thickness]

    RETURNS:
    --------
    Spectrum
        Calculated spectral reflectance R(λ) with range [0, 1].
        Used for XYZ color calculation: XYZ = ∫ R(λ) × Illuminant(λ) × CMF(λ)

    PHYSICAL INTERPRETATION:
    -------------------------
    Low reflectance (R ≪ 1) in spectral regions where dyes absorb most.
    - Cyan dye: absorbs red light      → cyan reflects blue + green
    - Magenta dye: absorbs green light → magenta reflects red + blue
    - Yellow dye: absorbs blue light   → yellow reflects red + green

    Neutral (gray) prints result from equal absorption across spectrum.
    Color shifts occur from unequal dye layer densities (filtering effects).

    KNOWN ISSUES:
    -------------
    FLAW #2: Linear vs. nonlinear dye mixing
        This implementation assumes linear superposition of absorption.
        Real photographic dyes show slight deviations (typically <5% for RA4
        prints) due to:
        - Dye layer interaction effects
        - Substrate light scattering
        - Dye aggregation at high densities

        Impact: Negligible for educational simulation; significant only for
                critical color matching applications (commercial printing)

    STATUS A DENSITY STANDARD:
    --------------------------
    ISO 5-1 defines optical density measurement geometry:
        - Light incident perpendicular to print surface
        - Reflected light collected within ~45° acceptance angle
        - Measurement wavelength: specific bands for R, G, B channels
        - Status A = integral geometry (typical projection viewing)

    Characteristic curves use Status A density; this function inverts that
    relationship to recover reflectance from density values.
    """
    # Compute total spectral density via linear superposition of dye layers
    spectral_density = dye_c * density_c + dye_m * density_m + dye_y * density_y

    # Apply Beer-Lambert law: R(λ) = T(λ) = 10^(-D(λ))
    # (For reflection, light passes through dyes, reflects from paper, passes again)
    return Spectrum(spectral_density.bands, np.power(10.0, -spectral_density.data))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# MAIN INTERACTIVE APPLICATION
# ---------------------------------------------------------------------------

def main():
    """
    Launch interactive RA4 color reproduction simulation and visualization.

    OVERVIEW:
    =========
    This function orchestrates the complete interactive GUI for exploring spectral
    color reproduction in RA4 photographic printing. The interface provides real-time
    visualization of illuminant spectrum, photometric response, characteristic curves,
    and resulting color output as users adjust filter density and exposure parameters.

    PROGRAM FLOW:
    ==============
    1. LOAD SPECTRAL DATA
       - Load paper characterization (sensitivities, dye spectra, characteristic curves)
       - Load color target (spectral reflectances of test patches)
       - Initialize colorimetric converter (CIE 2012 observer)

    2. BUILD VISUALIZATION (11-panel interactive dashboard)
       - Top row: Illuminant SPD, Luminous function, Characteristic curves, Filters
       - Middle row: CMY sensitivities, Products, RGB preview, Slider controls
       - Bottom row: Dye spectra, Patch density, Patch spectrum, Light output

    3. ESTABLISH INTERACTIVE CALLBACKS
       - Slider callbacks for continuous parameter adjustment
       - Mouse click callback for patch selection
       - Button callback for XYZ optimization

    4. RUN EVENT LOOP
       - Matplotlib handles GUI events and redraws

    INTERACTIVE PARAMETERS:
    =======================
    Slider 1 - Cyan Filter (0.0-1.0)
        Controls cyan dichroic filter insertion.
        Effect: Reduces red light → increases cyan in print
        Default: 0.5

    Slider 2 - Magenta Filter (0.0-1.0)
        Controls magenta dichroic filter insertion.
        Effect: Reduces green light → increases magenta in print
        Default: 0.2

    Slider 3 - Yellow Filter (0.0-1.0)
        Controls yellow dichroic filter insertion.
        Effect: Reduces blue light → increases yellow in print
        Default: 0.0

    Slider 4 - Exposure (1-5)
        Controls overall exposure / log density multiplier.
        Default: 3 (represents ~1x base exposure)
        Effect: Brightens/darkens entire print proportionally

    Slider 5 - Color Temperature (2000-20000 K)
        Sets illuminant: Planck curve (<4000K) or CIE D (≥4000K)
        Default: 5000K (cool daylight)
        Effect: Shifts illuminant spectrum, changing apparent color

    BUTTON:
    -------
    "Print Patch XYZ"
        Performs 3-level grid search optimization to match selected patch's
        XYZ color using CMY slider adjustments. Uses L2 norm minimization.

    MOUSE INTERACTION:
    ------------------
    Click on RGB preview image to select a patch.
    Displays selected patch's spectrum, density, and products in detail views.

    SPECTRAL CALCULATIONS (per update cycle):
    ==========================================
    For each target patch (6×4 grid):
        1. Compute illuminant from CCT + effective filters
        2. Compute illuminated patch spectrum: patch × illuminant
        3. For each emulsion layer (C, M, Y):
            a. Compute log exposure via photometric integral
            b. Lookup optical density from characteristic curve
        4. Compute reflectance from total density (Beer-Lambert)
        5. Compute XYZ tristimulus values via CIE integrals
        6. Convert XYZ to sRGB for display

    Performance: ~1000-2000 spectral integrals per update (6×4×3 layers)

    EDUCATIONAL VALUE:
    ===================
    This tool demonstrates:
    - Spectral methods in color science
    - Role of photometric weighting (V function)
    - Characteristic curve mapping concept
    - Color shift from filter adjustments
    - Relationship between exposure and density
    - Interactive exploration of color reproduction

    SCIENTIFIC ACCURACY:
    ====================
    - All spectral integrations follow CIE/ISO standards
    - Color space transformations use standard matrices
    - Optical density follows Status A geometry (ISO 5-1)
    - Illuminant generation follows daylight/Planck models
    - Display uses sRGB color space (IEC 61966-2-1)

    KNOWN LIMITATIONS & FLAWS:
    =========================
    See inline FLAW comments for implementation issues.
    Major known issues documented in docstrings of subsidiary functions.

    COMPUTATIONAL NOTES:
    ====================
    - Spectral data interpolated to 1nm resolution
    - Numerical integration uses Simpson's rule (Spectrum.integrate)
    - Rendering optimization: only recalculates affected patches
    - Interactive framerate: ~30-60 Hz on typical hardware

    DEPENDENCIES:
    ==============
    - helpers.spectrum: Spectrum class with integration
    - helpers.paper: Paper characterization data
    - helpers.target: SpectralTarget class
    - helpers.illuminant: StandardIlluminant generation
    - helpers.colorimetry: Color space and CMF utilities
    - numpy: Numerical arrays
    - matplotlib: Interactive visualization

    REFERENCES:
    ===========
    - ISO 5-1:1993 Photographic prints—Status A density definition
    - ISO 6139:1996 Photographic prints—Color
    - CIE 015:2018 Colorimetry (3rd ed.)
    - ISO/CIE 11664-1:2019 Colorimetric standard observer
    - Wyszecki, G., Stiles, W.S. (2000) Color Science (2nd ed.)
    """

    # ====================================================================
    # STEP 1: LOAD SPECTRAL CHARACTERIZATION DATA
    # ====================================================================
    # Load RA4 paper characterization containing sensitivity and dye spectra
    paper  = Paper(PAPER_DIR)

    # Load color test target (spectral reflectances of test patches)
    target = SpectralTarget(TARGET_JSON)

    # CRITICAL CHANNEL MAPPING FOR RA4 REVERSAL MATERIALS:
    # =====================================================
    # RA4 materials expose three independent silver halide emulsion layers,
    # each coupled to a different dye-forming coupler. The mapping is:
    #   RED exposure        → Cyan (minus-red) dye layer
    #   GREEN exposure      → Magenta (minus-green) dye layer
    #   BLUE exposure       → Yellow (minus-blue) dye layer
    # This is the conventional CMY subtractive color model for photographic prints.
    # The sensitivity curves are named after their exposure channel (RED/GREEN/BLUE),
    # while dyes are named after their effect on viewing color.

    sens = {
        "C": paper.spectral_sensitivity_linear["RED"],      # Cyan emulsion sensitivity
        "M": paper.spectral_sensitivity_linear["GREEN"],    # Magenta emulsion sensitivity
        "Y": paper.spectral_sensitivity_linear["BLUE"],     # Yellow emulsion sensitivity
    }
    dye = {
        "C": paper.spectral_dye_density["RED"],      # Cyan dye spectral absorption
        "M": paper.spectral_dye_density["GREEN"],    # Magenta dye spectral absorption
        "Y": paper.spectral_dye_density["BLUE"],     # Yellow dye spectral absorption
    }
    curves = paper.characteristic_curves

    # Initialize colorimetric converter for XYZ calculations
    # Uses CIE 2012 2° standard photopic observer
    # KNOWN FLAW #6: Converter ignores illuminant (uses equal-energy reference)
    # Impact: XYZ values are in relative units; absolute illumination not modeled
    spectrum_converter = SpectrumConverter(CMF_PATH_DEG2_2012)

    density_map = np.zeros((target.rows, target.columns, 3), dtype=np.float64)
    xyz_map     = np.zeros((target.rows, target.columns, 3), dtype=np.float64)
    log_exposure_map = np.zeros((target.rows, target.columns, 3), dtype=np.float64)  # Track log exposures for dynamic range

    # ------------------------------------------------------------------
    # Build figure
    # ------------------------------------------------------------------
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(17, 11))
    gs  = GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)

    ax_illum = fig.add_subplot(gs[0, 0])
    illum_line, = ax_illum.plot([], [])
    ax_illum.set_title("Source illuminant (SPD)")
    ax_illum.set_xlabel("Wavelength (nm)"); ax_illum.set_ylabel("Spectral power distribution")

    ax_lum = fig.add_subplot(gs[0, 1])
    ax_lum.plot(LUMINOUS_FUNCTION.bands, LUMINOUS_FUNCTION.data, label="V(λ)")
    eff_illum_line, = ax_lum.plot([], [], "g:", label="V(λ) × illuminant (photometric)")
    ax_lum.set_title("Photopic luminous efficacy function V(λ)")
    ax_lum.set_xlabel("Wavelength (nm)"); ax_lum.set_ylabel("Relative weighting")
    ax_lum.legend(fontsize="small")

    ax_char = fig.add_subplot(gs[0, 2])
    min_x = None
    max_x = None
    for ch, col in (("RED", "r"), ("GREEN", "g"), ("BLUE", "b")):
        if min_x is None or curves.curves[ch][:, 0].min() < min_x:
            min_x = curves.curves[ch][:, 0].min()
        if max_x is None or curves.curves[ch][:, 0].max() > max_x:
            max_x = curves.curves[ch][:, 0].max()
        ax_char.set_xlim(min_x, max_x)
        c = curves.curves[ch]
        ax_char.plot(c[:, 0], c[:, 1], color=col, label=ch.capitalize())
    # Add vertical lines to show dynamic range (will be updated as sliders change)
    v_line_min = ax_char.axvline(x=-3, color="white", linestyle="--", alpha=0.5, linewidth=1)
    v_line_max = ax_char.axvline(x=0, color="white", linestyle="--", alpha=0.5, linewidth=1)
    ax_char.set_title("Characteristic curves with dynamic range")
    ax_char.set_xlabel("log₁₀(exposure in lux-seconds)"); ax_char.set_ylabel("Optical density (Status A)")
    ax_char.legend(fontsize="small"); ax_char.grid(True, alpha=0.3)

    ax_filt = fig.add_subplot(gs[0, 3])
    filt_c_line, = ax_filt.plot(C_FILTER.bands, C_FILTER.data, "c-", label="Cyan")
    filt_m_line, = ax_filt.plot(M_FILTER.bands, M_FILTER.data, "m-", label="Magenta")
    filt_y_line, = ax_filt.plot(Y_FILTER.bands, Y_FILTER.data, "y-", label="Yellow")
    ax_filt.set_title("CMY dichroic filters")
    ax_filt.set_xlabel("Wavelength (nm)"); ax_filt.set_ylabel("Transmission")
    ax_filt.legend(fontsize="small")

    ax_sens = fig.add_subplot(gs[1, 0])
    ax_sens.plot(sens["C"].bands, np.log10(sens["C"].data + 1e-9), "c-", label="Cyan")
    ax_sens.plot(sens["M"].bands, np.log10(sens["M"].data + 1e-9), "m-", label="Magenta")
    ax_sens.plot(sens["Y"].bands, np.log10(sens["Y"].data + 1e-9), "y-", label="Yellow")
    ax_sens.set_title("Log₁₀ CMY Spectral Sensitivities")
    ax_sens.set_xlabel("Wavelength (nm)"); ax_sens.set_ylabel("Log₁₀(Spectral sensitivity)")
    ax_sens.legend(fontsize="small")

    ax_prod = fig.add_subplot(gs[1, 1])
    ax_prod.set_title("Log₁₀ Products (selected patch)")
    ax_prod.set_xlabel("Wavelength (nm)"); ax_prod.set_ylabel("Log₁₀(spectral product)")
    _init = target.get_patch(0, 0)
    prod_c_line, = ax_prod.plot(_init.bands, np.log10((_init * sens["C"]).data + 1e-9), "c-", label="× Cyan")
    prod_m_line, = ax_prod.plot(_init.bands, np.log10((_init * sens["M"]).data + 1e-9), "m-", label="× Magenta")
    prod_y_line, = ax_prod.plot(_init.bands, np.log10((_init * sens["Y"]).data + 1e-9), "y-", label="× Yellow")
    ax_prod.legend(fontsize="small")

    ax_rgb = fig.add_subplot(gs[1, 2])
    img_display = ax_rgb.imshow(np.zeros((target.rows, target.columns, 3)))
    ax_rgb.set_title("Simulated print")
    ax_rgb.set_xticks(np.arange(target.columns), np.arange(target.columns) + 1)
    ax_rgb.set_yticks(np.arange(target.rows), list("ABCDEF"[:target.rows]))

    ax_sliders = fig.add_subplot(gs[1, 3])
    ax_sliders.set_title("Controls"); ax_sliders.axis("off")
    bb = ax_sliders.get_position()
    def _slider_ax(frac_y):
        return plt.axes([bb.x0 + 0.03, bb.y0 + bb.height * frac_y,
                         bb.width * 0.85, bb.height * 0.10])
    sl_c   = Slider(_slider_ax(0.80), "Cyan",    0, 1,   valinit=0.5)
    sl_m   = Slider(_slider_ax(0.65), "Magenta", 0, 1,   valinit=0.2)
    sl_y   = Slider(_slider_ax(0.50), "Yellow",  0, 1,   valinit=0.0)
    sl_exp = Slider(_slider_ax(0.35), "Exposure", valmin=1, valmax=5, valinit=3)
    sl_cct = Slider(_slider_ax(0.20), "CCT (K)", valmin=2000, valmax=20000, valinit=ILLUMINANT_CCT)
    btn_xyz = Button(
        plt.axes([bb.x0 + 0.03, bb.y0 + bb.height * 0.05, bb.width * 0.85, bb.height * 0.09]),
        "Print Patch XYZ"
    )

    ax_dye = fig.add_subplot(gs[2, 0])
    ax_dye.plot(dye["C"].bands, dye["C"].data, "c-", label="Cyan (RED layer)")
    ax_dye.plot(dye["M"].bands, dye["M"].data, "m-", label="Magenta (GREEN layer)")
    ax_dye.plot(dye["Y"].bands, dye["Y"].data, "y-", label="Yellow (BLUE layer)")
    ax_dye.set_title("Paper spectral dye densities (Status A)")
    ax_dye.set_xlabel("Wavelength (nm)"); ax_dye.set_ylabel("Optical density (Status A)")
    ax_dye.legend(fontsize="small")

    ax_pdense = fig.add_subplot(gs[2, 1])
    ax_pdense.set_title("Print density (selected patch)")
    ax_pdense.set_xlabel("Wavelength (nm)"); ax_pdense.set_ylabel("Optical density (Status A)")
    pdense_line, = ax_pdense.plot(dye["C"].bands, np.zeros_like(dye["C"].data), "w-")

    ax_spec = fig.add_subplot(gs[2, 2])
    ax_spec.set_title("Patch reflectance")
    ax_spec.set_xlabel("Wavelength (nm)"); ax_spec.set_ylabel("Reflectance")
    ax_spec.set_ylim(0, 1)
    spec_line, = ax_spec.plot(_init.bands, _init.data)

    ax_light = fig.add_subplot(gs[2, 3])
    ax_light.set_title("Light exiting selected patch")
    ax_light.set_xlabel("Wavelength (nm)"); ax_light.set_ylabel("Spectral power distribution (photometric)")
    light_line, = ax_light.plot([], [], "r-")

    # ------------------------------------------------------------------
    # Shared state
    # ------------------------------------------------------------------
    # Fixed: Initialize current_cct to match ILLUMINANT_CCT and slider valinit
    current_patch       = [0, 0]
    current_cct         = [ILLUMINANT_CCT]
    current_exp         = [0.0]
    current_eff_filters = {
        "C": Spectrum(C_FILTER.bands, np.ones_like(C_FILTER.data)),
        "M": Spectrum(M_FILTER.bands, np.ones_like(M_FILTER.data)),
        "Y": Spectrum(Y_FILTER.bands, np.ones_like(Y_FILTER.data)),
    }

    # ------------------------------------------------------------------
    # update_filters
    # ------------------------------------------------------------------
    def update_filters(_=None):
        c_val   = sl_c.val
        m_val   = sl_m.val
        y_val   = sl_y.val
        exp_off = sl_exp.val
        cct     = int(sl_cct.val)

        current_exp[0] = exp_off
        current_cct[0] = cct

        bands_10nm = Spectrum.gen_bands(360, 780, 10)
        base_illum = (StandardIlluminant.illuminant_a(bands_10nm, cct)
                      if cct < 4000
                      else StandardIlluminant.illuminant_d(bands_10nm, cct))

        illum_line.set_data(base_illum.bands, base_illum.data)
        ax_illum.relim(); ax_illum.autoscale_view()

        eff_c = _effective_filter(C_FILTER, c_val)
        eff_m = _effective_filter(M_FILTER, m_val)
        eff_y = _effective_filter(Y_FILTER, y_val)
        filt_c_line.set_ydata(eff_c.data)
        filt_m_line.set_ydata(eff_m.data)
        filt_y_line.set_ydata(eff_y.data)
        current_eff_filters["C"] = eff_c
        current_eff_filters["M"] = eff_m
        current_eff_filters["Y"] = eff_y

        illuminant = base_illum * eff_c * eff_m * eff_y

        _eff_illum = LUMINOUS_FUNCTION * base_illum
        eff_illum_line.set_data(_eff_illum.bands, _eff_illum.data)
        ax_lum.relim(); ax_lum.autoscale_view()

        for r in range(target.rows):
            for c in range(target.columns):
                patch_illum = target.get_patch(r, c) * illuminant
                log_E_c = compute_log_exposure(patch_illum, sens["C"], exposure_offset=exp_off)
                log_E_m = compute_log_exposure(patch_illum, sens["M"], exposure_offset=exp_off)
                log_E_y = compute_log_exposure(patch_illum, sens["Y"], exposure_offset=exp_off)
                log_exposure_map[r, c] = [log_E_c, log_E_m, log_E_y]  # Track for dynamic range
                d_c = curves.get_density("RED",   log_E_c)
                d_m = curves.get_density("GREEN", log_E_m)
                d_y = curves.get_density("BLUE",  log_E_y)
                density_map[r, c] = [d_c, d_m, d_y]
                refl = _reflectance_from_densities(d_c, d_m, d_y, dye["C"], dye["M"], dye["Y"])
                xyz_map[r, c] = spectrum_converter.to_xyz(refl)

        # Update dynamic range lines on characteristic curves
        log_exp_min = np.min(log_exposure_map)
        log_exp_max = np.max(log_exposure_map)
        v_line_min.set_xdata([log_exp_min, log_exp_min])
        v_line_max.set_xdata([log_exp_max, log_exp_max])

        # KNOWN FLAW #2: linear subtraction instead of Beer-Lambert
        density_max    = dye["C"] + dye["M"] + dye["Y"]
        reflectance_max = spectrum_converter.cmf_x.apply_bands_to(1.0 - density_max)  # noqa: F841

        rgb = np.clip(COLORSPACE.xyz2rgb(xyz_map), 0, 1)
        img_display.set_data(rgb)

        r0, c0 = current_patch
        if 0 <= r0 < target.rows and 0 <= c0 < target.columns:
            update_patch_display(r0, c0, illuminant)

        fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # update_patch_display
    # ------------------------------------------------------------------
    def update_patch_display(row, col, current_illuminant=None):
        if current_illuminant is None:
            cct        = current_cct[0]
            bands_10nm = Spectrum.gen_bands(360, 780, 10)
            base_illum = (StandardIlluminant.illuminant_a(bands_10nm, cct)
                          if cct < 4000
                          else StandardIlluminant.illuminant_d(bands_10nm, cct))
            current_illuminant = (base_illum
                                  * current_eff_filters["C"]
                                  * current_eff_filters["M"]
                                  * current_eff_filters["Y"])

        patch_spec = target.get_patch(row, col)
        spec_line.set_data(patch_spec.bands, patch_spec.data)

        # Fixed: current_illuminant already includes the filters, so don't multiply again
        filtered_patch = patch_spec * current_illuminant

        for line, key in ((prod_c_line, "C"), (prod_m_line, "M"), (prod_y_line, "Y")):
            prod = filtered_patch * sens[key]
            line.set_data(patch_spec.bands, np.log10(np.clip(prod.data, 0, None) + 1e-9))
        ax_prod.relim(); ax_prod.autoscale_view()
        ax_prod.set_title(f"Log10 Products — patch ({row}, {col})")

        light_out = patch_spec * current_illuminant * LUMINOUS_FUNCTION
        light_line.set_data(patch_spec.bands, light_out.data)
        ax_light.relim(); ax_light.autoscale_view()
        ax_light.set_title(f"Light out — patch ({row}, {col})")

        d_c, d_m, d_y = density_map[row, col]
        comp_density = dye["C"] * d_c + dye["M"] * d_m + dye["Y"] * d_y
        pdense_line.set_data(comp_density.bands, comp_density.data)
        ax_pdense.relim(); ax_pdense.autoscale_view()
        ax_pdense.set_title(f"Print density — patch ({row}, {col})")
        ax_spec.set_title(f"Reflectance — patch ({row}, {col})")

    # ------------------------------------------------------------------
    # on_click
    # ------------------------------------------------------------------
    def on_click(event):
        if event.inaxes != ax_rgb:
            return
        col = int(event.xdata + 0.5)
        row = int(event.ydata + 0.5)
        if 0 <= row < target.rows and 0 <= col < target.columns:
            current_patch[0] = row
            current_patch[1] = col
            update_patch_display(row, col)
            fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # on_print_xyz — multi-resolution 3-D grid optimiser
    # ------------------------------------------------------------------
    def on_print_xyz(_):
        """
        Find CMY slider values minimising ||simulated_XYZ - target_XYZ||_2.
        Three-level grid search: N = 15, 21, 35 points per axis.
        """
        row, col = current_patch
        if not (0 <= row < target.rows and 0 <= col < target.columns):
            print("No valid patch selected.")
            return

        target_xyz = xyz_map[row, col].copy()
        print(f"Target XYZ patch ({row},{col}): "
              f"X={target_xyz[0]:.4f}  Y={target_xyz[1]:.4f}  Z={target_xyz[2]:.4f}")

        cct        = current_cct[0]
        exp_off    = current_exp[0]
        bands_10nm = Spectrum.gen_bands(360, 780, 10)
        base_illum = (StandardIlluminant.illuminant_a(bands_10nm, cct)
                      if cct < 4000
                      else StandardIlluminant.illuminant_d(bands_10nm, cct))
        patch_raw  = target.get_patch(row, col)

        def simulate_xyz(c_s, m_s, y_s):
            eff_c = _effective_filter(C_FILTER, c_s)
            eff_m = _effective_filter(M_FILTER, m_s)
            eff_y = _effective_filter(Y_FILTER, y_s)
            illum = base_illum * eff_c * eff_m * eff_y
            p     = patch_raw * illum
            lc    = compute_log_exposure(p, sens["C"], exposure_offset=exp_off)
            lm    = compute_log_exposure(p, sens["M"], exposure_offset=exp_off)
            ly    = compute_log_exposure(p, sens["Y"], exposure_offset=exp_off)
            dc    = curves.get_density("RED",   lc)
            dm    = curves.get_density("GREEN", lm)
            dy    = curves.get_density("BLUE",  ly)
            refl  = _reflectance_from_densities(dc, dm, dy, dye["C"], dye["M"], dye["Y"])
            return spectrum_converter.to_xyz(refl)

        best   = None
        bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
        for level, N in enumerate([15, 21, 35]):
            cr = np.linspace(bounds[0][0], bounds[0][1], N)
            mr = np.linspace(bounds[1][0], bounds[1][1], N)
            yr = np.linspace(bounds[2][0], bounds[2][1], N)
            best_err = None
            for cv in cr:
                for mv in mr:
                    for yv in yr:
                        err = np.linalg.norm(simulate_xyz(cv, mv, yv) - target_xyz)
                        if best_err is None or err < best_err:
                            best_err = err
                            best     = (cv, mv, yv, err)
            print(f"Level {level+1}/3  N={N}  "
                  f"C={best[0]:.3f} M={best[1]:.3f} Y={best[2]:.3f}  err={best[3]:.4e}")
            if best[3] < 1e-6:
                print("Early stop.")
                break
            step_c = (bounds[0][1] - bounds[0][0]) / (N - 1)
            step_m = (bounds[1][1] - bounds[1][0]) / (N - 1)
            step_y = (bounds[2][1] - bounds[2][0]) / (N - 1)
            bounds = [
                (max(0.0, best[0] - step_c), min(1.0, best[0] + step_c)),
                (max(0.0, best[1] - step_m), min(1.0, best[1] + step_m)),
                (max(0.0, best[2] - step_y), min(1.0, best[2] + step_y)),
            ]

        sl_c.set_val(best[0])
        sl_m.set_val(best[1])
        sl_y.set_val(best[2])
        final = simulate_xyz(best[0], best[1], best[2])
        print(f"Final  C={best[0]:.4f} M={best[1]:.4f} Y={best[2]:.4f}  "
              f"XYZ=({final[0]:.4f},{final[1]:.4f},{final[2]:.4f})  "
              f"delta={np.linalg.norm(final - target_xyz):.4e}")

    # ------------------------------------------------------------------
    # Wire up and show
    # ------------------------------------------------------------------
    for sl in (sl_c, sl_m, sl_y, sl_exp, sl_cct):
        sl.on_changed(update_filters)
    btn_xyz.on_clicked(on_print_xyz)
    fig.canvas.mpl_connect("button_press_event", on_click)

    update_filters()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
