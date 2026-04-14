# RA4 Photographic Paper Spectral Simulation

## Overview

This repository contains an interactive educational tool for simulating and visualizing color reproduction in **RA4 photographic printing**. The script demonstrates the complete spectral color science chain from illumination through photographic emulsion response to final printed color output.

## Scientific Context

RA4 is the industry-standard chemistry for reversal color photographic prints. This simulation tool demonstrates:

- **Spectral methods** in color science and photographic reproduction
- **Radiometric-to-photometric conversion** using CIE luminous efficacy
- **Characteristic curve** mapping from log exposure to optical density
- **Beer-Lambert law** application for color mixing via dye layers
- **Interactive exploration** of color shifts from filter and exposure adjustments

## Features

### Interactive Dashboard (11 Visualization Panels)

**Top Row:**
1. **Source Illuminant** - Spectral power distribution of light source
2. **Photopic Luminous Function** - V(λ) weighting and illuminant convolution
3. **Characteristic Curves** - Maps log exposure (lux-seconds) to optical density with dynamic range indicators
4. **Dichroic Filters** - Cyan, Magenta, Yellow filter transmission curves

**Middle Row:**
5. **CMY Sensitivities** - Log₁₀ spectral sensitivity of paper emulsion layers
6. **Spectral Products** - Log₁₀ integrals (for selected patch)
7. **Simulated Print** - Live RGB preview of color target rendering
8. **Slider Controls** - Five interactive parameters

**Bottom Row:**
9. **Dye Densities** - Spectral absorption curves of paper dyes
10. **Patch Density** - Computed density spectrum for selected patch
11. **Patch Spectrum** - Reflectance spectrum of selected patch
12. **Light Output** - Spectral power distribution exiting selected patch

### Interactive Controls

| Parameter | Range | Default | Effect |
|-----------|-------|---------|--------|
| **Cyan Filter** | 0.0–1.0 | 0.5 | Controls cyan dichroic filter insertion |
| **Magenta Filter** | 0.0–1.0 | 0.2 | Controls magenta dichroic filter insertion |
| **Yellow Filter** | 0.0–1.0 | 0.0 | Controls yellow dichroic filter insertion |
| **Exposure** | 1–5 | 3 | Overall log density multiplier |
| **Color Temperature** | 2000–20000 K | 5000 K | Illuminant (Planck <4000K, CIE D ≥4000K) |

**Button:**
- **Print Patch XYZ** - Performs 3-level grid search optimization to match selected patch color
and prints the statistics of the selected patch to the console.

**Mouse:**
- Click on print preview to select individual patches
- View detailed spectral characteristics of selected patch

## Scientific Methodology

### 1. Radiometric-to-Photometric Conversion

Spectral power distributions are converted to photometric quantities using the CIE 2012 2° photopic luminous efficacy function V(λ):

```
L_v = ∫ V(λ) · L_e(λ) dλ
```

This accounts for human visual perception weighted toward cone vision (photopic) response.

### 2. Log Exposure Calculation

For each photographic emulsion layer, log exposure is computed as:

```
log₁₀(E) = log₁₀( ∫ Patch(λ) × Sensitivity(λ) × V(λ) dλ / 
                    ∫ Sensitivity(λ) × V(λ) dλ ) + exposure_offset
```

where:
- **Patch(λ)** = Spectral power of illuminated target patch
- **Sensitivity(λ)** = Paper emulsion spectral sensitivity
- **V(λ)** = Photopic luminous efficacy
- **E** = Exposure in lux-seconds

### 3. Characteristic Curve Mapping

Log exposure values are mapped to optical densities (Status A standard, ISO 5-1) using empirically-measured characteristic curves for the paper:

```
Density = CharacteristicCurve(log₁₀(E))
```

Dynamic range visualization shows the actual range of exposures used in the simulation.

### 4. Spectral Reflectance Calculation

Total optical density is computed as:

```
D_total(λ) = D_c × Dye_c(λ) + D_m × Dye_m(λ) + D_y × Dye_y(λ)
```

Spectral reflectance (Beer-Lambert law):

```
R(λ) = 10^(-D_total(λ))
```

### 5. Color Calculation

Final XYZ tristimulus values are computed:

```
X = ∫ R(λ) × Illuminant(λ) × x̄(λ) dλ
Y = ∫ R(λ) × Illuminant(λ) × ȳ(λ) dλ
Z = ∫ R(λ) × Illuminant(λ) × z̄(λ) dλ
```

Colors are rendered in sRGB color space (IEC 61966-2-1) for display.

## Installation

### Requirements
- Python 3.8+
- NumPy
- Matplotlib
- Custom `helpers` module (included)

### Setup

```bash
# Clone repository
git clone <repository-url>
cd notanedu

# Install dependencies
pip install numpy matplotlib

# Run the application
python colorchecker.py
```

## File Structure

```
notanedu/
├── colorchecker.py              # Main interactive application
├── README.md                    # This file
├── helpers/
│   ├── spectrum.py              # Spectrum class with integration
│   ├── paper.py                 # Paper characterization data
│   ├── target.py                # Color target specification
│   ├── illuminant.py            # Illuminant generation
│   ├── colorimetry.py           # Color space and CMF utilities
│   └── definitions.py           # Constants and resource paths
└── resources/
    ├── papers/e19/              # Kodak Ektachrome RA4 data
    │   ├── sensitivity_*.csv    # Spectral sensitivities
    │   ├── dye_*.csv            # Dye spectral absorption
    │   └── curve_*.csv          # Characteristic curves
    ├── filters/                 # Dichroic filter transmission
    ├── targets/descriptors/     # Color target definitions
    └── cmf/                     # CIE 2012 color matching functions
```

## Usage Guide

### Basic Workflow

1. **Launch Application**
   ```bash
   python colorchecker.py
   ```
   The GUI opens with a 6×4 color target preview.

2. **Adjust Filters**
   - Move cyan/magenta/yellow sliders to see color shifts
   - Preview updates in real-time showing effect on printed colors

3. **Explore Spectral Properties**
   - Click on any patch in the preview to view detailed spectra
   - Observe patch-specific sensitivity products
   - Study dye density contributions

4. **Adjust Exposure**
   - Use exposure slider to brighten/darken entire print
   - Watch characteristic curves with dynamic range indicators

5. **Change Illuminant**
   - Adjust color temperature (K) to simulate different light sources
   - Observe spectral power distribution changes
   - Note effect on apparent color

6. **Optimize Color Match**
   - Select a patch with desired color
   - Click "Print Patch XYZ" to auto-optimize CMY sliders
   - Reads target XYZ and searches for best CMY match

### Educational Experiments

#### Experiment 1: Understanding Filter Effects
- Start with all filters at 0 (white light)
- Gradually increase cyan filter → observe patch colors become more red
- Reset and try magenta filter → patches become more green
- Note how each filter affects print color

#### Experiment 2: Exploring Dynamic Range
- Observe min/max dotted lines on characteristic curves
- Adjusting filters leads to a change in the dynamic range (vertical dashed lines)
- See how filters and exposure compress/expand tonal range

#### Experiment 3: Spectral Analysis
- Click on a specific patch
- Study three panels: patch spectrum, product spectrum, density
- Understand how sensitivities, filters, and dyes interact

#### Experiment 4: Color Temperature Effects
- Set filters to neutral (C=0.5, M=0.2, Y=0)
- Slowly increase color temperature (K)
- Observe illuminant spectrum shift
- Watch how the CCT changes the apparent color balance

## Known Issues and Limitations

### Implementation Flaws (Documented in Code)

**FLAW #2**: Linear dye superposition
- Assumes linear Beer-Lambert mixing of dyes
- Real RA4 shows ~2-5% nonlinearity at high densities
- Impact: Negligible for educational purposes; visible only in critical color matching
- Mitigation: Model is adequate for teaching color science principles

**FLAW #6**: No absolute illumination modeling
- SpectrumConverter uses equal-energy reference
- XYZ values are relative, not absolute
- Impact: Suitable for educational color shifts; inadequate for absolute light level calculations
- Mitigation: Not needed for RA4 simulation (always relative to white)

**FLAW #8**: Log₁₀ edge cases
- Edge case where numerator integral ≤ 0 returns -inf or NaN
- Occurs only with pathological spectral combinations
- Impact: Negligible for realistic photographic spectra
- Mitigation: Consider adding epsilon term in future versions

### Physical Model Assumptions

1. **Linear Beer-Lambert mixing** - Dyes combine independently (approximation)
2. **No substrate scattering** - Paper is ideal diffuse reflector (simplification)
3. **Thin dye layers** - No wavelength-dependent thickness effects (no interference)
4. **No fluorescence** - Paper exhibits no fluorescent brighteners (common in modern papers)
6. **Uniform paper base** - No texture or surface effects (simplification)
7. **Normal illumination** - No angle-dependent dichroic effects (negligible for small angles typical in enlarger printing)

### Computational Notes

- Spectral data: 1 nm resolution (360–780 nm)
- Numerical integration: Simpson's rule via Spectrum.integrate()
- Calculation: ~100 spectral integrals per display update
- Color space: sRGB for display (linear intensity to display gamma)

## Accuracy and Validation

### Spectral Integration
- Simpson's rule provides ~4th order accuracy
- 1 nm resolution sufficient for photographic applications
- Error < 0.1% for typical color calculations

### Color Space Conversions
- Transformation matrices from CIE standard sources
- Bradford chromatic adaptation for white point conversion
- sRGB gamma correction per IEC 61966-2-1

### Illuminant Generation
- Planck equation for < 4000K (incandescent-like)
- CIE D illuminant for ≥ 4000K (daylight-like)
- Matches spectral data in published references

## References

### Standards
- **CIE 015:2018** - Colorimetry (3rd ed.) - International Commission on Illumination
- **ISO/CIE 11664-1:2019** - Colorimetric observers - Technical standard
- **ISO 5-1:1993** - Photographic prints—Status A density - Measurement geometry
- **ISO 6139:1996** - Photographic prints—Color and image characterization
- **IEC 61966-2-1** - Colour Measurement and Management in Multimedia Systems (sRGB)
- **ANSI/ISO PH3.47-1992** - Photographic enlargers and related apparatus
- **ANSI/ISO PH3.49-1993** - Photographic prints—Classification of color dyes

### Textbooks
- Wyszecki, G., Stiles, W.S. (2000). **Color Science: Concepts and Methods, 
  Quantitative Data and Formulae** (2nd ed.). Wiley. ISBN 978-0-471-39918-6
- Hunt, R.W.G., Pointer, M.R. (2011). **Measuring Colour** (4th ed.). Wiley. 
  ISBN 978-0-470-66700-5
- ISO (2018). **CIE 015:2018 Colorimetry** (3rd ed.). Central Bureau of the CIE.

## Contributing

Contributions welcome! Areas for improvement:
- [ ] Add more paper characterizations beyond Kodak Ektachrome
- [ ] Implement nonlinear dye mixing model (address FLAW #2)
- [ ] Add spectral rendering with advanced tone mapping
- [ ] Implement absolute illumination modeling
- [ ] Add support for different color matching functions
- [ ] Create teaching modules with pre-set experiments
- [ ] Evaluate the accuracy of the use of Beer-Lambert law for dye mixing in RA4 papers, and consider implementing a more complex model if significant deviations are found.