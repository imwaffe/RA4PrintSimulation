import os
from enum import Enum

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
RSRC_DIR = os.path.join(ROOT_DIR, "../resources")

# PACKAGE-SPECIFIC DEFINITIONS #
ILLUMINANTS_RSRC_DIR = os.path.join(RSRC_DIR, "illuminants")

TARGETS_RSRC_DIR = os.path.join(RSRC_DIR, "targets")
TARGETS_DESCRIPTORS_RSRC_DIR = os.path.join(TARGETS_RSRC_DIR, "descriptors")

PAPERS_RSRC_DIR = os.path.join(RSRC_DIR, "papers")

# Color Matching Functions CSVs
class CMF(Enum):
    DEG_2_2012 = os.path.join(os.path.join(RSRC_DIR, "cmf"), "lin2012xyz2deg_1.csv")
    DEG_10_2012 = os.path.join(os.path.join(RSRC_DIR, "cmf"), "lin2012xyz10deg_1.csv")
    DEG_2_1931 = os.path.join(os.path.join(RSRC_DIR, "cmf"), "lin1931xyz2deg_5.csv")
    DEG_10_1964 = os.path.join(os.path.join(RSRC_DIR, "cmf"), "lin1964xyz10deg_5.csv")

class ILLUMINANT_D(Enum):
    S0 = os.path.join(ILLUMINANTS_RSRC_DIR, "illuminant_d_component_s0.csv")
    S1 = os.path.join(ILLUMINANTS_RSRC_DIR, "illuminant_d_component_s1.csv")
    S2 = os.path.join(ILLUMINANTS_RSRC_DIR, "illuminant_d_component_s2.csv")

LUMINOUS_FUNCTIONS_RSRC_DIR = os.path.join(os.path.join(RSRC_DIR, "cmf"), "CIE_sle_photopic.csv")
TRANSMISSION_FILTERS_RSRC_DIR = os.path.join(RSRC_DIR, "filters")

class DICHROIC_FILTER(Enum):
    CYAN = os.path.join(TRANSMISSION_FILTERS_RSRC_DIR, "dichroic-1-cyan.csv")
    MAGENTA = os.path.join(TRANSMISSION_FILTERS_RSRC_DIR, "dichroic-1-magenta.csv")
    YELLOW = os.path.join(TRANSMISSION_FILTERS_RSRC_DIR, "dichroic-1-yellow.csv")

# GLOBAL CONSTANTS
WHITE_POINT_D65 = [.95047, 1., 1.08883]
WHITE_POINT_D50 = [.9642, 1., .8251]