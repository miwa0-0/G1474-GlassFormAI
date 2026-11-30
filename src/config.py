"""Central configuration for the GlassFormAI baseline pipeline."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DATASET_01_PATH = DATA_RAW_DIR / "dataset_01.csv"
DATASET_02_PATH = DATA_RAW_DIR / "dataset_02.csv"

# Reproducibility & splitting
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_CV_FOLDS = 5

# Dataset 01 (Classification: Glass-Forming Ability)
CLF_TARGET_COL = "gfa"
CLF_DROP_COLS = ["Unnamed: 0", "Composition", "gfa"]

# Dataset 02 (Regression: Critical Diameter / Thermal Properties)
REG_COMPOSITION_COL = "composition"
REG_THERMAL_COLS = ["tx", "tg", "tl"]
REG_TARGET_COL = "dmax"

# Feature selection defaults (baseline)
VARIANCE_THRESHOLD = 1e-5
CORRELATION_THRESHOLD = 0.95
TOP_K_FEATURES = 40
