from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

# Palette sampled from the user's reference image.
PALETTE = [
    "#bbcfd2", "#e5f5f5", "#bcdbd5", "#b9cbca", "#b4d0cc",
    "#789aaa", "#959ebb", "#9eb1ca", "#77869a", "#9c8499",
    "#e3d8d5", "#a48687", "#ebe3e1", "#e7c7be", "#c2a5a2",
    "#ebdfd9", "#eee0e0", "#e2d59c", "#ede7d5", "#f0ead2",
    "#d9c289", "#fdeed6"
]

ACCENT = "#789aaa"
ACCENT_DARK = "#77869a"
WARM_ACCENT = "#a48687"
TEXT = "#2f3437"
LIGHT_BG = "#f7f5f0"
