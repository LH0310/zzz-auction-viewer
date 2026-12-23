"""Single import boundary for the historical whole-frame recognizer."""

from pathlib import Path
import sys

whole = str(Path(__file__).resolve().parents[1] / "whole")
if whole not in sys.path:
    sys.path.insert(0, whole)
from recognize import lookup as CARD_TITLES, norm, match, value, ocr, crop, mark, RapidOCR, skill
from vision import board, faces, category
