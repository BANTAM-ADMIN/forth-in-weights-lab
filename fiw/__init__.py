"""Forth in weights: hexaforth-16 compiled into a transformer."""
import os
import sys

_vendor = os.path.join(os.path.dirname(__file__), "vendor")
if _vendor not in sys.path:
    sys.path.insert(0, _vendor)
