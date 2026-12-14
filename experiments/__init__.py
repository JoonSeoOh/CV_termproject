"""Experiments: E1a-E9 (comparison.py) and the OpenCV cross-check / beyond-lecture ablations (checks.py)."""
from .comparison import EXPERIMENTS as _COMPARISON
from .checks import CHECKS

EXPERIMENTS = {**_COMPARISON, **CHECKS}
