"""Runtime constants shared across the Pshaplo package.

Kept in a leaf-module to avoid circular imports when both `common.utils`
and downstream ploidy-specific config modules need these flags.
"""
from __future__ import annotations

from typing import Final

ALLOW_TF32: Final[bool] = False

# Enable deterministic algorithms.
DETERMINISTIC: Final[bool] = True

# Project-wide default seed (used unless explicitly overridden).
DEFAULT_SEED: Final[int] = 1029
