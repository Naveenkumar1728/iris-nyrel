"""Continuous emotion space.

The core computational currency of the whole system. Named emotion labels are
an annotation layer applied for logging and display only (§8); they are
deliberately not implemented here, and nothing on a computational path may
depend on them.
"""

from nyrel.emotion.pad import PADCoordinate, saturate

__all__ = ["PADCoordinate", "saturate"]
