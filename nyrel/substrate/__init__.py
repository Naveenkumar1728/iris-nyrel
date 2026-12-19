"""The one entangled memory and personality substrate (§7)."""

from nyrel.substrate.items import MemoryItem, Origin
from nyrel.substrate.store import Substrate, SubstrateSnapshot
from nyrel.substrate.weighting import self_referentiality_weight

__all__ = [
    "MemoryItem",
    "Origin",
    "Substrate",
    "SubstrateSnapshot",
    "self_referentiality_weight",
]
