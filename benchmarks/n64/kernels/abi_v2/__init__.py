"""Version 2 host numerical primitives; see ABI_V2.md for acceptance limits."""

from .abi_v2 import ROUTE_MARGIN_EPSILON, route_top1

ABI_VERSION = 2
__version__ = "2.0.0"
__all__ = ["ABI_VERSION", "__version__", "ROUTE_MARGIN_EPSILON", "route_top1"]
