"""
Lightweight semantic routing scaffolding for vLLM.

This module defines the public surface for the Python router.
"""

from .config import RouterConfig
from .decision import RoutingDecision
from .router import SemanticRouter

__all__ = [
    "RouterConfig",
    "RoutingDecision",
    "SemanticRouter",
]


