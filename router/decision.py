from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class SafetyFlags:
    pii: bool = False
    jailbreak: bool = False


@dataclass
class RoutingTrace:
    """Optional debug info about the decision path."""

    category: Optional[str] = None
    intent: Optional[str] = None
    scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class RoutingDecision:
    """Returned by the router with the selected target and metadata."""

    target: str
    system_prompt: Optional[str] = None
    tools: Optional[List[str]] = None
    safety: SafetyFlags = field(default_factory=SafetyFlags)
    trace: RoutingTrace = field(default_factory=RoutingTrace)

