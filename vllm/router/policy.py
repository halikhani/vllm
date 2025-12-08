from __future__ import annotations

from typing import Dict, Optional

from .config import RouterConfig
from .decision import RoutingDecision, SafetyFlags, RoutingTrace


def choose_target(
    *,
    text: str,
    category: Optional[str],
    intent: Optional[str],
    pii_flag: bool,
    jailbreak_flag: bool,
    config: RouterConfig,
) -> RoutingDecision:
    """Selects a target based on policy with graceful fallback."""

    policy = config.policy
    target_name: Optional[str] = None

    if intent and intent in policy.target_by_intent:
        target_name = policy.target_by_intent[intent]
    if not target_name and category and category in policy.target_by_category:
        target_name = policy.target_by_category[category]
    if not target_name:
        target_name = policy.default_target

    target = config.targets.get(target_name)
    if not target:
        raise ValueError(f"Target '{target_name}' not found in router config")

    safety = SafetyFlags(pii=pii_flag, jailbreak=jailbreak_flag)
    trace = RoutingTrace(category=category, intent=intent)

    return RoutingDecision(
        target=target.name,
        system_prompt=target.system_prompt,
        tools=target.tools,
        safety=safety,
        trace=trace,
    )

