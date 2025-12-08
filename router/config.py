from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ModelTarget:
    """Represents a concrete backend model to route to."""

    name: str
    lora_adapters: Optional[List[str]] = None
    system_prompt: Optional[str] = None
    tools: Optional[List[str]] = None


@dataclass
class SafetyConfig:
    """Thresholds and toggles for safety classifiers."""

    enable_pii: bool = True
    enable_jailbreak: bool = True
    pii_threshold: float = 0.5
    jailbreak_threshold: float = 0.5


@dataclass
class RouterPolicyConfig:
    """
    Policy that maps detected categories/intents to a model target.

    Keys are arbitrary domain/intent labels produced by classifiers.
    """

    default_target: str
    target_by_category: Dict[str, str] = field(default_factory=dict)
    target_by_intent: Dict[str, str] = field(default_factory=dict)


@dataclass
class EmbeddingConfig:
    """Configuration for the embedder used for similarity and caching."""

    model: str = "sentence-transformers/all-MiniLM-L12-v2"
    device: Optional[str] = None  # None -> auto


@dataclass
class ClassifierConfig:
    """Configuration for the intent/category/safety classifiers."""

    category_model: Optional[str] = None
    intent_model: Optional[str] = None
    pii_model: Optional[str] = None
    jailbreak_model: Optional[str] = None
    device: Optional[str] = None


@dataclass
class RouterConfig:
    """
    Top-level router configuration.

    This is intentionally lightweight and can evolve as we add features.
    """

    targets: Dict[str, ModelTarget]
    policy: RouterPolicyConfig
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    classifiers: ClassifierConfig = field(default_factory=ClassifierConfig)
    cache_size: int = 1024

