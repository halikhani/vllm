from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple


class BaseClassifier(ABC):
    """Abstract classifier interface."""

    @abstractmethod
    def classify(self, text: str) -> Tuple[Optional[str], Dict[str, float]]:
        """
        Returns a (label, scores) tuple where scores is a mapping label->prob.
        """
        ...


class DummyClassifier(BaseClassifier):
    """
    Minimal placeholder classifier for smoke tests.
    """

    def __init__(self, label: str):
        self.label = label

    def classify(self, text: str) -> Tuple[Optional[str], Dict[str, float]]:
        return self.label, {self.label: 1.0}

