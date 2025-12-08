from __future__ import annotations

from typing import Optional

from .cache import InMemoryEmbeddingCache
from .classifier import BaseClassifier
from .config import RouterConfig
from .decision import RoutingDecision
from .embedder import BaseEmbedder
from .policy import choose_target


class SemanticRouter:
    """
    Minimal semantic router facade.

    Responsibilities:
      - Run classifiers for category/intent and safety
      - Compute embeddings (future: caching, similarity)
      - Choose a target via policy
    """

    def __init__(
        self,
        config: RouterConfig,
        *,
        embedder: BaseEmbedder,
        category_classifier: Optional[BaseClassifier] = None,
        intent_classifier: Optional[BaseClassifier] = None,
        pii_classifier: Optional[BaseClassifier] = None,
        jailbreak_classifier: Optional[BaseClassifier] = None,
    ):
        self.config = config
        self.embedder = embedder
        self.category_classifier = category_classifier
        self.intent_classifier = intent_classifier
        self.pii_classifier = pii_classifier
        self.jailbreak_classifier = jailbreak_classifier
        self.cache = InMemoryEmbeddingCache(max_size=config.cache_size)

    def route(self, text: str) -> RoutingDecision:
        """
        Route a user message to a target model.

        This starter version does not yet forward the request to a model;
        it only computes the decision.
        """
        category, _ = self._run_classifier(self.category_classifier, text)
        intent, _ = self._run_classifier(self.intent_classifier, text)

        pii_flag, pii_scores = self._binary_flag(self.pii_classifier, text)
        jailbreak_flag, jailbreak_scores = self._binary_flag(
            self.jailbreak_classifier, text
        )

        # Embedding is computed to be ready for future similarity routing/cache
        if self.embedder:
            cached = self.cache.get(text)
            if cached is None:
                embedding = self.embedder.embed(text)
                self.cache.put(text, embedding)
            else:
                embedding = cached
        else:
            embedding = None

        decision = choose_target(
            text=text,
            category=category,
            intent=intent,
            pii_flag=pii_flag,
            jailbreak_flag=jailbreak_flag,
            config=self.config,
        )
        # Attach diagnostic scores to trace for observability
        decision.trace.scores.update(
            {
                "pii": pii_scores.get("pii", 0.0),
                "jailbreak": jailbreak_scores.get("jailbreak", 0.0),
            }
        )
        if embedding is not None:
            decision.trace.scores["embedding_len"] = float(len(embedding))
        return decision

    @staticmethod
    def _run_classifier(
        classifier: Optional[BaseClassifier], text: str
    ) -> tuple[Optional[str], dict]:
        if classifier is None:
            return None, {}
        return classifier.classify(text)

    def _binary_flag(
        self, classifier: Optional[BaseClassifier], text: str
    ) -> tuple[bool, dict]:
        if classifier is None:
            return False, {}
        label, scores = classifier.classify(text)
        prob = 0.0
        if label and scores:
            prob = scores.get(label, 0.0)
        name = classifier.__class__.__name__.lower()
        threshold = (
            self.config.safety.pii_threshold
            if "pii" in name
            else self.config.safety.jailbreak_threshold
        )
        return prob >= threshold, scores

