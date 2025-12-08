from vllm.router.classifier import DummyClassifier
from vllm.router.config import (
    ClassifierConfig,
    EmbeddingConfig,
    ModelTarget,
    RouterConfig,
    RouterPolicyConfig,
    SafetyConfig,
)
from vllm.router.decision import RoutingDecision
from vllm.router.embedder import DummyEmbedder
from vllm.router.router import SemanticRouter


def test_router_smoke_returns_decision():
    config = RouterConfig(
        targets={
            "default": ModelTarget(name="llama3-8b"),
            "code": ModelTarget(name="codellama-7b"),
        },
        policy=RouterPolicyConfig(
            default_target="default",
            target_by_intent={"code": "code"},
        ),
        safety=SafetyConfig(pii_threshold=0.5, jailbreak_threshold=0.5),
        embedding=EmbeddingConfig(model="dummy"),
        classifiers=ClassifierConfig(
            category_model="dummy",
            intent_model="dummy",
            pii_model="dummy",
            jailbreak_model="dummy",
        ),
        cache_size=16,
    )

    router = SemanticRouter(
        config=config,
        embedder=DummyEmbedder(),
        category_classifier=DummyClassifier("general"),
        intent_classifier=DummyClassifier("code"),
        pii_classifier=DummyClassifier("pii"),
        jailbreak_classifier=DummyClassifier("safe"),
    )

    decision = router.route("Write a Python function to sum numbers.")
    assert isinstance(decision, RoutingDecision)
    assert decision.target == "code"
    assert decision.trace.intent == "code"
    assert decision.safety.pii is True  # dummy classifier labels pii with prob 1.0
    assert "embedding_len" in decision.trace.scores

