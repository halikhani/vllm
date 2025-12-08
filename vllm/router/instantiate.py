from vllm.router.config import RouterConfig, RouterPolicyConfig, ModelTarget, SafetyConfig, EmbeddingConfig, ClassifierConfig
from vllm.router.router import SemanticRouter
from vllm.router.hf_embedder import HFEmbedder
from vllm.router.hf_classifier import HFClassifier

config = RouterConfig(
    targets={
        "default": ModelTarget(name="llama3-8b"),
        "code": ModelTarget(name="codellama-7b"),
    },
    policy=RouterPolicyConfig(
        default_target="default",
        target_by_intent={"code": "code"},
        target_by_category={"coding": "code"},
    ),
    safety=SafetyConfig(pii_threshold=0.5, jailbreak_threshold=0.5),
    embedding=EmbeddingConfig(model="sentence-transformers/all-MiniLM-L12-v2"),
    classifiers=ClassifierConfig(
        category_model="LLM-Semantic-Router/category_classifier_modernbert-base_model",
        intent_model="LLM-Semantic-Router/category_classifier_modernbert-base_model",
        pii_model="LLM-Semantic-Router/pii_classifier_modernbert-base_model",
        jailbreak_model="LLM-Semantic-Router/jailbreak_classifier_modernbert-base_model",
    ),
)

router = SemanticRouter(
    config=config,
    embedder=HFEmbedder(config.embedding.model),
    category_classifier=HFClassifier(config.classifiers.category_model),
    intent_classifier=HFClassifier(config.classifiers.intent_model),
    pii_classifier=HFClassifier(config.classifiers.pii_model),
    jailbreak_classifier=HFClassifier(config.classifiers.jailbreak_model),
)
decision = router.route("Write a Python function to sum numbers.")
print(decision)