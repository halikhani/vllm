# vllm/router/hf_classifier.py
from __future__ import annotations
from typing import Dict, Optional, Tuple
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from .classifier import BaseClassifier

class HFClassifier(BaseClassifier):
    def __init__(self, model_name: str, device: Optional[str] = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        if device:
            self.model.to(device)
        self.id2label = self.model.config.id2label

    def classify(self, text: str) -> Tuple[Optional[str], Dict[str, float]]:
        with torch.no_grad():
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True)
            outputs = self.model(**inputs.to(self.model.device))
            probs = outputs.logits.softmax(dim=-1)[0].cpu().tolist()
        scores = {self.id2label[i]: float(p) for i, p in enumerate(probs)}
        label = max(scores, key=scores.get) if scores else None
        return label, scores