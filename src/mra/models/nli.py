import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class NLIModel:
    LABELS = ["entailment", "neutral", "contradiction"]

    def __init__(self, model_name: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.model.to(self.device)

    def predict(self, premise: str, hypothesis: str) -> dict[str, float]:
        inputs = self.tokenizer(
            premise, hypothesis, truncation=True, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            output = self.model(**inputs)
        probs = torch.softmax(output.logits[0], dim=-1).cpu().tolist()
        return dict(zip(self.LABELS, probs))

    def predict_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[dict[str, float]]:
        return [self.predict(p, h) for p, h in pairs]
