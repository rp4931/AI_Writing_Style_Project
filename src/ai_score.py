"""AI-likelihood score from a pretrained detector (continuous probability, never thresholded).

Model: Hello-SimpleAI/chatgpt-detector-roberta (trained on HC3).
The score is only meaningful as an *aggregate* trend; 2019-2021 text is the negative control
(it predates ChatGPT, so its mean score estimates the detector's false-positive floor).
"""

MODEL_ID = "Hello-SimpleAI/chatgpt-detector-roberta"
MODEL_REVISION = "d2b342c61775d5dd0221808a79983ed3b86ffd86"
MAX_TOKENS = 512
BATCH_SIZE = 32


def detector_scores(texts, device="cuda", batch_size=BATCH_SIZE):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; re-run with --device cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model.to(device).eval()
    if device == "cuda":
        model.half()
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    pos = next((i for i, v in id2label.items() if "chatgpt" in v or v in ("ai", "machine")), 1)

    scores = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = tok(batch, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt").to(device)
            probs = torch.softmax(model(**enc).logits.float(), dim=-1)[:, pos]
            scores.extend(probs.cpu().tolist())
    return scores
