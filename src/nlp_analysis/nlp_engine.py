
from transformers import pipeline

# MODELS
sentiment_model = pipeline("sentiment-analysis")
emotion_model = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")
toxicity_model = pipeline("text-classification", model="unitary/toxic-bert")

# Uncertainty keywords
UNCERTAINTY_WORDS = [
    "maybe", "perhaps", "i think", "not sure", "i guess", "possibly", "probably",
    "i don’t know", "uncertain", "unsure", "could be"
]

# Stress, anxiety & negative wording
NEGATIVE_WORDS = [
    "stress", "anxiety", "worried", "tired", "scared", "fear", "upset", 
    "overwhelmed", "angry", "sad", "nervous", "panic"
]

def analyze_text(text):
    text_lower = text.lower()

    # --- SENTIMENT ---
    sentiment = sentiment_model(text)[0]

    # --- EMOTION ---
    emotion = emotion_model(text)[0]

    # --- TOXICITY ---
    toxicity = toxicity_model(text)[0]

    # --- LINGUISTIC CONFIDENCE (0–100) ---
    linguistic_confidence = ((sentiment["score"] + emotion["score"]) / 2) * 100

    # --- UNCERTAINTY SCORE (0–100) ---
    uncertainty_count = sum(word in text_lower for word in UNCERTAINTY_WORDS)
    uncertainty_score = min(100, uncertainty_count * 20)

    # --- STRESS LINGUISTICO (0–100) ---
    stress_hits = sum(word in text_lower for word in NEGATIVE_WORDS)
    stress_score = min(100, 20 + (stress_hits * 20))

    # --- POSITIVITY SCORE (0–100) ---
    if sentiment["label"] == "POSITIVE":
        positivity = sentiment["score"] * 100
    else:
        positivity = (1 - sentiment["score"]) * 100

    return {
        "sentiment_label": sentiment["label"],
        "sentiment_score": sentiment["score"],

        "emotion_label": emotion["label"],
        "emotion_score": emotion["score"],

        "toxicity_label": toxicity["label"],
        "toxicity_score": toxicity["score"],

        "linguistic_confidence": linguistic_confidence,
        "uncertainty_score": uncertainty_score,
        "stress_linguistico": stress_score,
        "positivity": positivity
    }

if __name__ == "__main__":
    sample = "Honestly, I'm feeling a bit overwhelmed and unsure today..."
    print(analyze_text(sample))
