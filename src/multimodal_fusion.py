import json

def multimodal_fusion(face_kpi, text_kpi):
    # --- MULTIMODAL STRESS ---
    stress_face = face_kpi["stress"]
    stress_text = text_kpi["stress_linguistico"]

    multimodal_stress = (stress_face * 0.6) + (stress_text * 0.4)

    # --- MULTIMODAL CONFIDENCE ---
    conf_face = face_kpi["confidence"]
    conf_text = text_kpi["linguistic_confidence"]

    multimodal_confidence = (conf_face * 0.5) + (conf_text * 0.5)

    # --- EMOTIONAL COHERENCE ---
    emotion_face = face_kpi.get("micro_emotion", "neutral")
    emotion_text = text_kpi["emotion_label"]

    emotional_coherence = 1.0 if emotion_face == emotion_text else 0.0

    # --- BEHAVIOURAL INSIGHT SCORE ---
    insight_score = (
        multimodal_confidence * 0.5 +
        (100 - multimodal_stress) * 0.3 +
        (emotional_coherence * 100) * 0.2
    )

    return {
        "multimodal_stress": multimodal_stress,
        "multimodal_confidence": multimodal_confidence,
        "emotional_coherence": emotional_coherence,
        "behavioural_insight_score": insight_score
    }

if __name__ == "__main__":
    # TEST SAMPLE
    face_sample = {"stress": 60, "confidence": 40, "micro_emotion": "fear"}
    text_sample = {
        "emotion_label": "fear",
        "linguistic_confidence": 70,
        "stress_linguistico": 40
    }

    print(json.dumps(multimodal_fusion(face_sample, text_sample), indent=4))
