import json
from multimodal_fusion import multimodal_fusion
from nlp_analysis.nlp_engine import analyze_text

def generate_behaviour_report(face_kpi, text):
    # NLP analysis
    text_kpi = analyze_text(text)

    # Fusion
    fusion = multimodal_fusion(face_kpi, text_kpi)

    # Report
    report = {
        "face_kpi": face_kpi,
        "text_kpi": text_kpi,
        "fusion": fusion,
        "summary": {
            "overall_confidence": fusion["multimodal_confidence"],
            "overall_stress": fusion["multimodal_stress"],
            "behavioural_insight_score": fusion["behavioural_insight_score"]
        }
    }

    return report

if __name__ == "__main__":
    # EXAMPLE FACE KPIs (normally from webcam)
    face_sample = {
        "stress": 55,
        "confidence": 48,
        "engagement": 72,
        "fatigue": 23,
        "micro_emotion": "fear"
    }

    # EXAMPLE TEXT INPUT
    text = "Honestly I am feeling overwhelmed and unsure about everything today."

    report = generate_behaviour_report(face_sample, text)

    print(json.dumps(report, indent=4))

    # Save report
    with open("behavioural_report.json", "w") as f:
        json.dump(report, f, indent=4)

    print("\nSaved behavioural_report.json")
