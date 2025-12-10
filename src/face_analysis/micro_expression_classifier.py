import cv2
import mediapipe as mp
import numpy as np
from collections import deque

mp_face_mesh = mp.solutions.face_mesh

# Landmarks importanti
LEFT_BROW = 70
RIGHT_BROW = 300
LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145
UPPER_LIP = 13
LOWER_LIP = 14
LEFT_MOUTH = 61
RIGHT_MOUTH = 291

def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def get_point(lm, idx, w, h):
    return (lm[idx].x * w, lm[idx].y * h)

def classify_micro_expression(brow_delta, eye_delta, lip_delta, smile_asymmetry):
    """
    Regole fisiologiche per classificare micro-espressioni
    """

    # Sorpresa
    if eye_delta > 0.02 and brow_delta > 0.01:
        return "Surprise"

    # Paura
    if eye_delta > 0.025 and brow_delta > 0.005:
        return "Fear"

    # Rabbia
    if brow_delta < -0.015 and eye_delta < -0.01:
        return "Anger"

    # Disgusto
    if smile_asymmetry > 0.02:
        return "Disgust"

    # Micro-felicità (smile)
    if lip_delta < -0.015:
        return "Micro-smile"

    # Confusione / Disagio
    if brow_delta > 0.005 and eye_delta < 0:
        return "Confusion"

    return "Neutral"


def run_micro_expression_classifier():
    cap = cv2.VideoCapture(0)

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        # Ultimi 10 frame per calcolare delta dinamico
        history = deque(maxlen=10)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w, c = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark

                brow = dist(get_point(lm, LEFT_BROW, w, h),
                            get_point(lm, RIGHT_BROW, w, h))

                eye = (
                    dist(get_point(lm, LEFT_EYE_TOP, w, h), get_point(lm, LEFT_EYE_BOTTOM, w, h)) +
                    dist(get_point(lm, RIGHT_EYE_TOP, w, h), get_point(lm, RIGHT_EYE_BOTTOM, w, h))
                ) / 2

                lip = dist(get_point(lm, UPPER_LIP, w, h), get_point(lm, LOWER_LIP, w, h))

                # Smile laterale
                left_m = get_point(lm, LEFT_MOUTH, w, h)
                right_m = get_point(lm, RIGHT_MOUTH, w, h)
                mouth_w = dist(left_m, right_m)
                smile_asym = abs(left_m[1] - right_m[1]) / mouth_w

                # aggiungi allo storico
                history.append([brow, eye, lip, smile_asym])

                if len(history) == 10:
                    prev = np.array(history[0])
                    cur = np.array(history[-1])

                    delta = cur - prev
                    brow_delta, eye_delta, lip_delta, asym_delta = delta

                    emotion = classify_micro_expression(brow_delta, eye_delta, lip_delta, asym_delta)
                else:
                    emotion = "Neutral"

                cv2.putText(frame, f"Micro-Emotion: {emotion}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

            cv2.imshow("Micro-Expression Classifier", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_micro_expression_classifier()
