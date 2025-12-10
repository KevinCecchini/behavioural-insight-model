import cv2
import mediapipe as mp
import numpy as np
import csv
import time

mp_face_mesh = mp.solutions.face_mesh

# Landmarks
LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145
LEFT_BROW = 70
RIGHT_BROW = 300
UPPER_LIP = 13
LOWER_LIP = 14

def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def get_point(lm, idx, w, h):
    return np.array([lm[idx].x * w, lm[idx].y * h])

def run_kpi_engine():

    cap = cv2.VideoCapture(0)

    f = open("facial_kpis_output.csv", "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["timestamp", "stress", "confidence", "engagement", "fatigue", "variability"])

    prev_eye = None
    variability_history = []

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w, c = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark

                # --- BASE FEATURES ---
                eye = (
                    dist(get_point(lm, LEFT_EYE_TOP, w, h), get_point(lm, LEFT_EYE_BOTTOM, w, h)) +
                    dist(get_point(lm, RIGHT_EYE_TOP, w, h), get_point(lm, RIGHT_EYE_BOTTOM, w, h))
                ) / 2

                lip = dist(get_point(lm, UPPER_LIP, w, h), get_point(lm, LOWER_LIP, w, h))

                # --- VARIABILITY ---
                if prev_eye is not None:
                    variability = abs(eye - prev_eye)
                else:
                    variability = 0

                prev_eye = eye

                variability_history.append(variability)
                if len(variability_history) > 20:
                    variability_history.pop(0)

                mean_var = np.mean(variability_history)

                # --- KPIs ---
                stress = min(100, mean_var * 3500)
                confidence = max(0, 100 - stress)
                engagement = min(100, eye * 150)
                fatigue = min(100, lip * 120)

                # --- DISPLAY ---
                cv2.putText(frame, f"Stress: {stress:.1f}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                cv2.putText(frame, f"Confidence: {confidence:.1f}", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                cv2.putText(frame, f"Engagement: {engagement:.1f}", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
                cv2.putText(frame, f"Fatigue: {fatigue:.1f}", (10, 160),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

                # --- CSV ---
                writer.writerow([time.time(), stress, confidence, engagement, fatigue, mean_var])

            cv2.imshow("Facial KPI Engine (Stable Mode)", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    f.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_kpi_engine()
