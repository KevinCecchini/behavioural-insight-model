import cv2
import mediapipe as mp
import numpy as np
import time

mp_face_mesh = mp.solutions.face_mesh

# Landmarks utili
LEFT_BROW = 70
RIGHT_BROW = 300
LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145
UPPER_LIP = 13
LOWER_LIP = 14

def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def get_point(lm, idx, w, h):
    return (lm[idx].x * w, lm[idx].y * h)

def run_micro_expression_detector():

    cap = cv2.VideoCapture(0)

    prev_values = None
    micro_count = 0
    sensitivity = 0.02   # più piccolo = più sensibile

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

                # Calcoliamo KPI semplici per micro-variazioni
                brow_distance = dist(get_point(lm, LEFT_BROW, w, h),
                                     get_point(lm, RIGHT_BROW, w, h))

                eye_opening = (
                    dist(get_point(lm, LEFT_EYE_TOP, w, h), get_point(lm, LEFT_EYE_BOTTOM, w, h)) +
                    dist(get_point(lm, RIGHT_EYE_TOP, w, h), get_point(lm, RIGHT_EYE_BOTTOM, w, h))
                ) / 2

                lip_opening = dist(get_point(lm, UPPER_LIP, w, h), get_point(lm, LOWER_LIP, w, h))

                current_values = np.array([brow_distance, eye_opening, lip_opening])

                if prev_values is not None:
                    delta = np.abs(current_values - prev_values)

                    if np.any(delta > sensitivity):
                        micro_count += 1
                        cv2.putText(frame, "MICRO EXPRESSION!", (10, 120),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)

                prev_values = current_values

                cv2.putText(frame, f"Micro Count: {micro_count}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            cv2.imshow("Micro Expression Detector", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_micro_expression_detector()
