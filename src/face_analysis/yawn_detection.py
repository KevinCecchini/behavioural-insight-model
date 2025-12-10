import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh

# Indici Mediapipe per rilevare apertura bocca
UPPER_LIP = 13
LOWER_LIP = 14
LEFT_MOUTH = 78
RIGHT_MOUTH = 308

def mouth_aspect_ratio(landmarks, w, h):
    # Vertical distance
    upper = np.array([landmarks[UPPER_LIP].x * w, landmarks[UPPER_LIP].y * h])
    lower = np.array([landmarks[LOWER_LIP].x * w, landmarks[LOWER_LIP].y * h])
    vertical = np.linalg.norm(upper - lower)

    # Horizontal distance
    left = np.array([landmarks[LEFT_MOUTH].x * w, landmarks[LEFT_MOUTH].y * h])
    right = np.array([landmarks[RIGHT_MOUTH].x * w, landmarks[RIGHT_MOUTH].y * h])
    horizontal = np.linalg.norm(left - right)

    # MAR = apertura verticale rispetto a larghezza bocca
    return vertical / horizontal

def run_yawn_detector():
    cap = cv2.VideoCapture(0)
    yawn_count = 0
    mar_threshold = 0.6     # Threshold apertura bocca
    consecutive_frames = 0
    frames_needed = 12      # ~0.4 sec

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

                mar = mouth_aspect_ratio(lm, w, h)

                # Mostra MAR
                cv2.putText(frame, f"MAR: {mar:.2f}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

                if mar > mar_threshold:
                    consecutive_frames += 1
                else:
                    if consecutive_frames >= frames_needed:
                        yawn_count += 1
                    consecutive_frames = 0

                cv2.putText(frame, f"Yawns: {yawn_count}", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            cv2.imshow("Yawn Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_yawn_detector()
