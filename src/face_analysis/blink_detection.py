import cv2
import mediapipe as mp
import numpy as np
import time

mp_face_mesh = mp.solutions.face_mesh

# Landmarks dell'occhio destro e sinistro (Mediapipe FaceMesh)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

def eye_aspect_ratio(landmarks, eye_points, w, h):
    points = [(int(landmarks[p].x * w), int(landmarks[p].y * h)) for p in eye_points]

    A = np.linalg.norm(np.array(points[1]) - np.array(points[5]))  
    B = np.linalg.norm(np.array(points[2]) - np.array(points[4]))  
    C = np.linalg.norm(np.array(points[0]) - np.array(points[3]))  

    EAR = (A + B) / (2.0 * C)
    return EAR

def run_blink_detector():
    cap = cv2.VideoCapture(0)
    blink_count = 0
    blink_threshold = 0.22
    blink_frame = 0
    closed_frames_required = 2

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
                landmarks = results.multi_face_landmarks[0].landmark

                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
                ear = (left_ear + right_ear) / 2.0

                cv2.putText(frame, f"EAR: {ear:.3f}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

                if ear < blink_threshold:
                    blink_frame += 1
                else:
                    if blink_frame >= closed_frames_required:
                        blink_count += 1
                    blink_frame = 0

                cv2.putText(frame, f"Blinks: {blink_count}", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            cv2.imshow("Blink Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_blink_detector()
