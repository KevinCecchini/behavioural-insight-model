import cv2
import mediapipe as mp
import csv
import time

mp_face_mesh = mp.solutions.face_mesh

def extract_landmarks_from_webcam(output_csv="landmarks_output.csv"):
    cap = cv2.VideoCapture(0)

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        # apriamo file CSV
        with open(output_csv, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["frame", "landmark_index", "x", "y", "z"])

            frame_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb)

                if results.multi_face_landmarks:
                    for lm_id, lm in enumerate(results.multi_face_landmarks[0].landmark):
                        writer.writerow([frame_count, lm_id, lm.x, lm.y, lm.z])

                cv2.imshow("Recording Landmarks - Press Q to stop", frame)
                frame_count += 1

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    extract_landmarks_from_webcam()
