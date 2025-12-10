import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh

# Landmark keypoints for head pose approximation
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_CORNER = 33
RIGHT_EYE_CORNER = 263
LEFT_MOUTH = 61
RIGHT_MOUTH = 291

def get_head_pose(landmarks, w, h):
    # 2D image points
    image_points = np.array([
        (landmarks[NOSE_TIP].x * w, landmarks[NOSE_TIP].y * h),
        (landmarks[CHIN].x * w, landmarks[CHIN].y * h),
        (landmarks[LEFT_EYE_CORNER].x * w, landmarks[LEFT_EYE_CORNER].y * h),
        (landmarks[RIGHT_EYE_CORNER].x * w, landmarks[RIGHT_EYE_CORNER].y * h),
        (landmarks[LEFT_MOUTH].x * w, landmarks[LEFT_MOUTH].y * h),
        (landmarks[RIGHT_MOUTH].x * w, landmarks[RIGHT_MOUTH].y * h),
    ], dtype="double")

    # 3D model points (reference face model)
    model_points = np.array([
        (0.0, 0.0, 0.0),          # nose tip
        (0.0, -63.0, -12.0),      # chin
        (-43.0, 32.0, -30.0),     # left eye corner
        (43.0, 32.0, -30.0),      # right eye corner
        (-28.0, -28.0, -30.0),    # left mouth corner
        (28.0, -28.0, -30.0)      # right mouth corner
    ])

    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype="double"
    )

    dist_coeffs = np.zeros((4, 1))

    success, rotation_vec, translation_vec = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs
    )

    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    pose_mat = cv2.hconcat((rotation_mat, translation_vec))
    _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(pose_mat)
    
    pitch, yaw, roll = euler.flatten()

    return pitch, yaw, roll

def run_head_pose():
    cap = cv2.VideoCapture(0)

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

                pitch, yaw, roll = get_head_pose(lm, w, h)

                cv2.putText(frame, f"Pitch: {pitch:.2f}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
                cv2.putText(frame, f"Yaw: {yaw:.2f}", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
                cv2.putText(frame, f"Roll: {roll:.2f}", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

            cv2.imshow("Head Pose Estimation", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_head_pose()
