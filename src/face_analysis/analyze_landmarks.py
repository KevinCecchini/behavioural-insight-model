import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Indici dei landmarks utili (standard Mediapipe FaceMesh)
LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145

LEFT_BROW = 70
RIGHT_BROW = 300

UPPER_LIP = 13
LOWER_LIP = 14

def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def load_landmarks(csv_path="landmarks_output.csv"):
    df = pd.read_csv(csv_path)
    return df

def compute_kpis(df):
    frames = df["frame"].max() + 1

    eye_openess = []
    brow_distance = []
    lip_distance = []

    for f in range(frames):
        frame_data = df[df["frame"] == f]

        def get_point(idx):
            row = frame_data[frame_data["landmark_index"] == idx]
            return (row["x"].values[0], row["y"].values[0])

        # Occhi
        left_eye = distance(get_point(LEFT_EYE_TOP), get_point(LEFT_EYE_BOTTOM))
        right_eye = distance(get_point(RIGHT_EYE_TOP), get_point(RIGHT_EYE_BOTTOM))
        eye_openess.append((left_eye + right_eye) / 2)

        # Sopracciglia
        brow = distance(get_point(LEFT_BROW), get_point(RIGHT_BROW))
        brow_distance.append(brow)

        # Labbra
        lip = distance(get_point(UPPER_LIP), get_point(LOWER_LIP))
        lip_distance.append(lip)

    return eye_openess, brow_distance, lip_distance

def plot_kpis(eye, brow, lip):
    plt.figure(figsize=(10,6))
    plt.plot(eye, label="Eye Openness")
    plt.plot(brow, label="Brow Distance")
    plt.plot(lip, label="Lip Movement")
    plt.legend()
    plt.title("Facial KPI Trends")
    plt.xlabel("Frame")
    plt.ylabel("Distance")
    plt.show()

if __name__ == "__main__":
    df = load_landmarks()
    eye, brow, lip = compute_kpis(df)
    plot_kpis(eye, brow, lip)
