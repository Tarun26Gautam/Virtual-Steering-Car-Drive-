import cv2
import mediapipe as mp
import numpy as np
import time
import winsound  # Windows native beep sound for warning

# MediaPipe Face Mesh Initialization
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

# Eye landmark indices for MediaPipe Face Mesh
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Drowsiness Thresholds
EAR_THRESHOLD = 0.23      # Agar EAR isse kam hua toh aankh band maani jayegi
CONSEC_FRAMES = 15       # Kitne frames tak aankh band rehne par alarm bajna chahiye
counter = 0
alarm_on = False

def calculate_ear(eye_landmarks, landmarks, w, h):
    # Extract coordinates
    pts = np.array([(landmarks[idx].x * w, landmarks[idx].y * h) for idx in eye_landmarks], dtype=np.float32)
    
    # Vertical eye distances
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    
    # Horizontal eye distance
    h_dist = np.linalg.norm(pts[0] - pts[3])
    
    # Eye Aspect Ratio formula
    ear = (v1 + v2) / (2.0 * h_dist)
    return ear

print("AI Driver Drowsiness Detector Active...")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_frame)
    status_text = "STATUS: AWAKE / NORMAL"
    status_color = (0, 255, 0)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # Calculate EAR for both eyes
            left_ear = calculate_ear(LEFT_EYE, landmarks, w, h)
            right_ear = calculate_ear(RIGHT_EYE, landmarks, w, h)
            avg_ear = (left_ear + right_ear) / 2.0

            # Check if eyes are closed
            if avg_ear < EAR_THRESHOLD:
                counter += 1
                if counter >= CONSEC_FRAMES:
                    status_text = "ALERT: DROWSINESS DETECTED!"
                    status_color = (0, 0, 255)
                    # Trigger system beep alarm (Frequency 1000Hz, Duration 200ms)
                    try:
                        winsound.Beep(1000, 200)
                    except Exception:
                        pass
            else:
                counter = 0
                status_text = "STATUS: AWAKE / NORMAL"
                status_color = (0, 255, 0)

    # === HUD Warning Overlay UI ===
    bg_color = (0, 0, 150) if counter >= CONSEC_FRAMES else (15, 15, 15)
    cv2.rectangle(frame, (0, 0), (w, 75), bg_color, -1)
    cv2.rectangle(frame, (0, 75), (w, 78), status_color, -1)

    cv2.putText(frame, status_text, (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("BCA Project - Driver Drowsiness Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()