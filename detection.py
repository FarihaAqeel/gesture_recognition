import cv2
import math
import mediapipe as mp
import dlib
from scipy.spatial import distance
from database import Session, Gesture  # Import database session & model

# Initialize Mediapipe Face and Hand detection models
mp_face = mp.solutions.face_detection
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

face_detection = mp_face.FaceDetection(min_detection_confidence=0.5)
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Initialize dlib face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")  # Ensure this file exists

# Drowsiness detection tuning
EAR_THRESHOLD = 0.20
CONSECUTIVE_FRAMES = 45
drowsy_frame_counter = 0
drowsy_already_logged = False

# Gesture stability tracking
STABLE_FRAMES = 3
current_candidate = None
candidate_count = 0
confirmed_gesture = None

# Indices for eyes in the 68-point facial landmarks
LEFT_EYE = list(range(42, 48))
RIGHT_EYE = list(range(36, 42))

# Initialize database session
session = Session()

# Function to log detected gestures into the database
def log_gesture(gesture_name):
    new_gesture = Gesture(gesture=gesture_name)
    session.add(new_gesture)
    session.commit()

# Function to calculate Eye Aspect Ratio (EAR) for drowsiness detection
def eye_aspect_ratio(eye_points):
    A = distance.euclidean(eye_points[1], eye_points[5])
    B = distance.euclidean(eye_points[2], eye_points[4])
    C = distance.euclidean(eye_points[0], eye_points[3])
    return (A + B) / (2.0 * C)

def _distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

# Classify a hand gesture from its landmark positions
def classify_gesture(hand_landmarks, handedness_label):
    lm = hand_landmarks.landmark

    index_up = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y
    ring_up = lm[16].y < lm[14].y
    pinky_up = lm[20].y < lm[18].y

    four_fingers_curled = not (index_up or middle_up or ring_up or pinky_up)

    # Thumb: extended away from the palm (distance-based, works at any hand angle)
    thumb_extended = _distance(lm[4], lm[17]) > _distance(lm[3], lm[17]) * 1.15
    # Thumb: pointing upward, using its OWN joint (lm[2]) as reference, not the wrist
    thumb_pointing_up = lm[4].y < lm[2].y - 0.03

    if four_fingers_curled and thumb_extended and thumb_pointing_up:
        return "Thumbs Up"
    elif four_fingers_curled:
        return "Fist"
    elif index_up and middle_up and not ring_up and not pinky_up:
        return "Peace Sign"
    elif index_up and middle_up and ring_up and pinky_up:
        return "Open Palm"
    else:
        return "Hand Detected"

# Function for detecting gestures and processing frames
def detect_gestures(frame):
    global drowsy_frame_counter, drowsy_already_logged
    global current_candidate, candidate_count, confirmed_gesture

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Face Detection using Mediapipe
    face_results = face_detection.process(rgb_frame)
    if face_results.detections:
        for detection in face_results.detections:
            bboxC = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x, y, w_box, h_box = int(bboxC.xmin * w), int(bboxC.ymin * h), int(bboxC.width * w), int(bboxC.height * h)
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)

    # Hand Detection + Gesture Classification using Mediapipe
    hand_results = hands.process(rgb_frame)
    if hand_results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            handedness_label = hand_results.multi_handedness[idx].classification[0].label
            raw_gesture = classify_gesture(hand_landmarks, handedness_label)

            if raw_gesture == current_candidate:
                candidate_count += 1
            else:
                current_candidate = raw_gesture
                candidate_count = 1

            if candidate_count >= STABLE_FRAMES and raw_gesture != confirmed_gesture:
                confirmed_gesture = raw_gesture
                log_gesture(confirmed_gesture)

            display_text = confirmed_gesture if confirmed_gesture else "Detecting..."
            cv2.putText(frame, display_text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    else:
        current_candidate = None
        candidate_count = 0
        confirmed_gesture = None

    # Dlib Face Landmark Detection for Drowsiness
    faces = detector(gray)
    for face in faces:
        landmarks = predictor(gray, face)

        left_eye = [(landmarks.part(n).x, landmarks.part(n).y) for n in LEFT_EYE]
        right_eye = [(landmarks.part(n).x, landmarks.part(n).y) for n in RIGHT_EYE]

        left_EAR = eye_aspect_ratio(left_eye)
        right_EAR = eye_aspect_ratio(right_eye)

        avg_EAR = (left_EAR + right_EAR) / 2

        if avg_EAR < EAR_THRESHOLD:
            drowsy_frame_counter += 1
            if drowsy_frame_counter >= CONSECUTIVE_FRAMES:
                cv2.putText(frame, "DROWSINESS DETECTED", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                if not drowsy_already_logged:
                    log_gesture("Drowsiness Detected")
                    drowsy_already_logged = True
        else:
            drowsy_frame_counter = 0
            drowsy_already_logged = False

    return frame

# Function to capture frames for Flask
def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = detect_gestures(frame)
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

# Ensure the script doesn't start the camera when imported
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = detect_gestures(frame)
        cv2.imshow("Face & Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()