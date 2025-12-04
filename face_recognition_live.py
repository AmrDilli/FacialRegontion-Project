import face_recognition
import cv2
import numpy as np
import os
import time
from datetime import datetime
from collections import deque

# --- Load known faces ---
print("Loading known faces...")
known_face_encodings = []
known_face_names = []

known_faces_dir = "known_faces"

for name in os.listdir(known_faces_dir):
    person_dir = os.path.join(known_faces_dir, name)
    if not os.path.isdir(person_dir):
        continue

    for filename in os.listdir(person_dir):
        file_path = os.path.join(person_dir, filename)
        try:
            img = face_recognition.load_image_file(file_path)
            encodings = face_recognition.face_encodings(img)
            if len(encodings) > 0:
                known_face_encodings.append(encodings[0])
                known_face_names.append(name)
            else:
                print(f"⚠️ No face found in {file_path}")
        except Exception as e:
            print(f"⚠️ Failed to load {file_path}: {e}")

# --- Logging function ---
def log_detection(name):
    with open("log.txt", "a") as f:
        f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {name} detected\n")

print("Starting video. Press 'q' to quit.")
video_capture = cv2.VideoCapture(0)

process_this_frame = 0  # only detect every 3rd frame
last_face_locations = []
last_face_names = []

# Memory for smoothing (last 5 frames)
smooth_locations = deque(maxlen=5)
smooth_names = deque(maxlen=5)

# Screenshot logic
amr_captured = False
amr_first_seen_time = None

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    if process_this_frame == 0:  # run recognition
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            name = "Unknown"
            distances = face_recognition.face_distance(known_face_encodings, face_encoding)

            if len(distances) > 0:
                best_match_index = np.argmin(distances)
                best_distance = distances[best_match_index]

                # --- Dynamic tolerance ---
                if best_distance <= 0.45:
                    name = known_face_names[best_match_index]
                elif best_distance <= 0.6:
                    name = f"Maybe {known_face_names[best_match_index]}"
                else:
                    name = "Unknown"

            face_names.append(name)
            log_detection(name)  # log every detection

        # store results
        last_face_locations = face_locations
        last_face_names = face_names

        # save to smoothing buffers
        smooth_locations.append(face_locations)
        smooth_names.append(face_names)

    process_this_frame = (process_this_frame + 1) % 3

    # --- Use smoothed values ---
    if smooth_locations:
        # average boxes across frames
        avg_locations = np.mean(np.array([np.array(locs) for locs in smooth_locations if locs], dtype=object), axis=0)
        if isinstance(avg_locations, np.ndarray):
            avg_locations = avg_locations.astype(int).tolist()
        else:
            avg_locations = last_face_locations

        # last names (you could also do majority vote here)
        stable_names = smooth_names[-1]
    else:
        avg_locations = last_face_locations
        stable_names = last_face_names

    # --- Screenshot logic for Amr ---
    if "Amr" in stable_names and not amr_captured:
        if amr_first_seen_time is None:
            amr_first_seen_time = time.time()
        elif time.time() - amr_first_seen_time > 3:  # after 3s
            for (top, right, bottom, left), name in zip(avg_locations, stable_names):
                if name == "Amr":
                    top *= 4
                    right *= 4
                    bottom *= 4
                    left *= 4

                    face_crop = frame[top:bottom, left:right]
                    if face_crop.size > 0:
                        save_dir = os.path.join(known_faces_dir, "Amr")
                        os.makedirs(save_dir, exist_ok=True)
                        filename = os.path.join(save_dir, f"auto_{int(time.time())}.jpg")
                        cv2.imwrite(filename, face_crop)
                        print(f"📸 Saved new Amr image to {filename}")
                        amr_captured = True
                    break

    # --- Drawing ---
    for (top, right, bottom, left), name in zip(avg_locations, stable_names):
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Color code boxes
        if name.startswith("Maybe"):
            color = (0, 255, 255)  # yellow
        elif name == "Unknown":
            color = (0, 0, 255)  # red
        else:
            color = (0, 255, 0)  # green

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        # Name above the box
        y = top - 10 if top - 10 > 10 else top + 20
        cv2.putText(frame, name, (left, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)  # black outline
        cv2.putText(frame, name, (left, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)  # white text

    cv2.imshow("Video", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
