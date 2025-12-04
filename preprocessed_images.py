from PIL import Image
import os

KNOWN_FACES_DIR = r"c:\Users\amrdi\Coding\Python\Facial Recognition\known_faces"

for person_name in os.listdir(KNOWN_FACES_DIR):
    person_dir = os.path.join(KNOWN_FACES_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    for file in os.listdir(person_dir):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(person_dir, file)
            try:
                img = Image.open(path).convert("RGB")  # force 8-bit RGB
                img.save(path, format="JPEG")  # overwrite with clean JPEG
                print(f"Processed {path}")
            except Exception as e:
                print(f"Failed {path}: {e}")
