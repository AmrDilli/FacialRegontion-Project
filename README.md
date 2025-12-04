# Facial Recognition Project 🎯

A real-time facial recognition system built using Python, OpenCV, and the `face_recognition` library.  
The program detects faces through the webcam and identifies known individuals using stored facial encodings.

---

## 🔧 Installation & Requirements

Install all required dependencies:

    pip install -r requirements.txt

Python version **3.7+** recommended.

---

## ▶️ How to Use

1. In the main project folder, create a folder named `known_faces`.

2. Inside `known_faces`, create a separate folder for **each person** you want to recognize.  
   - Name each folder exactly as the person's name (e.g., `Amr`, `Sarah`).

3. Put **one or more images** of that person inside their folder.  
   - Make sure the images clearly show their face.

4. Run the program:

    python main.py

5. When the camera detects a face:  
   - If it matches a known person, their name will be displayed.  
   - If it doesn't recognize the face, it will display **Unknown**.

---

## 📂 Project Structure

    FacialRecognition-Project
    │
    ├── main.py                # Main application script
    ├── requirements.txt       # Python dependencies
    └── known_faces/           # Folders of known people with their images

---

## 🧠 Technologies Used
- Python  
- OpenCV  
- face_recognition (dlib)  
- NumPy  

---

## 🚀 Future Improvements
- GUI for registering new faces  
- Higher accuracy model options  
- Database storage for known users  
- Multi-camera support  

---

## 🙌 Credits
Developed by **Amr** for learning and university practice.

---

## 📜 License
This project is free to use for educational purposes.
