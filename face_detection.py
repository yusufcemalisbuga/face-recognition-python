from __future__ import annotations

import cv2


def load_cascades():
    root = cv2.data.haarcascades
    face = cv2.CascadeClassifier(root + "haarcascade_frontalface_default.xml")
    eye = cv2.CascadeClassifier(root + "haarcascade_eye.xml")
    if face.empty() or eye.empty():
        raise RuntimeError("OpenCV Haar cascade files could not be loaded")
    return face, eye


def detect(gray, cascade):
    if gray is None or gray.size == 0:
        raise ValueError("image must not be empty")
    return cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)


def main():
    face_cascade, eye_cascade = load_cascades()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera device 0")
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Could not read a camera frame")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for x, y, width, height in detect(gray, face_cascade):
                cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 0, 0), 2)
                roi_gray = gray[y:y + height, x:x + width]
                roi_color = frame[y:y + height, x:x + width]
                for ex, ey, ew, eh in detect(roi_gray, eye_cascade):
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
            cv2.imshow("Face and eye detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
