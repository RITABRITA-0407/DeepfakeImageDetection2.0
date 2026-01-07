# import cv2
# import numpy as np
# from PIL import Image
#
# # Load OpenCV's Haar cascade for face detection (built-in, no external files)
# face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#
#
# def preprocess_image(image_np: np.ndarray):
#     # Assume input is RGB NumPy array from app.py
#     img = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)  # Convert to BGR for OpenCV
#
#     # Convert to grayscale for detection
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#
#     # Detect faces
#     faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
#     if len(faces) == 0:
#         raise ValueError("No face detected.")
#
#     # Assume first face; crop (no alignment for simplicity)
#     x, y, w, h = faces[0]
#     cropped = img[y:y + h, x:x + w]
#
#     # Resize to 224x224 for model input
#     resized = cv2.resize(cropped, (224, 224))
#
#     # Convert to RGB PIL Image for model compatibility
#     pil_img = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
#     return pil_img


import cv2
import numpy as np
from PIL import Image
from retinaface import RetinaFace


# def preprocess_image(image_np: np.ndarray):
#     # Convert RGB → BGR
#     img = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
#
#     detections = RetinaFace.detect_faces(img)
#
#     if isinstance(detections, dict) and len(detections) > 0:
#         # Select largest detected face
#         max_area = 0
#         best_box = None
#
#         for face in detections.values():
#             x1, y1, x2, y2 = map(int, face["facial_area"])
#             area = (x2 - x1) * (y2 - y1)
#             if area > max_area:
#                 max_area = area
#                 best_box = (x1, y1, x2, y2)
#
#         x1, y1, x2, y2 = best_box
#         cropped = img[y1:y2, x1:x2]
#     else:
#         # ✅ Fallback: use full image
#         cropped = img
#
#     resized = cv2.resize(cropped, (224, 224))
#     pil_img = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
#     return pil_img


# import cv2
# import numpy as np
# from PIL import Image
# from mtcnn import MTCNN
#
# # Initialize detector ONCE (important for speed)
# detector = MTCNN()
#
# def preprocess_image(image_np: np.ndarray):
#     """
#     Detects the largest face using MTCNN.
#     Falls back to full image if no face is detected.
#     Returns a 224x224 RGB PIL image.
#     """
#
#     # Ensure uint8
#     if image_np.dtype != np.uint8:
#         image_np = image_np.astype(np.uint8)
#
#     # MTCNN expects RGB
#     img_rgb = image_np
#
#     detections = detector.detect_faces(img_rgb)
#
#     if detections:
#         # Select largest face
#         max_area = 0
#         best_box = None
#
#         for face in detections:
#             x, y, w, h = face["box"]
#
#             # Fix negative coords (MTCNN issue)
#             x = max(0, x)
#             y = max(0, y)
#
#             area = w * h
#             if area > max_area:
#                 max_area = area
#                 best_box = (x, y, x + w, y + h)
#
#         x1, y1, x2, y2 = best_box
#         cropped = img_rgb[y1:y2, x1:x2]
#
#         # Safety check
#         if cropped.size == 0:
#             cropped = img_rgb
#     else:
#         # ✅ Fallback: no face detected
#         cropped = img_rgb
#
#     # Resize for model input
#     resized = cv2.resize(cropped, (224, 224))
#
#     # Convert to PIL Image
#     pil_img = Image.fromarray(resized)
#
#     return pil_img


import cv2
import numpy as np
from PIL import Image
from mtcnn import MTCNN

# Initialize detector ONCE (important for speed)
detector = MTCNN()


def preprocess_image(image_np: np.ndarray):
    """
    Detect largest face using MTCNN.
    Falls back to full image if detection fails.
    GUARANTEES 224x224x3 RGB output.
    """

    # Ensure correct dtype
    image_np = np.asarray(image_np, dtype=np.uint8)

    h, w, _ = image_np.shape

    detections = detector.detect_faces(image_np)

    if detections:
        # Select largest face
        best = max(detections, key=lambda x: x["box"][2] * x["box"][3])
        x, y, bw, bh = best["box"]

        # Fix negative / invalid values
        x = max(0, x)
        y = max(0, y)
        bw = max(1, bw)
        bh = max(1, bh)

        x2 = min(w, x + bw)
        y2 = min(h, y + bh)

        # Final safety
        if x2 > x and y2 > y:
            cropped = image_np[y:y2, x:x2]
        else:
            cropped = image_np
    else:
        # Fallback: no face detected
        cropped = image_np

    # 🔒 ABSOLUTE GUARANTEE FOR MODELS
    cropped = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_LINEAR)
    cropped = np.ascontiguousarray(cropped, dtype=np.uint8)

    return Image.fromarray(cropped)
