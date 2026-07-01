from typing import List
import numpy as np
from PIL import Image
from insightface.app import FaceAnalysis

face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=-1)


def detect_and_embed(pil_image: Image.Image) -> List[np.ndarray]:
    img_array = np.array(pil_image)[:, :, ::-1]  # RGB → BGR
    faces = face_app.get(img_array)
    if not faces:
        return []
    return [face.embedding for face in faces]


def detect_faces_raw(pil_image: Image.Image):
    """Returns raw InsightFace face objects (with .bbox and .embedding)."""
    img_array = np.array(pil_image)[:, :, ::-1]  # RGB → BGR
    return face_app.get(img_array)
