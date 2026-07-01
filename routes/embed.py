import base64
import io
from fastapi import APIRouter, HTTPException
from PIL import Image
from models.schemas import EmbedRequest, EmbedResponse
from services import face_service

router = APIRouter()


@router.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    try:
        image_bytes = base64.b64decode(req.selfieBase64)
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image data")

    faces = face_service.detect_faces_raw(pil_image)

    if not faces:
        return EmbedResponse(faceDetected=False, embedding=None)

    # Use the largest face by bounding box area to handle group selfies gracefully
    largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return EmbedResponse(faceDetected=True, embedding=largest.embedding.tolist())
