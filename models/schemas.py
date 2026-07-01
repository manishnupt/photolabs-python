from typing import List, Optional
from pydantic import BaseModel


class ExistingTag(BaseModel):
    tagId: Optional[str] = None
    tagLabel: Optional[str] = None
    centroidEmbedding: List[float]
    faceCount: int = 1


class RecognizeRequest(BaseModel):
    photoId: str
    s3KeyOriginal: str
    eventId: str
    existingTags: List[ExistingTag]


class FaceResult(BaseModel):
    tagId: Optional[str] = None
    tagLabel: Optional[str] = None
    isNewTag: bool
    similarityScore: float
    centroidEmbedding: List[float]


class RecognizeResponse(BaseModel):
    photoId: str
    faces: List[FaceResult]


class EmbedRequest(BaseModel):
    selfieBase64: str


class EmbedResponse(BaseModel):
    faceDetected: bool
    embedding: Optional[List[float]] = None
