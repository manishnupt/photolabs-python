from fastapi import APIRouter
from models.schemas import RecognizeRequest, RecognizeResponse, FaceResult
from services import s3_service, face_service, cluster_service

router = APIRouter()


@router.post("/recognize", response_model=RecognizeResponse)
def recognize(req: RecognizeRequest):
    image = s3_service.download_image_from_s3(req.s3KeyOriginal)
    embeddings = face_service.detect_and_embed(image)

    if not embeddings:
        return RecognizeResponse(photoId=req.photoId, faces=[])

    # Only DB-backed tags go into working_tags so we never match against null tagIds.
    # New faces found during this photo are NOT added back — the Spring Boot side
    # creates DB rows and will pass them in on the next photo.
    working_tags = [tag.model_dump() for tag in req.existingTags]
    faces: list[FaceResult] = []

    for embedding in embeddings:
        match = cluster_service.match_or_create_tag(embedding, working_tags)

        if not match["isNewTag"]:
            matched_tag = next(t for t in working_tags if t["tagId"] == match["tagId"])
            centroid = cluster_service.update_centroid(
                matched_tag["centroidEmbedding"], embedding, face_count=match["faceCount"]
            )
            new_face_count = match["faceCount"] + 1
            # Update in-place so later faces see the refreshed centroid.
            matched_tag["centroidEmbedding"] = centroid
            matched_tag["faceCount"] = new_face_count
        else:
            centroid = embedding.tolist()

        faces.append(
            FaceResult(
                tagId=match["tagId"],
                tagLabel=match["tagLabel"],
                isNewTag=match["isNewTag"],
                similarityScore=match["similarityScore"],
                centroidEmbedding=centroid,
            )
        )

    return RecognizeResponse(photoId=req.photoId, faces=faces)
