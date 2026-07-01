from typing import List
import numpy as np
from scipy.spatial.distance import cosine

THRESHOLD = 0.6


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return 1 - cosine(a, b)


def match_or_create_tag(embedding: np.ndarray, existing_tags: List[dict]) -> dict:
    best_score = 0.0
    best_tag = None

    for tag in existing_tags:
        centroid = np.array(tag["centroidEmbedding"])
        score = cosine_similarity(embedding, centroid)
        if score > best_score:
            best_score = score
            best_tag = tag

    if best_tag is not None and best_score >= THRESHOLD:
        return {
            "tagId": best_tag["tagId"],
            "tagLabel": best_tag["tagLabel"],
            "isNewTag": False,
            "similarityScore": best_score,
            "faceCount": best_tag.get("faceCount", 1),
        }

    return {"tagId": None, "tagLabel": None, "isNewTag": True, "similarityScore": 0.0, "faceCount": 0}


def update_centroid(
    old_centroid: List[float], new_embedding: np.ndarray, face_count: int
) -> List[float]:
    updated = (np.array(old_centroid) * face_count + new_embedding) / (face_count + 1)
    return updated.tolist()
