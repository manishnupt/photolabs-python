# Recognition Service — Architecture

## Overview

Stateless Python 3.11 / FastAPI microservice. Owns all face detection and
embedding computation. Downloads images directly from S3, runs InsightFace
inference, and returns results as JSON. All persistent state (FaceTags,
centroid embeddings) lives in PostgreSQL via the Spring Boot backend — this
service holds no database connection and no in-request cache.

---

## File Layout

```
recognition-service/
  main.py              FastAPI app, router registration, /health
  config.py            Environment config (AWS credentials, region)
  models/
    schemas.py         Pydantic request/response models
  routes/
    recognize.py       POST /recognize
    embed.py           POST /embed
  services/
    face_service.py    InsightFace model init + detection
    cluster_service.py Cosine similarity matching + centroid update
    s3_service.py      S3 image download via boto3
```

---

## API

### `GET /health`

```json
{ "status": "ok" }
```

Used by Railway health checks. No auth.

---

### `POST /recognize`

Called by Spring Boot after a photographer uploads a photo. Downloads the
image from S3, detects all faces, matches each face against known tags for
the event, and returns updated tag assignments.

**Request**

```json
{
  "photoId":       "uuid",
  "s3KeyOriginal": "events/{eventId}/originals/{filename}",
  "eventId":       "uuid",
  "existingTags": [
    {
      "tagId":             "uuid",
      "tagLabel":          "PERSON_1",
      "centroidEmbedding": [0.012, -0.034, ...],  // float[512]
      "faceCount":         7
    }
  ]
}
```

`existingTags` contains all FaceTags already created in the database for this
event. Spring Boot fetches them before the call and passes them in so the
service can match without a DB connection.

**Response**

```json
{
  "photoId": "uuid",
  "faces": [
    {
      "tagId":             "uuid | null",
      "tagLabel":          "PERSON_1 | null",
      "isNewTag":          true,
      "similarityScore":   0.0,
      "centroidEmbedding": [...]
    }
  ]
}
```

- `isNewTag = true` → no existing tag matched; Spring Boot creates a new FaceTag row
- `isNewTag = false` → matched an existing tag; `centroidEmbedding` is the updated centroid
- `tagId / tagLabel` are null for new tags (Spring Boot assigns them)
- `faces` is an empty array when no faces are detected in the image

---

### `POST /embed`

Called by Spring Boot during selfie search. Accepts a single base64-encoded
image, detects faces, and returns the ArcFace embedding of the largest face
(to handle group selfies gracefully).

**Request**

```json
{ "selfieBase64": "<raw base64, no data: URI prefix>" }
```

**Response**

```json
{
  "faceDetected": true,
  "embedding":    [0.012, -0.034, ...]   // float[512], null if faceDetected=false
}
```

Returns HTTP 400 if the base64 string cannot be decoded as an image.

---

## Recognition Flow (per photo)

```
/recognize
  │
  ├─ s3_service.download_image_from_s3(s3KeyOriginal)
  │     boto3 → S3 → Pillow Image
  │
  ├─ face_service.detect_and_embed(image)
  │     PIL Image → numpy (RGB→BGR) → InsightFace buffalo_l
  │     returns List[np.ndarray]  // one 512-d ArcFace embedding per face
  │
  └─ for each embedding:
        cluster_service.match_or_create_tag(embedding, working_tags)
        │
        ├─ if working_tags is empty → isNewTag=True
        │
        └─ else: cosine similarity vs each tag's centroidEmbedding
              best_score = max cosine similarity
              if best_score >= 0.6 → matched (isNewTag=False)
              else                  → new tag (isNewTag=True)
        │
        └─ if matched:
              cluster_service.update_centroid(centroid, embedding, faceCount)
              centroid = (centroid * faceCount + embedding) / (faceCount + 1)
              update working_tags in-place so later faces in same photo
              see the refreshed centroid
```

Similarity threshold: **0.6** (tune in `cluster_service.py`).  
Centroid update: running average over all confirmed face embeddings for a tag.

---

## Embedding Flow (per selfie)

```
/embed
  │
  ├─ base64.b64decode(selfieBase64) → bytes → PIL Image (RGB)
  │
  └─ face_service.detect_faces_raw(image)
        returns raw InsightFace face objects (with .bbox and .embedding)
        │
        └─ if faces:
              largest = max by bbox area  // (x2-x1)*(y2-y1)
              return embedding[512]
           else:
              faceDetected = False
```

Cosine similarity against event FaceTags is done **on the Spring Boot side**
(threshold 0.5), not here. This endpoint is pure inference.

---

## ML Model

| Property | Value |
|----------|-------|
| Model | InsightFace `buffalo_l` |
| Embedding | ArcFace 512-dimensional float vector |
| Runtime | ONNX Runtime, CPU only (`ctx_id=-1`) |
| Detection | RetinaFace (part of buffalo_l pack) |
| Init | Module-level singleton in `face_service.py` — loaded once at startup |

Model files are downloaded by InsightFace on first run and cached in `~/.insightface/`.

---

## S3 Access

`s3_service.py` uses `boto3` with credentials from environment variables.
The service downloads images to memory (not disk) using `StreamingBody.read()`.
Pillow opens the bytes directly as an in-memory image.

---

## Environment Variables

| Variable | Notes |
|----------|-------|
| `AWS_ACCESS_KEY_ID` | S3 access key |
| `AWS_SECRET_ACCESS_KEY` | S3 secret key |
| `AWS_REGION` | e.g. `ap-south-1` |
| `AWS_BUCKET` | e.g. `photowah-dev-test` |

---

## Running Locally

```bash
cd recognition-service/
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

On first run, InsightFace downloads the `buffalo_l` model pack (~200 MB).
